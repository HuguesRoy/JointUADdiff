"""Joint pseudo-normal reconstruction and binary anomaly segmentation.
Model interface:
    model = trained SpatialVarianceModel (with frozen_model and network)
    model.frozen_model.schedule.sigma(physical_time) -> additive sigma
    model.frozen_model.schedule.time_steps(ratios) -> decreasing physical times
Normal regime: N(y_i; x0_i, tau_in**2).
Abnormal regime: N(y_i; x0_i, tau_out**2), with tau_out > tau_in > 0.
Both tau_in (tau_0) and tau_out (tau_1) are standard deviations.
The spatial variance network predicts the clean-coordinate diagonal variance.
The marginal predictive variances are S_k = r_i**2 + tau_k**2.
The returned reconstruction averages both Gaussian conditional means under
mean-field clean-mask probabilities. It is an approximate conditional mean;
image_sample and binary_mask give a sampled clean image and mask.
Gaussian clean-image conditionals, mean-field mask inference and frozen-rate
binary updates approximate posterior sampling.
The default initial image is y + sigma_start * noise in EDM coordinates,
or alpha_start * y + sigma_vp_start * noise in VP coordinates.
num_steps is the total number of denoiser calls, including the final call.
One spatial variance network call is made per denoiser call.
The variance model forward must return strictly positive variances.
No additional positivity transform is applied by the predictor.
"""

from __future__ import annotations
import math
from collections.abc import Mapping
from typing import Any, Optional, Sequence
import torch
import torch.nn.functional as F
from torch import Tensor, nn

try:
    from models.base import UADBasePredictor
except ModuleNotFoundError as exc:
    if exc.name not in ("models", "models.base"):
        raise

    class UADBasePredictor:
        """Fallback for standalone use outside the application."""


import logging

log = logging.getLogger(__name__)
__all__ = [
    "SpatialVarianceDenoiserAdapter",
    "GridGeometry",
    "HybridBinaryDiffusionPredictor",
    "EDMHybridBinaryDiffusionPredictor",
    "EDMSigmaSchedule",
    "EDMSigmaDenoiserAdapter",
]


def _positive(value, name, *, zero=False):
    value = float(value)
    if not math.isfinite(value) or (value < 0 if zero else value <= 0):
        qualifier = "nonnegative" if zero else "positive"
        raise ValueError(f"{name} must be finite and {qualifier}")
    return value


def _count(value, name, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _finite(value, name):
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains non-finite values")


def _image(value, name):
    if not isinstance(value, Tensor) or value.ndim not in (3, 4, 5):
        raise ValueError(
            f"{name} must have shape [B,C,spatial...] with 1 to 3 spatial dimensions"
        )
    if not value.is_floating_point() or any((n == 0 for n in value.shape)):
        raise ValueError(f"{name} must be a nonempty floating tensor")
    _finite(value, name)


def _binary(value, ref, name):
    if not isinstance(value, Tensor) or value.shape != ref.shape:
        raise ValueError(f"{name} must match the image shape")
    if value.is_complex() or not bool(((value == 0) | (value == 1)).all()):
        raise ValueError(f"{name} must contain only 0 or 1")
    return value.detach().to(device=ref.device, dtype=torch.bool).clone()


def _sum(value):
    return value.flatten(1).sum(1, dtype=torch.float64)


def _clock(sigma):
    return 2.0 * math.log(math.hypot(1.0, sigma))


class GridGeometry:
    """Free-boundary spatial grid without cross-channel edges."""

    def __init__(self, ref, axis_weights=None):
        _image(ref, "ref")
        dimensions = ref.ndim - 2
        if axis_weights is None:
            axis_weights = (1.0,) * dimensions
        if len(axis_weights) != dimensions:
            raise ValueError("Provide one weight per spatial dimension")
        self.weights = tuple(
            (_positive(w, "axis weight", zero=True) for w in axis_weights)
        )
        self.shape = ref.shape[2:]
        self.degree = self.neighbor_sum(ref.new_ones((1, 1, *self.shape)))
        parity = torch.zeros((1, 1, *self.shape), device=ref.device, dtype=torch.int64)
        for axis, size in enumerate(self.shape, 2):
            shape = [1] * ref.ndim
            shape[axis] = size
            parity = parity + torch.arange(size, device=ref.device).reshape(shape)
        self.red = parity.remainder(2) == 0
        self.max_degree = float(self.degree.max())

    def _edges(self, x):
        for axis, weight in enumerate(self.weights, 2):
            if weight == 0 or x.shape[axis] == 1:
                continue
            left = [slice(None)] * x.ndim
            right = [slice(None)] * x.ndim
            left[axis] = slice(None, -1)
            right[axis] = slice(1, None)
            yield (tuple(left), tuple(right), weight)

    def neighbor_sum(self, x):
        result = torch.zeros_like(x)
        for left, right, weight in self._edges(x):
            result[left] += weight * x[right]
            result[right] += weight * x[left]
        return result

    def area_perimeter(self, mask):
        x = mask.to(self.degree)
        if x.shape[2:] != self.shape:
            raise ValueError("Mask shape does not match the graph")
        area = _sum(x)
        perimeter = torch.zeros_like(area)
        for left, right, weight in self._edges(x):
            perimeter += weight * _sum((x[left] - x[right]).abs())
        return (area, perimeter)

    def free_energy(self, b, unary, area, perimeter):
        entropy = torch.special.xlogy(b, b) + torch.special.xlogy(1 - b, 1 - b)
        result = _sum(entropy + (area - unary) * b)
        for left, right, weight in self._edges(b):
            a, c = (b[left], b[right])
            result += perimeter * weight * _sum(a + c - 2 * a * c)
        return result


class SpatialVarianceDenoiserAdapter(nn.Module):
    """Use a trained SpatialVarianceModel and its own frozen EDM denoiser.
    Physical time belongs to the frozen schedule; sigma is additive EDM noise.
    No image input preconditioning is applied to the variance network because
    its training code receives the unscaled additive noisy image.
    """

    def __init__(self, variance_model):
        super().__init__()
        if not isinstance(variance_model, nn.Module):
            raise TypeError("model must be a trained SpatialVarianceModel")
        frozen = getattr(variance_model, "frozen_model", None)
        if not isinstance(frozen, nn.Module):
            raise TypeError("model must expose frozen_model")
        if not isinstance(getattr(variance_model, "network", None), nn.Module):
            raise TypeError("model must expose its variance network")
        schedule = getattr(frozen, "schedule", None)
        for name in ("sigma", "time_steps", "c_skip", "c_out", "c_in", "c_noise"):
            if not callable(getattr(schedule, name, None)):
                raise TypeError(f"frozen_model.schedule must provide {name}")
        if not isinstance(getattr(frozen, "network", None), nn.Module):
            raise TypeError("frozen_model must expose network")
        self.variance_model = variance_model
        self.schedule = schedule

    def denoise(self, x_additive, physical_time):
        sigma = torch.as_tensor(
            self.schedule.sigma(physical_time),
            device=x_additive.device,
            dtype=x_additive.dtype,
        )
        frozen = self.variance_model.frozen_model
        c_noise = self.schedule.c_noise(sigma)
        prediction = frozen.network(
            self.schedule.c_in(sigma) * x_additive,
            c_noise.reshape(-1),
        )
        return (
            self.schedule.c_skip(sigma) * x_additive
            + self.schedule.c_out(sigma) * prediction
        )


class HybridBinaryDiffusionPredictor(UADBasePredictor):
    def __init__(self, model: nn.Module, predictor_config: Mapping[str, Any]):
        if not isinstance(predictor_config, Mapping):
            raise TypeError("predictor_config must be a mapping")
        config = dict(predictor_config)
        self.input_key = config.pop("input_key", "x")
        if not isinstance(self.input_key, str):
            raise TypeError("input_key must be a string")
        dtype = config.get("inference_dtype", "float64")
        if isinstance(dtype, str):
            choices = {"float32": torch.float32, "float64": torch.float64}
            if dtype not in choices:
                raise ValueError("inference_dtype must be 'float32' or 'float64'")
            config["inference_dtype"] = choices[dtype]
        self._configure(model=model, **config)
        self.predictor_config = {**config, "input_key": self.input_key}

    def _configure(
        self,
        model: nn.Module,
        *,
        tau_in: float,
        tau_out: float,
        lambda_perimeter: float,
        lambda_area: float = 0.0,
        r_t_coefficient: float = 1.0,
        kappa: float = 1.0,
        axis_weights: Optional[Sequence[float]] = None,
        num_steps: int = 5,
        time_sampling: str = "edm",
        start_ratio: float = 0.4,
        rho: Optional[float] = None,
        mean_field_sweeps: int = 32,
        mean_field_tolerance: float = 1e-07,
        inverse_schedule_iterations: int = 48,
        device=None,
        inference_dtype=torch.float64,
        image_coordinates: str = "vp",
        variance_condition_on_reconstruction: bool = True,
    ):
        model = SpatialVarianceDenoiserAdapter(model)
        if not callable(getattr(model, "denoise", None)):
            raise TypeError("model must provide denoise(x, time)")
        for method in ("sigma", "time_steps"):
            if not callable(getattr(getattr(model, "schedule", None), method, None)):
                raise TypeError(f"model.schedule must provide {method}")
        self.start_ratio = float(start_ratio)
        if not 0 <= self.start_ratio < 1:
            raise ValueError("start_ratio must satisfy 0 <= start_ratio < 1")
        self.model = model
        self.tau_in = _positive(tau_in, "tau_in")
        self.tau_out = _positive(tau_out, "tau_out")
        if self.tau_out <= self.tau_in:
            raise ValueError("Require tau_out > tau_in > 0 (standard deviations)")
        # Validate the variances in the selected inference precision.
        for name, value in (("tau_in", self.tau_in), ("tau_out", self.tau_out)):
            variance = torch.tensor(value, dtype=inference_dtype).square()
            if not bool(torch.isfinite(variance)) or not bool(variance > 0):
                raise ValueError(
                    f"{name}**2 must be positive and finite in inference_dtype"
                )
        self.lambda_area = _positive(lambda_area, "lambda_area", zero=True)
        self.lambda_perimeter = _positive(
            lambda_perimeter, "lambda_perimeter", zero=True
        )
        self.variance_model = model.variance_model
        if not isinstance(variance_condition_on_reconstruction, bool):
            raise TypeError("variance_condition_on_reconstruction must be boolean")
        self.variance_condition_on_reconstruction = variance_condition_on_reconstruction
        self.r_t_coefficient = _positive(r_t_coefficient, "r_t_coefficient", zero=True)
        self.variance_multiplier = _positive(
            self.r_t_coefficient**2, "variance multiplier", zero=True
        )
        self.kappa = _positive(kappa, "kappa")
        self.axis_weights = None if axis_weights is None else tuple(axis_weights)
        self.num_steps = _count(num_steps, "num_steps", 2)
        if time_sampling not in {"edm", "model"}:
            raise ValueError("time_sampling must be 'edm' or 'model'")
        self.time_sampling = time_sampling
        self.step_mode = "fixed"
        self.rho = _positive(
            getattr(model.schedule, "rho", 7.0) if rho is None else rho, "rho"
        )
        self.mean_field_sweeps = _count(mean_field_sweeps, "mean_field_sweeps")
        self.mean_field_tolerance = _positive(
            mean_field_tolerance, "mean_field_tolerance"
        )
        self.inverse_schedule_iterations = _count(
            inverse_schedule_iterations, "inverse_schedule_iterations"
        )
        self.device = None if device is None else torch.device(device)
        if inference_dtype not in {torch.float32, torch.float64}:
            raise ValueError("Unsupported inference_dtype")
        self.inference_dtype = inference_dtype
        if image_coordinates not in {"vp", "edm"}:
            raise ValueError("image_coordinates must be 'vp' or 'edm'")
        self.image_coordinates = image_coordinates

    def to(self, device):
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    def predict(self, dict_ord, **kwargs):
        if isinstance(dict_ord, Tensor):
            y = dict_ord
        elif isinstance(dict_ord, Mapping):
            if self.input_key not in dict_ord:
                raise KeyError(
                    f"Missing image key {self.input_key!r}; available keys: {list(dict_ord.keys())}"
                )
            y = dict_ord[self.input_key]
        else:
            raise TypeError("Expected a batch mapping or image tensor")
        return self._predict_tensor(y, **kwargs)

    def __call__(self, dict_ord, **kwargs):
        return self.predict(dict_ord, **kwargs)

    @torch.no_grad()
    def spatial_variance(self, image_state, image_mean, *, alpha, sigma):
        """Predict clean-image error variance from the current sampler state.
        image_state is in sampler coordinates. The learned variance and mean
        always refer to clean x0 coordinates, including when sampling in VP.
        """
        network = self.variance_model.network
        tensors = list(network.parameters()) + list(network.buffers())
        floating = next((p for p in tensors if p.is_floating_point()), None)
        dtype = image_state.dtype if floating is None else floating.dtype
        if any(p.device != image_state.device for p in tensors):
            raise ValueError("Move the variance model to the sampler device")
        additive = (
            image_state if self.image_coordinates == "edm" else image_state / alpha
        )
        additive = additive.to(dtype=dtype)
        sigma_image = torch.full(
            (image_state.shape[0], *([1] * (image_state.ndim - 1))),
            sigma,
            device=image_state.device,
            dtype=dtype,
        )
        c_noise = self.variance_model.frozen_model.schedule.c_noise(sigma_image)
        # Match the trained forward signature. The supplied reconstruction is
        # the frozen denoiser output, not the likelihood-corrected image mean.
        if self.variance_condition_on_reconstruction:
            raw = self.variance_model(
                additive,
                c_noise.reshape(-1),
                reconstruction=image_mean.to(dtype=dtype).detach(),
            )
        else:
            raw = self.variance_model(additive, c_noise.reshape(-1))
        if raw.shape != image_state.shape or raw.device != image_state.device:
            raise ValueError("Predicted variance must match the image shape/device")
        _finite(raw, "predicted clean-image variance")
        if bool((raw <= 0).any()):
            raise ValueError(
                "SpatialVarianceModel.forward must return positive variances"
            )
        return raw.to(self.inference_dtype)

    @staticmethod
    def vp_coefficients(noise_clock):
        B = _positive(noise_clock, "noise_clock")
        alpha = math.exp(-B / 2)
        sigma2 = -math.expm1(-B)
        if alpha == 0:
            raise ValueError("Noise clock is too large")
        return (alpha, sigma2)

    def _mask_noise(self, B):
        epsilon = -0.5 * math.expm1(-self.kappa * B)
        if not 0 < epsilon <= 0.5:
            raise ValueError("Invalid bit corruption probability")
        return (epsilon, math.log1p(-epsilon) - math.log(epsilon))

    def _mean_field(self, unary, graph, warm_start, diagnostics):
        if warm_start is None:
            b = torch.full_like(unary, 0.5)
        else:
            if warm_start.shape != unary.shape:
                raise ValueError("warm_start must match the image")
            b = warm_start.detach().to(unary).clone()
            if not bool(((b >= 0) & (b <= 1)).all()):
                raise ValueError("warm_start must lie in [0,1]")
        history = (
            [graph.free_energy(b, unary, self.lambda_area, self.lambda_perimeter)]
            if diagnostics
            else None
        )
        logits = torch.zeros_like(b)
        for sweep in range(self.mean_field_sweeps):
            before = b.clone()
            for color in (graph.red, ~graph.red):
                field = (
                    unary
                    - self.lambda_area
                    - self.lambda_perimeter * graph.degree
                    + 2 * self.lambda_perimeter * graph.neighbor_sum(b)
                )
                logits = torch.where(color, field, logits)
                b = torch.where(color, torch.sigmoid(field), b)
            change = (b - before).abs().flatten(1).amax(1)
            if history is not None:
                history.append(
                    graph.free_energy(b, unary, self.lambda_area, self.lambda_perimeter)
                )
            if bool((change <= self.mean_field_tolerance).all()):
                break
        fixed_field = (
            unary
            - self.lambda_area
            - self.lambda_perimeter * graph.degree
            + 2 * self.lambda_perimeter * graph.neighbor_sum(b)
        )
        return {
            "probability": b,
            "log_probability": F.logsigmoid(logits),
            "log_normal_probability": F.logsigmoid(-logits),
            "mean_field_logits": logits,
            "mean_field_sweeps": sweep + 1,
            "mean_field_change": change,
            "mean_field_converged": change <= self.mean_field_tolerance,
            "mean_field_logit_residual": (logits - fixed_field)
            .abs()
            .flatten(1)
            .amax(1),
            "free_energy_history": None if history is None else torch.stack(history),
        }

    @torch.no_grad()
    def conditional_moments(
        self,
        y,
        image_mean,
        mask_state,
        *,
        alpha,
        sigma2,
        clean_variance,
        physical_time=None,
        warm_start=None,
        return_diagnostics=False,
        _graph=None,
    ):
        _image(y, "y")
        _image(image_mean, "image_mean")
        if image_mean.shape != y.shape or image_mean.device != y.device:
            raise ValueError("image_mean must match y shape and device")
        alpha = _positive(alpha, "alpha")
        sigma2 = _positive(sigma2, "sigma2")
        if not math.isclose(alpha**2 + sigma2, 1.0, rel_tol=1e-06, abs_tol=1e-08):
            raise ValueError("Require alpha**2 + sigma2 == 1")
        mask = _binary(mask_state, y, "mask_state")
        yd = y.to(self.inference_dtype)
        mean = image_mean.to(self.inference_dtype)
        graph = GridGeometry(yd, self.axis_weights) if _graph is None else _graph
        if not isinstance(clean_variance, Tensor):
            raise TypeError("clean_variance must be a spatial tensor")
        if clean_variance.shape != y.shape or clean_variance.device != y.device:
            raise ValueError("clean_variance must match y shape/device")
        raw_c2 = clean_variance.to(self.inference_dtype)
        _finite(raw_c2, "clean_variance")
        if bool((raw_c2 <= 0).any()):
            raise ValueError("clean_variance must be strictly positive")
        c2 = raw_c2 * self.variance_multiplier
        _finite(c2, "scaled clean_variance")
        B = -math.log1p(-sigma2) if sigma2 < 0.5 else -2 * math.log(alpha)
        _, odds = self._mask_noise(B)
        narrow = self.tau_in**2
        broad = self.tau_out**2
        S0 = c2 + narrow
        S1 = c2 + broad
        residual = yd - mean
        residual2 = residual.square()
        # Integrate x0_i out of N(x0_i; mean_i, c2_i) N(y_i; x0_i, tau_k**2).
        log_predictive0 = -0.5 * (math.log(2 * math.pi) + S0.log() + residual2 / S0)
        log_predictive1 = -0.5 * (math.log(2 * math.pi) + S1.log() + residual2 / S1)
        # log p(y_i | x_t, m0_i=1) - log p(y_i | x_t, m0_i=0).
        # This algebraic form avoids subtracting two large log densities.
        delta = broad - narrow
        likelihood_log_odds = -0.5 * torch.log1p(delta / S0) + 0.5 * (
            residual2 / S0
        ) * (delta / S1)
        unary = likelihood_log_odds + (2 * mask.to(yd) - 1) * odds
        _finite(unary, "unary")
        result = self._mean_field(unary, graph, warm_start, return_diagnostics)
        log_p1 = result["log_probability"]
        log_p0 = result["log_normal_probability"]
        p1, p0 = (log_p1.exp(), log_p0.exp())
        # Gaussian conjugate means and variances in each clean-mask regime.
        gain0 = c2 / S0
        gain1 = c2 / S1
        z0 = mean + gain0 * residual
        z1 = mean + gain1 * residual
        v0 = gain0 * narrow
        v1 = gain1 * broad
        clean_mean = p0 * z0 + p1 * z1
        sign = 1 - 2 * mask.to(yd)
        log_ratio = torch.logaddexp(log_p0 - sign * odds, log_p1 + sign * odds)
        ratio = log_ratio.exp()
        rates = self.kappa / 2 * ratio
        _finite(clean_mean, "conditional image mean")
        _finite(rates, "mask rates")
        result.update(
            {
                "image": clean_mean,
                "probability": p1,
                "normal_probability": p0,
                "normal_image_mean": z0,
                "abnormal_image_mean": z1,
                "normal_image_variance": v0,
                "abnormal_image_variance": v1,
                "bridge_variance": c2,
                "r_t2": c2,
                "predicted_r_t2": raw_c2,
                "r_t_coefficient": self.r_t_coefficient,
                "variance_source": "spatial_network",
                "unary": unary,
                "likelihood_log_odds": likelihood_log_odds,
                "normal_log_predictive": log_predictive0,
                "abnormal_log_predictive": log_predictive1,
                "normal_predictive_variance": S0,
                "abnormal_predictive_variance": S1,
                "reverse_ratio": ratio,
                "mask_rates": rates,
                "contraction_factor_bound": self.lambda_perimeter
                * graph.max_degree
                / 2,
            }
        )
        return result

    def _sigma(self, time, ref):
        time = torch.as_tensor(time, device=ref.device, dtype=ref.dtype)
        sigma = torch.as_tensor(self.model.schedule.sigma(time))
        if sigma.numel() != 1:
            raise ValueError("schedule.sigma must return a scalar")
        return _positive(float(sigma), "schedule sigma")

    def _physical_time(self, B, high, low, ref):
        if B == high[1]:
            return high[0]
        if B == low[1]:
            return low[0]
        if not low[1] < B < high[1]:
            raise ValueError("Noise clock outside time bracket")
        left, right = (low[0], high[0])
        for _ in range(self.inverse_schedule_iterations):
            middle = (left + right) / 2
            bm = _clock(self._sigma(middle, ref))
            if not low[1] - 1e-06 <= bm <= high[1] + 1e-06:
                raise ValueError("Nonmonotone schedule within anchors")
            if bm < B:
                left = middle
            else:
                right = middle
        return (left + right) / 2

    def _grid(self, ref):
        ratios = torch.linspace(
            self.start_ratio, 1, self.num_steps, device=ref.device, dtype=ref.dtype
        )
        times = torch.as_tensor(self.model.schedule.time_steps(ratios)).flatten()
        if times.numel() != self.num_steps:
            raise ValueError("Incorrect number of schedule times")
        _finite(times, "schedule times")
        physical = [float(t) for t in times]
        if not all((a > b for a, b in zip(physical, physical[1:]))):
            raise ValueError("Physical times must strictly decrease")
        sigmas = [self._sigma(t, ref) for t in physical]
        clocks = [_clock(s) for s in sigmas]
        if not all((a > b > 0 for a, b in zip(clocks, clocks[1:]))):
            raise ValueError("Noise must decrease to a positive endpoint")
        model_grid = list(zip(physical, clocks))
        if self.time_sampling == "model":
            return model_grid
        high = sigmas[0] ** (1 / self.rho)
        low = sigmas[-1] ** (1 / self.rho)
        sigmas = [
            (high + i / (self.num_steps - 1) * (low - high)) ** self.rho
            for i in range(self.num_steps)
        ]
        sigmas[0] = self._sigma(physical[0], ref)
        sigmas[-1] = self._sigma(physical[-1], ref)
        clocks = [_clock(s) for s in sigmas]
        if not all((a > b > 0 for a, b in zip(clocks, clocks[1:]))):
            raise ValueError("EDM grid contains duplicate noise levels")
        return [
            (self._physical_time(B, model_grid[0], model_grid[-1], ref), B)
            for B in clocks
        ]

    def _denoise(self, image, time, alpha, network_dtype):
        network_input = (
            image if self.image_coordinates == "edm" else image / alpha
        ).to(network_dtype)
        _finite(network_input, "network input")
        t = torch.full(
            (image.shape[0], *[1] * (image.ndim - 1)),
            time,
            device=image.device,
            dtype=network_dtype,
        )
        mean = self.model.denoise(network_input, t)
        _image(mean, "denoiser output")
        if mean.shape != image.shape or mean.device != image.device:
            raise ValueError("Denoiser output must match state shape/device")
        return mean.to(image)

    def _image_step(self, image, clean_mean, B, h, noise):
        state = image.to(self.inference_dtype)
        noise = noise.to(state)
        if self.image_coordinates == "edm":
            variance = math.expm1(B)
            decrement = math.exp(B) * -math.expm1(-h)
            score = (clean_mean - state) / variance
            updated = state + decrement * score + math.sqrt(decrement) * noise
        else:
            alpha, sigma2 = self.vp_coefficients(B)
            score = (alpha * clean_mean - state) / sigma2
            updated = state + h * (state / 2 + score) + math.sqrt(h) * noise
        return updated.to(image)

    @torch.no_grad()
    def _predict_tensor(
        self,
        y,
        *,
        generator=None,
        initial_image_state=None,
        initial_mask_state=None,
        return_trajectory=False,
        return_diagnostics=False,
    ):
        _image(y, "y")
        tensors = list(self.model.parameters()) + list(self.model.buffers())
        reference = next(iter(tensors), None)
        device = (
            self.device
            if self.device is not None
            else y.device if reference is None else reference.device
        )
        if device.type == "cpu":
            device = torch.device("cpu")
        elif device.index is None:
            if reference is not None and reference.device.type == device.type:
                device = reference.device
            elif device.type == "cuda":
                device = torch.device("cuda", torch.cuda.current_device())
        if any((t.device != device for t in tensors)):
            raise ValueError("Call predictor.to(device) before prediction")
        denoiser_tensors = list(
            self.variance_model.frozen_model.network.parameters()
        ) + list(self.variance_model.frozen_model.network.buffers())
        floating = next((t for t in denoiser_tensors if t.is_floating_point()), None)
        state_dtype = torch.float64 if y.dtype == torch.float64 else torch.float32
        network_dtype = state_dtype if floating is None else floating.dtype
        y = y.detach().to(device=device, dtype=state_dtype)
        if generator is not None:
            gd = torch.device(generator.device)
            if gd != device:
                raise ValueError("Generator must use the sampler device")
        if (initial_image_state is None) != (initial_mask_state is None):
            raise ValueError("Supply both initial states or neither")
        grid = self._grid(y)

        def randn(dtype=state_dtype):
            return torch.randn(y.shape, device=device, dtype=dtype, generator=generator)

        def rand(dtype=state_dtype):
            return torch.rand(y.shape, device=device, dtype=dtype, generator=generator)

        if initial_image_state is None:
            B_start = grid[0][1]
            sigma_start = math.sqrt(math.expm1(B_start))
            # Forward-noised test image in additive EDM coordinates.
            image = y + sigma_start * randn()
            if self.image_coordinates == "vp":
                image *= math.exp(-B_start / 2)
            mask = rand() < 0.5
        else:
            _image(initial_image_state, "initial_image_state")
            if initial_image_state.shape != y.shape:
                raise ValueError("Initial image must match y")
            image = initial_image_state.detach().to(y).clone()
            mask = _binary(initial_mask_state, y, "initial_mask_state")
        graph = GridGeometry(y.to(self.inference_dtype), self.axis_weights)
        history = []
        trajectory = [] if return_trajectory else None
        warm = None
        evaluations = 0
        flags = [(m, m.training) for m in self.model.modules()]

        def snapshot(time, B, result):
            if trajectory is not None:
                trajectory.append(
                    {
                        "time": time,
                        "noise_clock": B,
                        "image_coordinates": self.image_coordinates,
                        "image_state": image.detach().cpu().clone(),
                        "mask_state": mask.detach().cpu().clone(),
                        "clean_image_mean": result["image"].detach().cpu().clone(),
                        "clean_mask_mean": result["probability"].detach().cpu().clone(),
                        "r_t2": result["r_t2"].detach().cpu().clone(),
                    }
                )

        self.model.eval()
        try:
            for anchor, (time, B) in enumerate(grid):
                alpha, sigma2 = self.vp_coefficients(B)
                mean = self._denoise(image, time, alpha, network_dtype)
                clean_variance = self.spatial_variance(
                    image,
                    mean,
                    alpha=alpha,
                    sigma=math.sqrt(math.expm1(B)),
                )
                evaluations += 1
                result = self.conditional_moments(
                    y,
                    mean,
                    mask,
                    alpha=alpha,
                    sigma2=sigma2,
                    clean_variance=clean_variance,
                    physical_time=time,
                    warm_start=warm,
                    return_diagnostics=return_diagnostics,
                    _graph=graph,
                )
                warm = result["probability"]
                snapshot(time, B, result)
                if anchor == len(grid) - 1:
                    break
                h = B - grid[anchor + 1][1]
                if h <= 0 or B - h == B:
                    raise RuntimeError("Invalid reverse step")
                rates = result["mask_rates"]
                image = self._image_step(image, result["image"], B, h, randn())
                flip = rand(rates.dtype) < -torch.expm1(-h * rates)
                mask = mask ^ flip
                _finite(image, "image state")
                max_rate = float(rates.max())
                entry = {
                    "time": time,
                    "noise_clock": B,
                    "step_noise_clock": h,
                    "sigma_additive": math.sqrt(math.expm1(B)),
                    "alpha": alpha,
                    "sigma_vp_squared": sigma2,
                    "r_t2": result["r_t2"].detach().cpu().clone(),
                    "max_mask_rate": max_rate,
                    "max_flip_probability": -math.expm1(-h * max_rate),
                    "flips": int(flip.sum()),
                    "mean_field_sweeps": result["mean_field_sweeps"],
                    "mean_field_converged": result["mean_field_converged"].cpu(),
                    "mean_field_logit_residual": result[
                        "mean_field_logit_residual"
                    ].cpu(),
                }
                if return_diagnostics:
                    entry["free_energy_history"] = result["free_energy_history"].cpu()
                history.append(entry)
            clean_mask = rand(result["probability"].dtype) < result["probability"]
            sample_mean = torch.where(
                clean_mask, result["abnormal_image_mean"], result["normal_image_mean"]
            )
            sample_variance = torch.where(
                clean_mask,
                result["abnormal_image_variance"],
                result["normal_image_variance"],
            )
            clean_sample = sample_mean + sample_variance.sqrt() * randn(
                sample_mean.dtype
            )
        finally:
            for module, training in flags:
                module.training = training
        reconstruction = result["image"].to(y)
        output = {
            "reconstruction": reconstruction,
            "anomaly_map": (y - reconstruction).abs().square(),
            "consistency_mask": result["normal_probability"],
            "anomaly_seg": result["probability"] > 0.5,
            "segmentation": result["probability"] > 0.5,
            "anomaly_probability": result["probability"],
            "binary_mask": clean_mask,
            "image_sample": clean_sample.to(y),
            "residual_map": (y - reconstruction).abs(),
            "mean_field_logits": result["mean_field_logits"],
            "final_image_state": image,
            "final_mask_state": mask,
            "history": history,
            "network_evaluations": evaluations,
            "time_sampling": self.time_sampling,
            "rho": self.rho,
            "step_mode": self.step_mode,
            "sigma_grid": [math.sqrt(math.expm1(b)) for _, b in grid],
            "sampler": (
                "edm_hybrid_diffusion_jump"
                if self.image_coordinates == "edm"
                else "hybrid_euler_jump"
            ),
            "image_coordinates": self.image_coordinates,
            "likelihood": "gaussian_gaussian",
            "tau_in": self.tau_in,
            "tau_out": self.tau_out,
            "final_noise_clock": B,
            "final_r_t2": result["r_t2"],
            "final_predicted_r_t2": result["predicted_r_t2"],
            "r_t_coefficient": self.r_t_coefficient,
            "variance_source": "spatial_network",
            "variance_condition_on_reconstruction": self.variance_condition_on_reconstruction,
            "variance_network_evaluations": evaluations,
            "final_sigma_additive": math.sqrt(math.expm1(B)),
            "final_mean_field_converged": result["mean_field_converged"],
            "final_mean_field_logit_residual": result["mean_field_logit_residual"],
            "mean_field_contraction_factor_bound": result["contraction_factor_bound"],
        }
        if trajectory is not None:
            output["trajectory"] = trajectory
        if return_diagnostics:
            output["final_free_energy_history"] = result["free_energy_history"]
        return output


class EDMSigmaSchedule:
    """Physical time equals additive sigma."""

    def __init__(self, *, sigma_min, sigma_max, rho=7.0):
        self.sigma_min = _positive(sigma_min, "sigma_min")
        self.sigma_max = _positive(sigma_max, "sigma_max")
        self.rho = _positive(rho, "rho")
        if self.sigma_min >= self.sigma_max:
            raise ValueError("Require sigma_min < sigma_max")

    def sigma(self, physical_time):
        return physical_time

    def time_steps(self, ratios):
        high = self.sigma_max ** (1 / self.rho)
        low = self.sigma_min ** (1 / self.rho)
        return (high + ratios * (low - high)).pow(self.rho)


class EDMSigmaDenoiserAdapter(nn.Module):
    """Adapter for an already preconditioned clean-image denoiser."""

    def __init__(self, network, *, sigma_min, sigma_max, rho=7.0, forward_kwargs=None):
        super().__init__()
        if not isinstance(network, nn.Module):
            raise TypeError("network must be an nn.Module")
        self.network = network
        self.schedule = EDMSigmaSchedule(
            sigma_min=sigma_min, sigma_max=sigma_max, rho=rho
        )
        self.forward_kwargs = dict(forward_kwargs or {})
        supported_min = getattr(network, "sigma_min", None)
        supported_max = getattr(network, "sigma_max", None)
        if supported_min is not None and sigma_min < float(supported_min):
            raise ValueError("sigma_min is below the supported range")
        if supported_max is not None and sigma_max > float(supported_max):
            raise ValueError("sigma_max is above the supported range")

    def denoise(self, x_additive, physical_time):
        return self.network(x_additive, physical_time, **self.forward_kwargs)


class EDMHybridBinaryDiffusionPredictor(HybridBinaryDiffusionPredictor):
    def __init__(self, model, predictor_config):
        if not isinstance(predictor_config, Mapping):
            raise TypeError("predictor_config must be a mapping")
        config = dict(predictor_config)
        if config.get("image_coordinates", "edm") != "edm":
            raise ValueError("This predictor requires EDM coordinates")
        config["image_coordinates"] = "edm"
        super().__init__(model=model, predictor_config=config)

    def _physical_time(self, B, high, low, ref):
        if isinstance(self.model.schedule, EDMSigmaSchedule):
            if not low[1] - 1e-12 <= B <= high[1] + 1e-12:
                raise ValueError("Noise clock outside sigma bracket")
            return math.sqrt(math.expm1(B))
        return super()._physical_time(B, high, low, ref)

    @torch.no_grad()
    def edm_conditional_moments(self, y, image_mean, mask_state, *, sigma, **kwargs):
        sigma = _positive(sigma, "sigma")
        alpha = 1 / math.hypot(1, sigma)
        sigma2 = (sigma * alpha) ** 2
        if "physical_time" not in kwargs and isinstance(
            self.model.schedule, EDMSigmaSchedule
        ):
            kwargs["physical_time"] = sigma
        return self.conditional_moments(
            y, image_mean, mask_state, alpha=alpha, sigma2=sigma2, **kwargs
        )
