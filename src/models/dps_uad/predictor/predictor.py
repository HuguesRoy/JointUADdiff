
from __future__ import annotations
import logging
import math
from typing import Any, Callable, Optional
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





def _positive(value: float, name: str, *, zero: bool = False) -> float:
    value = float(value)
    if not math.isfinite(value) or (value < 0 if zero else value <= 0):
        raise ValueError(f'{name} must be finite and {"nonnegative" if zero else "positive"}')
    return value


def _count(value: int, name: str, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def _sum(x: Tensor) -> Tensor:
    """Per-image sum, using double precision for objective comparisons."""
    return x.flatten(1).sum(1, dtype=torch.float64)


def _dot(x: Tensor, y: Tensor) -> Tensor:
    return _sum(x * y)


def _broadcast(x: Tensor, ref: Tensor) -> Tensor:
    return x.to(ref).reshape(-1, *([1] * (ref.ndim - 1)))


def _dct_last(x: Tensor) -> Tensor:
    """Orthonormal DCT-II, implemented with torch.fft; no scipy dependency."""
    n = x.shape[-1]
    extension = torch.cat((x, x.flip(-1)), dim=-1)
    spectrum = torch.fft.rfft(extension, dim=-1)[..., :n]
    angle = torch.arange(n, device=x.device, dtype=x.dtype) * (math.pi / (2 * n))
    raw = (spectrum * torch.complex(angle.cos(), -angle.sin())).real
    scale = x.new_full((n,), 1 / math.sqrt(2 * n))
    scale[0] = 1 / (2 * math.sqrt(n))
    return raw * scale


def _idct_last(x: Tensor) -> Tensor:
    n = x.shape[-1]
    angle = torch.arange(n, device=x.device, dtype=x.dtype) * (math.pi / (2 * n))
    scale = x.new_full((n,), math.sqrt(2 * n))
    scale[0] = 2 * math.sqrt(n)
    raw = x * scale
    spectrum = torch.complex(raw * angle.cos(), raw * angle.sin())
    spectrum = torch.cat((spectrum, torch.zeros_like(spectrum[..., :1])), dim=-1)
    return torch.fft.irfft(spectrum, n=2 * n, dim=-1)[..., :n]


def _spectral(x: Tensor, inverse: bool = False) -> Tensor:
    transform = _idct_last if inverse else _dct_last
    for axis in range(2, x.ndim):
        x = transform(x.movedim(axis, -1)).movedim(-1, axis)
    return x


class _GMRF:
    def __init__(self, ref: Tensor, mu: float, lambda0: float, lambda_c: float):
        self.mu, self.lambda0, self.lambda_c = mu, lambda0, lambda_c
        shape = (1, 1, *ref.shape[2:])
        self.eigenvalues = ref.new_full(shape, lambda0)
        self.degree = ref.new_zeros(shape)
        for axis, n in enumerate(ref.shape[2:], 2):
            axis_shape = [1] * ref.ndim
            axis_shape[axis] = n
            k = torch.arange(n, device=ref.device, dtype=ref.dtype)
            eigen = (2 - 2 * torch.cos(math.pi * k / n)).reshape(axis_shape)
            self.eigenvalues = self.eigenvalues + lambda_c * eigen
            degree = ref.new_full((n,), 2)
            degree[0] -= 1
            degree[-1] -= 1  # for n=1, degree is zero
            self.degree = self.degree + degree.reshape(axis_shape)

    def q(self, x: Tensor) -> Tensor:
        out = self.lambda0 * x
        if self.lambda_c:
            for axis in range(2, x.ndim):
                left, right = [slice(None)] * x.ndim, [slice(None)] * x.ndim
                left[axis], right[axis] = slice(None, -1), slice(1, None)
                difference = x[tuple(left)] - x[tuple(right)]
                out[tuple(left)] += self.lambda_c * difference
                out[tuple(right)] -= self.lambda_c * difference
        return out

    def moments(self, noisy_logits: Tensor, alpha: float, sigma2: float) -> tuple[Tensor, Tensor]:
        # K_t = (alpha^2 I + sigma_VP^2 Q)^-1.
        denominator = alpha * alpha + sigma2 * self.eigenvalues
        centered = noisy_logits - alpha * self.mu
        k_centered = _spectral(_spectral(centered) / denominator, inverse=True)
        mean = self.mu + alpha * k_centered
        # Return the eigenvalues of the EXACT conditional covariance.
        return mean, sigma2 / denominator

    def precision(self, x: Tensor, alpha: float, sigma2: float) -> Tensor:
        # C_M^-1 = alpha^2 / sigma_VP^2 I + Q.
        return (alpha * alpha / sigma2) * x + self.q(x)

    def precision_diagonal(self, alpha: float, sigma2: float) -> Tensor:
        return alpha * alpha / sigma2 + self.lambda0 + self.lambda_c * self.degree


def _pcg(
    apply: Callable[[Tensor], Tensor], rhs: Tensor, diagonal: Tensor,
    iterations: int, tolerance: float,
) -> Tensor:
    """Independent batched PCG solves; SPD operators only."""
    result = torch.zeros_like(rhs)
    residual = rhs.clone()
    z = residual / diagonal
    direction = z.clone()
    rz = _dot(residual, z)
    threshold = tolerance**2 * _dot(rhs, rhs)
    tiny = torch.finfo(torch.float64).tiny
    for _ in range(iterations):
        active = _dot(residual, residual) > threshold
        if not bool(active.any()):
            break
        product = apply(direction)
        denominator = _dot(direction, product)
        if bool(((denominator <= 0) & active).any()):
            raise RuntimeError('PCG lost positive definiteness; check scales and precision')
        step = torch.where(active, rz / denominator.clamp_min(tiny), 0)
        result += _broadcast(step, rhs) * direction
        residual -= _broadcast(step, rhs) * product
        z = residual / diagonal
        rz_new = _dot(residual, z)
        beta = torch.where(active, rz_new / rz.clamp_min(tiny), 0)
        direction = z + _broadcast(beta, rhs) * direction
        rz = rz_new
    return result


class JointPosteriorSDEPredictor(UADBasePredictor):
    """Callable predictor preserving the supplied sde_model and its schedule.

    tau, tau_in, tau_out, mu, lambda0, and lambda_c are model parameters,
    not automatically calibrated hyperparameters. Lambda values specify
    the CLEAN logit prior; diffusion accounts for their time dependence.
    No extra guidance strength, fixed mask prior, or dual variable is used.

    The image and mask have the same number of entries. For multiple image
    channels this implements a separate mask per channel, not a shared one.
    All objectives sum over non-batch coordinates; changing resolution does
    not silently change the balance by averaging only the likelihood.
    """

    def __init__(
        self, sde_model: nn.Module, *, likelihood: str,
        mu: float, lambda0: float, lambda_c: float = 0.0,
        tau: Optional[float] = None,
        tau_in: Optional[float] = None, tau_out: Optional[float] = None,
        num_steps: int = 30, proximal_iterations: int = 8,
        mask_newton_steps: int = 3, cg_iterations: int = 32,
        cg_tolerance: float = 1e-4, mask_tolerance: float = 1e-5,
        line_search_steps: int = 20, sampler: str = 'ancestral',
        device: Optional[str | torch.device] = None,
    ):
        if likelihood == 'gaussian':
            likelihood = 'mask_gaussian'
        if likelihood not in ('mask_gaussian', 'mixture'):
            raise ValueError("likelihood must be 'mask_gaussian' or 'mixture'")
        if sampler not in ('ancestral', 'ddim'):
            raise ValueError("sampler must be 'ancestral' or 'ddim'")
        if not callable(getattr(sde_model, 'denoise', None)):
            raise TypeError('sde_model must provide denoise(x_additive, physical_time)')
        for method in ('sigma', 'time_steps'):
            if not callable(getattr(getattr(sde_model, 'schedule', None), method, None)):
                raise TypeError(f'sde_model.schedule must provide {method}')
        self.sde_model = sde_model
        self.likelihood, self.sampler = likelihood, sampler
        self.mu = float(mu)
        if not math.isfinite(self.mu):
            raise ValueError('mu must be finite')
        self.lambda0 = _positive(lambda0, 'lambda0')
        self.lambda_c = _positive(lambda_c, 'lambda_c', zero=True)
        if likelihood == 'mask_gaussian':
            if tau is None or tau_in is not None or tau_out is not None:
                raise ValueError('mask_gaussian requires tau only; omit tau_in and tau_out')
            self.tau = _positive(tau, 'tau')
        else:
            if tau is not None or tau_in is None or tau_out is None:
                raise ValueError('mixture requires tau_in and tau_out only; omit tau')
            self.tau_in = _positive(tau_in, 'tau_in')
            self.tau_out = _positive(tau_out, 'tau_out')
            if not self.tau_in < self.tau_out:
                raise ValueError('mixture requires 0 < tau_in < tau_out')
        self.num_steps = _count(num_steps, 'num_steps', 2)
        self.proximal_iterations = _count(proximal_iterations, 'proximal_iterations')
        self.mask_newton_steps = _count(mask_newton_steps, 'mask_newton_steps')
        self.cg_iterations = _count(cg_iterations, 'cg_iterations')
        self.line_search_steps = _count(line_search_steps, 'line_search_steps')
        self.cg_tolerance = _positive(cg_tolerance, 'cg_tolerance')
        self.mask_tolerance = _positive(mask_tolerance, 'mask_tolerance')
        self.device = None if device is None else torch.device(device)

    def _gmrf(self, ref: Tensor) -> _GMRF:
        return _GMRF(ref, self.mu, self.lambda0, self.lambda_c)

    def _components(self, y: Tensor, x: Tensor, a: Tensor) -> tuple[Tensor, Tensor]:
        # Include component normalizers: -log(tau) affects responsibilities.
        residual = y - x
        inside = F.logsigmoid(a) - math.log(self.tau_in) - 0.5 * (residual / self.tau_in).square()
        outside = F.logsigmoid(-a) - math.log(self.tau_out) - 0.5 * (residual / self.tau_out).square()
        return inside, outside

    def responsibilities(self, y: Tensor, x: Tensor, a: Tensor) -> Tensor:
        """P(narrow component | y,x,a); distinct from the weight sigmoid(a)."""
        if self.likelihood != 'mixture':
            raise ValueError('responsibilities are defined for the mixture likelihood only')
        inside, outside = self._components(y, x, a)
        return torch.exp(inside - torch.logaddexp(inside, outside))

    def negative_log_likelihood(self, y: Tensor, x: Tensor, a: Tensor) -> Tensor:
        """Per-pixel NLL including all parameter-dependent normalizers.

        Omits only the common constant 0.5*log(2*pi) per pixel, and also
        log(tau) in the single Gaussian case (tau is fixed).
        """
        if self.likelihood == 'mask_gaussian':
            weighted = torch.sigmoid(a) * (y - x) / self.tau
            return 0.5 * weighted.square() + F.softplus(-a)
        inside, outside = self._components(y, x, a)
        return -torch.logaddexp(inside, outside)

    def _objective(
        self, y: Tensor, x: Tensor, a: Tensor, x_mean: Tensor, a_mean: Tensor,
        v: float, precision: Callable[[Tensor], Tensor],
    ) -> Tensor:
        delta = a - a_mean
        return (_sum(self.negative_log_likelihood(y, x, a))
                + 0.5 / v * _dot(x - x_mean, x - x_mean)
                + 0.5 * _dot(delta, precision(delta)))

    def _gaussian_image(self, y: Tensor, mean: Tensor, a: Tensor, v: float) -> Tensor:
        # Convex-combination form avoids the unbounded v*m^2/tau^2 ratio.
        weight = torch.sigmoid(math.log(v) - 2 * math.log(self.tau) + 2 * F.logsigmoid(a))
        return mean + weight * (y - mean)

    def _mixture_image(self, y: Tensor, mean: Tensor, r: Tensor, v: float) -> Tensor:
        log_w = torch.logaddexp(r.log() - 2 * math.log(self.tau_in),
                                torch.log1p(-r) - 2 * math.log(self.tau_out))
        weight = torch.sigmoid(math.log(v) + log_w)
        return mean + weight * (y - mean)

    def _logit_update(
        self, y: Tensor, x: Tensor, a: Tensor, mean: Tensor,
        precision: Callable[[Tensor], Tensor], precision_diagonal: Tensor,
        r: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Damped (modified) Newton; each accepted step decreases its block objective."""
        failed = torch.zeros(a.shape[0], dtype=torch.int64, device=a.device)

        def terms(value: Tensor, derivatives: bool = False):
            m = torch.sigmoid(value)
            if r is None:
                data = (m * (y - x) / self.tau).square()
                loss = 0.5 * data + F.softplus(-value)
                gradient = (1 - m) * (data - 1)
                # The true data Hessian can be negative. Its positive part
                # gives an SPD modified Newton system; line search uses the
                # original (not modified) objective.
                diagonal = data * (1 - m) * (2 - 3 * m).clamp_min(0) + m * (1 - m)
            else:
                loss = r * F.softplus(-value) + (1 - r) * F.softplus(value)
                gradient = m - r
                diagonal = m * (1 - m)
            delta = value - mean
            p_delta = precision(delta)
            cost = _sum(loss) + 0.5 * _dot(delta, p_delta)
            if derivatives:
                return cost, gradient + p_delta, diagonal
            return cost

        for _ in range(self.mask_newton_steps):
            cost, gradient, diagonal = terms(a, derivatives=True)
            active = gradient.flatten(1).square().mean(1).sqrt() > self.mask_tolerance
            if not bool(active.any()):
                break
            direction = -_pcg(lambda h: precision(h) + diagonal * h,
                              gradient, precision_diagonal + diagonal,
                              self.cg_iterations, self.cg_tolerance)
            slope = _dot(gradient, direction)
            if not bool(torch.isfinite(cost).all() and torch.isfinite(slope).all()):
                raise RuntimeError('Non-finite proximal objective; check image and likelihood scales')
            if bool(((slope >= 0) & active).any()):
                raise RuntimeError('The logit solver did not produce a descent direction')
            pending = active.clone()
            step = torch.ones_like(cost)
            updated = a.clone()
            for _ in range(self.line_search_steps):
                proposal = a + _broadcast(step, a) * direction
                proposal_cost = terms(proposal)
                accepted = pending & (proposal_cost <= cost + 1e-4 * step * slope)
                updated = torch.where(_broadcast(accepted, a).bool(), proposal, updated)
                pending &= ~accepted
                if not bool(pending.any()):
                    break
                step = torch.where(pending, step * 0.5, step)
            # Failed searches retain the old iterate. Report rather than
            # pretending that every inner problem was solved to convergence.
            failed += pending.to(failed)
            a = updated
        return a, failed

    @torch.no_grad()
    def proximal_correction(
        self, y: Tensor, image_mean: Tensor, logit_mean: Tensor, *,
        alpha: float, sigma2: float, _graph: Optional[_GMRF] = None,
    ) -> dict[str, Tensor]:
        """Solve the fixed-time surrogate approximately, with no network calls.

        sigma2 is the VP perturbation variance, NOT schedule.sigma(t)**2.
        Inputs must share shape/device and use float32 or float64.
        Returned objective_history has shape [iterations+1, B]. It includes
        the final exact image update for the mask-dependent Gaussian.
        """
        alpha = _positive(alpha, 'alpha')
        sigma2 = _positive(sigma2, 'sigma2')
        if not math.isclose(alpha * alpha + sigma2, 1, rel_tol=1e-5, abs_tol=1e-7):
            raise ValueError('VP coefficients must satisfy alpha**2 + sigma2 == 1')
        if y.ndim not in (3, 4, 5) or y.shape != image_mean.shape or y.shape != logit_mean.shape:
            raise ValueError('y and both means must share a [B,C,spatial...] shape')
        if y.dtype not in (torch.float32, torch.float64):
            raise ValueError('proximal_correction requires float32 or float64 inputs')
        for value in (image_mean, logit_mean):
            if value.dtype != y.dtype or value.device != y.device:
                raise ValueError('y and both means must share dtype and device')
        if not all(bool(torch.isfinite(z).all()) for z in (y, image_mean, logit_mean)):
            raise ValueError('Proximal inputs must be finite')
        graph = self._gmrf(y) if _graph is None else _graph
        precision = lambda h: graph.precision(h, alpha, sigma2)
        p_diagonal = graph.precision_diagonal(alpha, sigma2)
        x, a = image_mean.clone(), logit_mean.clone()
        objective = lambda u, b: self._objective(y, u, b, image_mean, logit_mean, sigma2, precision)
        history = [objective(x, a)]
        failed = torch.zeros(y.shape[0], dtype=torch.int64, device=y.device)
        for _ in range(self.proximal_iterations):
            if self.likelihood == 'mask_gaussian':
                x = self._gaussian_image(y, image_mean, a, sigma2)
                a, unsuccessful = self._logit_update(y, x, a, logit_mean, precision, p_diagonal)
            else:
                r = self.responsibilities(y, x, a)
                x = self._mixture_image(y, image_mean, r, sigma2)
                a, unsuccessful = self._logit_update(y, x, a, logit_mean, precision, p_diagonal, r)
            failed += unsuccessful
            history.append(objective(x, a))
        if self.likelihood == 'mask_gaussian':
            x = self._gaussian_image(y, image_mean, a, sigma2)
            history[-1] = objective(x, a)
        if not bool(torch.isfinite(x).all() and torch.isfinite(a).all() and torch.isfinite(history[-1]).all()):
            raise RuntimeError('Non-finite proximal solution; check scales and numerical precision')
        # Joint stationarity residual of the actual surrogate (not the EM
        # auxiliary function). Finite iterations need not make it small.
        m, residual = torch.sigmoid(a), y - x
        if self.likelihood == 'mask_gaussian':
            likelihood_grad_x = -m.square() * residual / self.tau**2
            likelihood_grad_a = (1 - m) * ((m * residual / self.tau).square() - 1)
        else:
            r = self.responsibilities(y, x, a)
            w = r / self.tau_in**2 + (1 - r) / self.tau_out**2
            likelihood_grad_x, likelihood_grad_a = -w * residual, m - r
        grad_x = likelihood_grad_x + (x - image_mean) / sigma2
        grad_a = likelihood_grad_a + precision(a - logit_mean)
        return {'image': x, 'logits': a,
                'objective_history': torch.stack(history),
                'gradient_rms': torch.sqrt((_dot(grad_x, grad_x) + _dot(grad_a, grad_a))
                                           / (2 * y[0].numel())),
                'failed_line_searches': failed}

    def _grid(self, y: Tensor) -> tuple[Tensor, list[float]]:
        ratios = torch.linspace(0, 1, self.num_steps, device=y.device, dtype=y.dtype)
        schedule = self.sde_model.schedule
        times = torch.as_tensor(schedule.time_steps(ratios), device=y.device, dtype=y.dtype).flatten()
        if times.numel() != self.num_steps or not bool(torch.isfinite(times).all()):
            raise ValueError('schedule.time_steps must return num_steps finite physical times')
        if not bool((times[:-1] > times[1:]).all()):
            raise ValueError('schedule.time_steps must produce strictly decreasing physical times')
        raw = [_positive(schedule.sigma(t), 'additive schedule sigma') for t in times]
        if not all(a > b for a, b in zip(raw[:-1], raw[1:])):
            raise ValueError('Scheduled additive noise levels must strictly decrease')
        # An explicit clean endpoint, not schedule.sigma(time=0), which for
        # EDM still equals sigma_min. No network call is made at this endpoint.
        return times, raw + [0.0]

    @staticmethod
    def _vp_transition(
        state: Tensor, clean: Tensor, r: float, r_next: float, *,
        sampler: str, generator: Optional[torch.Generator],
    ) -> Tensor:
        if r_next == 0:
            return clean
        alpha, alpha_next = 1 / math.hypot(1, r), 1 / math.hypot(1, r_next)
        sigma, sigma_next = r * alpha, r_next * alpha_next
        epsilon = (state - alpha * clean) / sigma
        if sampler == 'ddim':
            return alpha_next * clean + sigma_next * epsilon
        fraction = max(0.0, 1 - (r_next / r)**2)
        # sigma_next^2 * fraction equals the VP posterior transition
        # variance sigma_s^2 (1 - alpha_t^2/alpha_s^2) / sigma_t^2.
        std = sigma_next * math.sqrt(fraction)
        direction = sigma_next * (r_next / r)
        noise = torch.randn(state.shape, device=state.device, dtype=state.dtype, generator=generator)
        return alpha_next * clean + direction * epsilon + std * noise

    @torch.no_grad()
    def predict(
        self, y: Tensor, *, generator: Optional[torch.Generator] = None,
        initial_image_state: Optional[Tensor] = None,
        initial_logit_state: Optional[Tensor] = None,
        return_trajectory: bool = False,
    ) -> dict[str, Any]:
        """Sample an approximate joint posterior, returning clean image/mask.

        Initial states are normalized VP coordinates, nominally N(0,I), not
        additive EDM noisy images. Both must be supplied or both omitted.
        The terminal Gaussian approximates the diffused posterior only at
        sufficiently high noise. Explicit states override that initialization.
        Model weights/device are not changed. The input is moved to the
        requested device (or the model's device), using float32/float64 state
        arithmetic. Network inputs use the model parameter dtype.

        No gradients through the network or optimization are required.
        The existing sde_model.drift is not called: it omits the joint
        posterior correction and, for EDM, follows different coordinates.
        """
        if not isinstance(y, Tensor) or y.ndim not in (3, 4, 5) or not y.is_floating_point() or not y.numel():
            raise ValueError('y must be a nonempty floating [B,C,spatial...] tensor')
        model = self.sde_model
        parameter = next(model.parameters(), None)
        buffer = next(model.buffers(), None)
        reference = parameter if parameter is not None else buffer
        device = self.device if self.device is not None else (reference.device if reference is not None else y.device)
        if reference is not None and reference.device != device:
            raise ValueError('Move sde_model to predictor.device before prediction')
        dtype = torch.float64 if y.dtype == torch.float64 else torch.float32
        y = y.detach().to(device=device, dtype=dtype)
        if not bool(torch.isfinite(y).all()):
            raise ValueError('y contains non-finite values')
        network_dtype = parameter.dtype if parameter is not None else y.dtype
        times, raw = self._grid(y)
        if (initial_image_state is None) != (initial_logit_state is None):
            raise ValueError('Supply both initial states, or omit both')

        def initialize(value: Optional[Tensor]) -> Tensor:
            if value is None:
                return torch.randn(y.shape, device=y.device, dtype=y.dtype, generator=generator)
            if not isinstance(value, Tensor) or value.shape != y.shape or not value.is_floating_point():
                raise ValueError('Initial states must be floating tensors matching y.shape')
            value = value.detach().to(y).clone()
            if not bool(torch.isfinite(value).all()):
                raise ValueError('Initial states must be finite')
            return value

        image_state, logit_state = initialize(initial_image_state), initialize(initial_logit_state)
        graph = self._gmrf(y)
        trajectory = [] if return_trajectory else None
        history = []
        training_flags = [(module, module.training) for module in model.modules()]
        model.eval()
        try:
            if trajectory is not None:
                trajectory.append({'image': image_state.cpu().clone(), 'logits': logit_state.cpu().clone()})
            for index, time in enumerate(times):
                r, r_next = raw[index], raw[index + 1]
                alpha = 1 / math.hypot(1, r)
                sigma2 = (r * alpha)**2
                # SDE.denoise already applies the checkpoint's preconditioning.
                model_time = time.to(dtype=network_dtype).expand(y.shape[0], *([1] * (y.ndim - 1)))
                image_mean = model.denoise((image_state / alpha).to(network_dtype), model_time)
                if not isinstance(image_mean, Tensor) or image_mean.shape != y.shape:
                    raise ValueError('sde_model.denoise must return a clean image matching y.shape')
                image_mean = image_mean.to(y)

                
                
                logit_mean, _ = graph.moments(logit_state, alpha, sigma2)
                result = self.proximal_correction(y, image_mean, logit_mean,
                                                 alpha=alpha, sigma2=sigma2, _graph=graph)

                

                clean_image, clean_logits = result['image'], result['logits']

#                if index % 100 == 0:
#                    fig , axes = plt.subplots(1,3)
#                    axes[0].imshow(plot_im(image_mean), vmin = -1, vmax =1, cmap = "gray")
 #                   axes[1].imshow(plot_im(clean_image), vmin = -1, vmax =1, cmap = "gray")
 #                   axes[2].imshow(plot_im(logit_mean), vmin = -1, vmax =1, cmap = "gray")
  #                  plt.show()

                # Prior score + alpha/sigma2 * (mode - prior mean)
                # simplifies to (alpha * mode - current state) / sigma2.
                # The VP updates below use this score through its clean estimate.
                image_state = self._vp_transition(image_state, clean_image, r, r_next,
                                                   sampler=self.sampler, generator=generator)
                logit_state = self._vp_transition(logit_state, clean_logits, r, r_next,
                                                   sampler=self.sampler, generator=generator)
                costs = result['objective_history']
                history.append({'time': float(time), 'sigma_additive': r,
                                'alpha': alpha, 'sigma_vp_squared': sigma2,
                                'objective_initial': costs[0].cpu(), 'objective_final': costs[-1].cpu(),
                                'objective_history': costs.cpu(),
                                'gradient_rms': result['gradient_rms'].cpu(),
                                'failed_line_searches': result['failed_line_searches'].cpu()})
                if trajectory is not None:
                    trajectory.append({'image': image_state.cpu().clone(), 'logits': logit_state.cpu().clone()})
        finally:
            for module, training in training_flags:
                module.training = training
        consistency = torch.sigmoid(clean_logits)
        output = {'reconstruction': clean_image, 'mask_logits': clean_logits,
                  'consistency_mask': consistency, 'anomaly_map': 1 - consistency,
                  'residual_map': (y - clean_image).abs(),
                  'history': history, 'likelihood': self.likelihood, 'sampler': self.sampler,
                  'network_evaluations': len(times)}
        if self.likelihood == 'mixture':
            r = self.responsibilities(y, clean_image, clean_logits)
            output['inlier_responsibility'] = r
            output['anomaly_responsibility'] = 1 - r
        if trajectory is not None:
            output['trajectory'] = trajectory
        return output

    def __call__(self, y: Tensor, **kwargs: Any) -> dict[str, Any]:
        return self.predict(y, **kwargs)
