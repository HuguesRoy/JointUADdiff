from __future__ import annotations

import torch

def _num_train_steps(schedule) -> int:
    T = schedule.timesteps
    if torch.is_tensor(T):
        return int(T.item()) if T.ndim == 0 else int(T.numel())
    return int(T)


class DDIMSampler:
    """Sample discrete diffusion trajectories with optional stochasticity.

    ``eta=0`` is deterministic. A timestep grid may skip training indices;
    the final transition targets the clean image at index ``-1``.
    """

    def __init__(self, model, eta: float = 0.0, clip_x0: bool = False, x0_clip_value: float = 1.0):
        self.model = model
        self.network = model.network
        self.schedule = model.schedule
        self.noise_fn = model.noise_fn

        self.eta = float(eta)
        self.clip_x0 = bool(clip_x0)
        self.x0_clip_value = float(x0_clip_value)

    def _expand_like(self, c, x):
        if not torch.is_tensor(c):
            c = torch.tensor(c, device=x.device, dtype=x.dtype)
        c = c.to(device=x.device, dtype=x.dtype)
        if c.dim() == 0:
            c = c.expand(x.shape[0])
        return c.view(-1, *([1] * (x.ndim - 1)))

    def _batch_time(self, t, x):
        if not torch.is_tensor(t):
            t = torch.tensor(t, device=x.device)
        t = t.to(device=x.device)
        if t.dim() == 0:
            t = t.expand(x.shape[0])
        return t.long()

    def _expand_mask_like(self, mask, x):
        if not torch.is_tensor(mask):
            mask = torch.tensor(mask, device=x.device)
        mask = mask.to(device=x.device, dtype=torch.bool)
        if mask.dim() == 0:
            mask = mask.expand(x.shape[0])
        return mask.view(-1, *([1] * (x.ndim - 1)))

    def redefine_schedule(self, inference_steps: int, device=None, t_max: int | None = None):
        T = _num_train_steps(self.schedule)
        if t_max is None:
            t_max = T - 1

        if inference_steps < 1:
            raise ValueError("inference_steps must be positive.")
        if inference_steps > t_max + 1:
            inference_steps = t_max + 1

        device = device if device is not None else self.schedule.alphas_cum.device

        time_grid = torch.linspace(
            t_max,
            0,
            inference_steps,
            device=device,
        ).round().long()

        return torch.unique_consecutive(time_grid)

    def predict_x0_and_eps(self, pred, x_t, time_step):
        time_step = self._batch_time(time_step, x_t)

        alpha_bar_t = self.schedule.alphas_cum[time_step]
        alpha_bar_t = self._expand_like(alpha_bar_t, x_t)

        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=1e-12))

        if self.model.loss_type == "data":
            x0_pred = pred
            eps_pred = (x_t - sqrt_alpha_bar_t * x0_pred) / sqrt_one_minus_alpha_bar_t

        elif self.model.loss_type == "noise":
            eps_pred = pred
            x0_pred = (x_t - sqrt_one_minus_alpha_bar_t * eps_pred) / sqrt_alpha_bar_t

        elif self.model.loss_type == "score":
            score_pred = pred
            eps_pred = -sqrt_one_minus_alpha_bar_t * score_pred
            x0_pred = (x_t + (1.0 - alpha_bar_t) * score_pred) / sqrt_alpha_bar_t

        else:
            raise ValueError(f"Unknown loss_type: {self.model.loss_type}")

        if self.clip_x0:
            x0_pred = torch.clamp(x0_pred, -self.x0_clip_value, self.x0_clip_value)
            eps_pred = (x_t - sqrt_alpha_bar_t * x0_pred) / sqrt_one_minus_alpha_bar_t

        return x0_pred, eps_pred

    @torch.no_grad()
    def q_sample(self, x_0, time_step, noise=None):
        """
        Forward DDPM marginal q(x_t | x_0).
        """
        self.schedule.to(x_0.device)
        time_step = self._batch_time(time_step, x_0)

        if noise is None:
            noise = self.noise_fn(x_0)
        else:
            noise = noise.to(device=x_0.device, dtype=x_0.dtype)
            if noise.shape != x_0.shape:
                raise ValueError(f"noise has shape {tuple(noise.shape)}, expected {tuple(x_0.shape)}.")

        alpha_bar_t = self.schedule.alphas_cum[time_step]
        alpha_bar_t = self._expand_like(alpha_bar_t, x_0)

        return (
            torch.sqrt(alpha_bar_t) * x_0
            + torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=0.0)) * noise
        )

    @torch.no_grad()
    def step(self, x_t, time_step, prev_time_step):
        out = self.step_from_xt(
            x_t=x_t,
            t_cur=time_step,
            t_next=prev_time_step,
        )
        return out["x_prev"]

    @torch.no_grad()
    def step_from_xt(self, x_t, t_cur, t_next):
        """
        One DDIM reverse step from x_{t_cur} to x_{t_next}.

        Parameters
        ----------
        x_t : torch.Tensor
            Current noisy image.
        t_cur : int or torch.Tensor
            Current time index.
        t_next : int or torch.Tensor
            Next lower time index. Can be -1 for the final clean step.

        Returns
        -------
        dict
            x_prev: sample at t_next, or x0_pred when t_cur == 0.
            pred_x0: predicted clean image.
            pred_eps: predicted noise.
        """
        self.schedule.to(x_t.device)
        time_step = self._batch_time(t_cur, x_t)
        prev_time_step = self._batch_time(t_next, x_t)

        if torch.any(prev_time_step >= time_step):
            raise ValueError(
                "DDIM reverse step expects t_next < t_cur. "
                f"Got t_cur={time_step.detach().cpu().tolist()}, "
                f"t_next={prev_time_step.detach().cpu().tolist()}."
            )

        pred = self.network(x_t, time_step)
        x0_pred, eps_pred = self.predict_x0_and_eps(pred, x_t, time_step)

        alpha_bar_t = self.schedule.alphas_cum[time_step]
        alpha_bar_t = self._expand_like(alpha_bar_t, x_t)

        alpha_bar_prev = torch.where(
            prev_time_step >= 0,
            self.schedule.alphas_cum[torch.clamp(prev_time_step, min=0)],
            torch.ones_like(prev_time_step, dtype=x_t.dtype, device=x_t.device),
        )
        alpha_bar_prev = self._expand_like(alpha_bar_prev, x_t)

        sigma_t = self.eta * torch.sqrt(
            torch.clamp(
                ((1.0 - alpha_bar_prev) / torch.clamp(1.0 - alpha_bar_t, min=1e-12))
                * (1.0 - alpha_bar_t / torch.clamp(alpha_bar_prev, min=1e-12)),
                min=0.0,
            )
        )

        direction_coeff = torch.sqrt(
            torch.clamp(1.0 - alpha_bar_prev - sigma_t**2, min=0.0)
        )

        noise = self.noise_fn(x_t)

        x_prev = (
            torch.sqrt(alpha_bar_prev) * x0_pred
            + direction_coeff * eps_pred
            + sigma_t * noise
        )

        final_mask = self._expand_mask_like(time_step == 0, x_t)
        x_prev = torch.where(final_mask, x0_pred, x_prev)

        return {
            "x_prev": x_prev,
            "pred_x0": x0_pred,
            "pred_eps": eps_pred,
        }

    @torch.no_grad()
    def sample(self, shape, device, steps=None, x_init=None, return_trajectory=False):
        T = _num_train_steps(self.schedule)
        steps = T if steps is None else steps

        if x_init is None:
            x_t = self.noise_fn(torch.empty(shape, device=device))
        else:
            x_t = x_init.to(device)
            if tuple(x_t.shape) != tuple(shape):
                raise ValueError(f"x_init has shape {tuple(x_t.shape)}, expected {tuple(shape)}.")

        time_grid = self.redefine_schedule(steps, device=device, t_max=T - 1)

        trajectory = [x_t] if return_trajectory else None
        batch_size = shape[0]

        for i, t in enumerate(time_grid):
            time_step = torch.full((batch_size,), int(t.item()), device=device, dtype=torch.long)
            prev_t = int(time_grid[i + 1].item()) if i + 1 < len(time_grid) else -1
            prev_time_step = torch.full((batch_size,), prev_t, device=device, dtype=torch.long)

            x_t = self.step(x_t, time_step, prev_time_step)

            if return_trajectory:
                trajectory.append(x_t)

        return (x_t, trajectory) if return_trajectory else x_t

    @torch.no_grad()
    def sample_from_xt(
        self,
        x_0,
        time_step_star,
        steps: int = 50,
        noise=None,
        return_trajectory: bool = False,
    ):
        device = x_0.device
        batch_size = x_0.shape[0]

        T = _num_train_steps(self.schedule)

        time_step_star = self._batch_time(time_step_star, x_0)

        if torch.any(time_step_star < 0):
            raise ValueError("time_step_star must be nonnegative.")
        if torch.any(time_step_star >= T):
            raise ValueError(f"time_step_star must be smaller than schedule.timesteps={T}.")
        if steps <= 0:
            raise ValueError("steps must be positive.")

        t_star_max = int(time_step_star.max().item())

        x_t = self.q_sample(x_0, time_step_star, noise=noise)
        x_t_star = x_t.clone()

        time_grid = self.redefine_schedule(steps, device=device, t_max=t_star_max)
        trajectory = [x_t] if return_trajectory else None

        for i, t in enumerate(time_grid):
            time_step = torch.full((batch_size,), int(t.item()), device=device, dtype=torch.long)
            active_mask = self._expand_mask_like(time_step <= time_step_star, x_t)

            prev_t = int(time_grid[i + 1].item()) if i + 1 < len(time_grid) else -1
            prev_time_step = torch.full((batch_size,), prev_t, device=device, dtype=torch.long)

            x_prev = self.step(x_t, time_step, prev_time_step)
            x_t = torch.where(active_mask, x_prev, x_t)

            if return_trajectory:
                trajectory.append(x_t)

        return (x_t, trajectory, x_t_star) if return_trajectory else x_t


class DDPMSampler:
    """Sample the ancestral posterior at every adjacent training timestep."""

    def __init__(self, model, clip_x0: bool = False, x0_clip_value: float = 1.0):
        self.model = model
        self.network = model.network
        self.schedule = model.schedule
        self.noise_fn = model.noise_fn

        self.clip_x0 = bool(clip_x0)
        self.x0_clip_value = float(x0_clip_value)

    def _expand_like(self, c, x):
        if not torch.is_tensor(c):
            c = torch.tensor(c, device=x.device, dtype=x.dtype)
        c = c.to(device=x.device, dtype=x.dtype)
        if c.dim() == 0:
            c = c.expand(x.shape[0])
        return c.view(-1, *([1] * (x.ndim - 1)))

    def _batch_time(self, t, x):
        if not torch.is_tensor(t):
            t = torch.tensor(t, device=x.device)
        t = t.to(device=x.device)
        if t.dim() == 0:
            t = t.expand(x.shape[0])
        return t.long()

    def _alpha_bar(self, t, x):
        t = self._batch_time(t, x)
        alpha_bar = self.schedule.alphas_cum[t]
        return self._expand_like(alpha_bar, x)

    def _expand_mask_like(self, mask, x):
        if not torch.is_tensor(mask):
            mask = torch.tensor(mask, device=x.device)
        mask = mask.to(device=x.device, dtype=torch.bool)
        if mask.dim() == 0:
            mask = mask.expand(x.shape[0])
        return mask.view(-1, *([1] * (x.ndim - 1)))

    def _alpha_bar_prev(self, t, x):
        t = self._batch_time(t, x)
        t_prev = torch.clamp(t - 1, min=0)

        alpha_bar_prev = torch.where(
            t > 0,
            self.schedule.alphas_cum[t_prev],
            torch.ones_like(t, dtype=x.dtype, device=x.device),
        )

        return self._expand_like(alpha_bar_prev, x)

    def predict_x0_and_eps(self, pred, x_t, time_step):
        time_step = self._batch_time(time_step, x_t)

        alpha_bar_t = self._alpha_bar(time_step, x_t)

        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=1e-12))

        if self.model.loss_type == "data":
            x0_pred = pred
            eps_pred = (x_t - sqrt_alpha_bar_t * x0_pred) / sqrt_one_minus_alpha_bar_t

        elif self.model.loss_type == "noise":
            eps_pred = pred
            x0_pred = (x_t - sqrt_one_minus_alpha_bar_t * eps_pred) / sqrt_alpha_bar_t

        elif self.model.loss_type == "score":
            score_pred = pred
            eps_pred = -sqrt_one_minus_alpha_bar_t * score_pred
            x0_pred = (x_t + (1.0 - alpha_bar_t) * score_pred) / sqrt_alpha_bar_t

        else:
            raise ValueError(f"Unknown loss_type: {self.model.loss_type}")

        if self.clip_x0:
            x0_pred = torch.clamp(x0_pred, -self.x0_clip_value, self.x0_clip_value)
            eps_pred = (x_t - sqrt_alpha_bar_t * x0_pred) / sqrt_one_minus_alpha_bar_t

        return x0_pred, eps_pred

    @torch.no_grad()
    def q_sample(self, x_0, time_step, noise=None):
        """
        Forward DDPM marginal q(x_t | x_0).
        """
        self.schedule.to(x_0.device)
        time_step = self._batch_time(time_step, x_0)

        if noise is None:
            noise = self.noise_fn(x_0)
        else:
            noise = noise.to(device=x_0.device, dtype=x_0.dtype)
            if noise.shape != x_0.shape:
                raise ValueError(f"noise has shape {tuple(noise.shape)}, expected {tuple(x_0.shape)}.")

        alpha_bar_t = self.schedule.alphas_cum[time_step]
        alpha_bar_t = self._expand_like(alpha_bar_t, x_0)

        return (
            torch.sqrt(alpha_bar_t) * x_0
            + torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=0.0)) * noise
        )

    @torch.no_grad()
    def step(self, x_t, time_step):
        out = self.step_from_xt(
            x_t=x_t,
            t_cur=time_step,
            t_next=None,
        )
        return out["x_prev"]

    @torch.no_grad()
    def step_from_xt(self, x_t, t_cur, t_next=None):
        """
        One DDPM ancestral reverse step from x_t at t_cur to t_cur - 1.

        DDPM cannot skip time indices. Therefore, t_next must be either None,
        t_cur - 1, or -1 when t_cur == 0.

        Returns
        -------
        dict
            x_prev: sample at t_cur - 1, or x0_pred when t_cur == 0.
            pred_x0: predicted clean image.
            pred_eps: predicted noise.
        """
        self.schedule.to(x_t.device)
        time_step = self._batch_time(t_cur, x_t)

        if t_next is not None:
            prev_time_step = self._batch_time(t_next, x_t)
            expected_prev = time_step - 1
            valid_prev = (prev_time_step == expected_prev) | ((time_step == 0) & (prev_time_step == -1))

            if not torch.all(valid_prev):
                raise ValueError(
                    "DDPM ancestral step cannot skip steps. Expected t_next=t_cur-1 "
                    "or t_next=-1 when t_cur=0. "
                    f"Got t_cur={time_step.detach().cpu().tolist()}, "
                    f"t_next={prev_time_step.detach().cpu().tolist()}."
                )

        pred = self.network(x_t, time_step)
        x0_pred, eps_pred = self.predict_x0_and_eps(pred, x_t, time_step)

        beta_t = self._expand_like(self.schedule.betas[time_step], x_t)
        alpha_t = self._expand_like(self.schedule.alphas[time_step], x_t)
        alpha_bar_t = self._expand_like(self.schedule.alphas_cum[time_step], x_t)

        alpha_bar_prev = self._alpha_bar_prev(time_step, x_t)

        model_mean = (
            1.0 / torch.sqrt(alpha_t)
            * (
                x_t
                - beta_t / torch.sqrt(torch.clamp(1.0 - alpha_bar_t, min=1e-12))
                * eps_pred
            )
        )

        posterior_variance = (
            beta_t
            * (1.0 - alpha_bar_prev)
            / torch.clamp(1.0 - alpha_bar_t, min=1e-12)
        )

        noise = self.noise_fn(x_t)
        nonzero_mask = self._expand_mask_like(time_step > 0, x_t).to(x_t.dtype)

        x_prev = model_mean + nonzero_mask * torch.sqrt(
            torch.clamp(posterior_variance, min=0.0)
        ) * noise

        final_mask = self._expand_mask_like(time_step == 0, x_t)
        x_prev = torch.where(final_mask, x0_pred, x_prev)

        return {
            "x_prev": x_prev,
            "pred_x0": x0_pred,
            "pred_eps": eps_pred,
        }

    @torch.no_grad()
    def sample(self, shape, device, x_init=None, return_trajectory=False):
        T = _num_train_steps(self.schedule)

        if x_init is None:
            x_t = self.noise_fn(torch.empty(shape, device=device))
        else:
            x_t = x_init.to(device)
            if tuple(x_t.shape) != tuple(shape):
                raise ValueError(f"x_init has shape {tuple(x_t.shape)}, expected {tuple(shape)}.")

        trajectory = [x_t] if return_trajectory else None
        batch_size = shape[0]

        for t in reversed(range(T)):
            time_step = torch.full((batch_size,), t, device=device, dtype=torch.long)
            x_t = self.step(x_t, time_step)

            if return_trajectory:
                trajectory.append(x_t)

        return (x_t, trajectory) if return_trajectory else x_t

    @torch.no_grad()
    def sample_from_xt(
        self,
        x_0,
        time_step_star,
        steps=None,
        noise=None,
        return_trajectory: bool = False,
    ):
        device = x_0.device
        batch_size = x_0.shape[0]

        T = _num_train_steps(self.schedule)

        time_step_star = self._batch_time(time_step_star, x_0)

        if torch.any(time_step_star < 0):
            raise ValueError("time_step_star must be nonnegative.")
        if torch.any(time_step_star >= T):
            raise ValueError(f"time_step_star must be smaller than schedule.timesteps={T}.")

        t_star_max = int(time_step_star.max().item())

        if steps is not None and steps != t_star_max + 1:
            raise ValueError(
                "DDPM ancestral sampling requires adjacent reverse steps. "
                f"For max(time_step_star)={t_star_max}, use steps={t_star_max + 1}. "
                "Use DDIMSampler for accelerated sampling."
            )

        x_t = self.q_sample(x_0, time_step_star, noise=noise)
        x_t_star = x_t.clone()
        trajectory = [x_t] if return_trajectory else None

        for t in reversed(range(t_star_max + 1)):
            time_step = torch.full((batch_size,), t, device=device, dtype=torch.long)
            active_mask = self._expand_mask_like(time_step <= time_step_star, x_t)

            x_prev = self.step(x_t, time_step)
            x_t = torch.where(active_mask, x_prev, x_t)

            if return_trajectory:
                trajectory.append(x_t)

        return (x_t, trajectory, x_t_star) if return_trajectory else x_t
