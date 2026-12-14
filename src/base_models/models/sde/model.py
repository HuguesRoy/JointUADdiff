from __future__ import annotations

from typing import Dict, Union

import torch
import torch.nn as nn

from base_models import BaseModel


class SDE(BaseModel):

    def __init__(
        self,
        network: nn.Module,
        schedule,
        model_config,
    ):
        super().__init__()

        self._init_config(model_config)
        self.network = network
        self.schedule = schedule

    def _init_config(self, model_config):
        self.loss_type = model_config.loss_type

    def _device(self):
        return next(self.parameters()).device

    def train_step(self, dict_ord: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = dict_ord["image"]

        sigma = self.schedule.sample_sigma(x).to(device=x.device, dtype=x.dtype)

        c_skip = self.schedule.c_skip(sigma)
        c_out = self.schedule.c_out(sigma)
        c_in = self.schedule.c_in(sigma)
        c_noise = self.schedule.c_noise(sigma)

        noise = torch.randn_like(x)
        x_noise = x + sigma * noise

        if self.loss_type == "edm_loss":
            f_pred = self.network(c_in * x_noise, c_noise.view(-1))

            f_target = (x - c_skip * x_noise) / c_out

            loss_weight = self.schedule.loss_weight(sigma)

            mse = (f_pred - f_target).pow(2)

    
            loss = (loss_weight * c_out.pow(2) * mse).mean()

        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

        return loss

    @torch.no_grad()
    def denoise(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        EDM denoiser D(x, t).

        Here the network predicts epsilon-like residual f.
        With c_skip = 1 and c_out = -sigma:
            D(x, t) = x - sigma(t) f_theta(c_in x, c_noise).
        """
        sigma = self.schedule.sigma(t).to(device=x.device, dtype=x.dtype)

        c_skip = self.schedule.c_skip(sigma)
        c_out = self.schedule.c_out(sigma)
        c_in = self.schedule.c_in(sigma)
        c_noise = self.schedule.c_noise(sigma)

        f_pred = self.network(
            c_in * x,
            c_noise.view(-1),
        )

        return c_skip * x + c_out * f_pred

    @torch.no_grad()
    def sample_train(self, n_samples: int, batch) -> torch.Tensor:
        was_training = self.training
        self.eval()

        try:
            device = self._device()
            images = batch["image"].to(device)

            n = int(n_samples**0.5)
            if n * n != n_samples:
                raise ValueError("n_samples must be a perfect square for visualization.")

            if images.size(0) < n_samples:
                raise ValueError(
                    f"Not enough images in batch: got {images.size(0)}, need {n_samples}."
                )

            x = images[:n_samples]

            sigma = self.schedule.sample_sigma(x).to(device=x.device, dtype=x.dtype)

            c_skip = self.schedule.c_skip(sigma)
            c_out = self.schedule.c_out(sigma)
            c_in = self.schedule.c_in(sigma)
            c_noise = self.schedule.c_noise(sigma)

            noise = torch.randn_like(x)
            x_noise = x + sigma * noise

            if self.loss_type == "edm_loss":
                f_pred = self.network(c_in * x_noise, c_noise.view(-1))
                rec = c_skip * x_noise + c_out * f_pred
            else:
                raise ValueError(f"Unknown loss_type: {self.loss_type}")

            out = torch.cat([x_noise, rec], dim=0)
            return out

        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def drift(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Probability-flow ODE drift for the scaled VP EDM path.
        """
        t = torch.as_tensor(t, device=x.device, dtype=x.dtype)

        sigma = self.schedule.sigma(t).to(device=x.device, dtype=x.dtype)
        sigma_derivative = self.schedule.sigma_derivative(t).to(device=x.device, dtype=x.dtype)

        scaling = self.schedule.scaling(t).to(device=x.device, dtype=x.dtype)
        scaling_derivative = self.schedule.scaling_derivative(t).to(device=x.device, dtype=x.dtype)

        c_skip = self.schedule.c_skip(sigma)
        c_out = self.schedule.c_out(sigma)
        c_in = self.schedule.c_in(sigma)
        c_noise = self.schedule.c_noise(sigma)

        if self.loss_type == "edm_loss":
            f_pred = self.network(
                c_in * x / scaling,
                c_noise.view(-1),
            )

            d_pred = c_skip * x / scaling + c_out * f_pred

        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

        drift_1 = (sigma_derivative / sigma + scaling_derivative / scaling) * x
        drift_2 = -sigma_derivative * scaling * d_pred / sigma

        return drift_1 + drift_2

    def make_time_grid(
        self,
        steps: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Returns decreasing physical time values from t=1 to t=0.
        """
        if steps < 2:
            raise ValueError("steps must be at least 2.")

        ratios = torch.linspace(0.0, 1.0, steps, device=device, dtype=dtype)

        times = self.schedule.time_steps(ratios)
        sigmas = self.schedule.sigma(times)
        times_hat = self.schedule.sigma_inv(sigmas).view(-1)

        # Explicitly integrate to t = 0.
        times_hat = torch.cat(
            [
                times_hat,
                torch.zeros(1, device=device, dtype=dtype),
            ],
            dim=0,
        )

        return times_hat

    @torch.no_grad()
    def sample_ode(
        self,
        batch_size: int = 1,
        dims: tuple = (1, 16),
        steps: int = 10,
        device: Union[str, torch.device] = "cuda",
        return_traj: bool = False,
    ):
        """
        Deterministic probability-flow ODE sampler.
        """
        was_training = self.training
        self.eval()

        try:
            device = torch.device(device)
            dtype = next(self.parameters()).dtype

            times = self.make_time_grid(
                steps=steps,
                device=device,
                dtype=dtype,
            )

            t0 = times[0]
            sigma0 = self.schedule.sigma(t0).to(device=device, dtype=dtype)
            s0 = self.schedule.scaling(t0).to(device=device, dtype=dtype)

            x = torch.randn(
                batch_size,
                *dims,
                device=device,
                dtype=dtype,
            ) * sigma0 * s0

            traj = [x.detach().cpu()] if return_traj else None

            for i in range(len(times) - 1):
                time_i = times[i]
                time_next = times[i + 1]

                dt = time_next - time_i
                dx = self.drift(x, time_i)

                x = x + dx * dt

                if return_traj:
                    traj.append(x.detach().cpu())

            if return_traj:
                return x, torch.stack(traj, dim=0)

            return x

        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def sample_ode_from_x0(
        self,
        x_0: torch.Tensor,
        t_star: float,
        steps: int = 4,
        return_traj: bool = False,
    ):
        """
        Starts from a corrupted version of x_0 at ratio t_star and integrates
        the probability-flow ODE toward clean time.
        """
        was_training = self.training
        self.eval()

        try:
            device = x_0.device
            dtype = x_0.dtype

            t_star = float(t_star)

            if not (0.0 <= t_star <= 1.0):
                raise ValueError(f"t_star must be in [0, 1], got {t_star}.")

            ratios = torch.linspace(
                t_star,
                1.0,
                steps,
                device=device,
                dtype=dtype,
            )

            times = self.schedule.time_steps(ratios)
            sigmas = self.schedule.sigma(times)
            times_hat = self.schedule.sigma_inv(sigmas).view(-1)

            times_hat = torch.cat(
                [
                    times_hat,
                    torch.zeros(1, device=device, dtype=dtype),
                ],
                dim=0,
            )

            t0 = times_hat[0]

            sigma0 = self.schedule.sigma(t0).to(device=device, dtype=dtype)
            s0 = self.schedule.scaling(t0).to(device=device, dtype=dtype)

            x = x_0 * s0 + torch.randn_like(x_0) * sigma0 * s0

            traj = [x.detach().cpu()] if return_traj else None

            for i in range(len(times_hat) - 1):
                time_i = times_hat[i]
                time_next = times_hat[i + 1]

                dt = time_next - time_i
                dx = self.drift(x, time_i)

                x = x + dx * dt

                if return_traj:
                    traj.append(x.detach().cpu())

            if return_traj:
                return x, torch.stack(traj, dim=0)

            return x

        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def sample_sde_from_x0(
        self,
        x_0: torch.Tensor,
        t_star: float,
        steps: int = 4,
    ):
        raise NotImplementedError(
            "sample_sde_from_x0 is not implemented. The current code only defines "
            "the probability-flow ODE drift. Do not call this as an SDE sampler unless "
            "you add the matching reverse-SDE diffusion term."
        )

    def sample_from_x0_t(
        self,
        x_0: torch.Tensor,
        t_star: float,
        steps: int = 100,
        pfode: bool = True,
        return_traj: bool = False,
    ):
        if pfode:
            return self.sample_ode_from_x0(
                x_0=x_0,
                t_star=t_star,
                steps=steps,
                return_traj=return_traj,
            )

        return self.sample_sde_from_x0(
            x_0=x_0,
            t_star=t_star,
            steps=steps,
        )
