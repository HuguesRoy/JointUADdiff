from __future__ import annotations
import torch
import torch.nn as nn
from typing import Tuple
from base_models import LatentBaseModel

class LDM(LatentBaseModel):
    """Train a discrete variance preserving diffusion model.

    ``loss_type`` selects whether the network predicts clean data, noise, or
    the score. The schedule stores cumulative alpha coefficients indexed by
    integer training timesteps.
    """


    def __init__(self,
                encoder_decoder: nn.Module,
                network : nn.Module,
                schedule,
                model_config):

        super().__init__(
            encoder_decoder=encoder_decoder,
        )

        self.network = network
        self.schedule = schedule

        self._init_config(model_config)

        self.noise_fn = lambda x : torch.randn_like(x)

    def _init_config(self, model_config):

        self.loss_type = getattr(
            model_config,
            "loss_type",
            "noise"
        )

        self.vae_scaling_factor = getattr(
            model_config,
            "vae_scaling_factor",
            0.18215,
        )

        self.latent_channels = getattr(
            model_config,
            "latent_channels",
            getattr(self.network, "channels", 4),
        )
    
    # ================================================================
    # VAE utilities
    # ================================================================


    @staticmethod
    def _get_latent_posterior(
        encoded,
    ):

        if hasattr(
            encoded,
            "latent_dist",
        ):

            return encoded.latent_dist

        return encoded

    @torch.no_grad()
    def _encode_latent(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:

        encoded = (
            self.encoder_decoder
            .model
            .encode(x)
        )

        posterior = (
            self._get_latent_posterior(
                encoded
            )
        )

        latent = posterior.sample()

        latent = (
            latent
            * self.vae_scaling_factor
        )

        return latent
    
    def mean_forward(self, time_step):
        return torch.sqrt(self.schedule.alphas_cum[time_step])
    
    def std_forward(self, time_step):
        return torch.sqrt(1-self.schedule.alphas_cum[time_step])
    
    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _expand_like(self, c, x):
        """
        Expand a scalar or [B]-tensor coefficient to shape [B, 1, ..., 1]
        so that it broadcasts correctly with x.
        """
        if not torch.is_tensor(c):
            c = torch.tensor(c, device=x.device, dtype=x.dtype)
        c = c.to(device=x.device, dtype=x.dtype)

        if c.dim() == 0:
            c = c.expand(x.shape[0])

        return c.view(-1, *([1] * (x.ndim - 1)))

    def _batch_time(self, t, x):
        """
        Make sure time is a [B]-tensor on the same device/dtype as x.
        """
        if not torch.is_tensor(t):
            t = torch.tensor(t, device=x.device, dtype=x.dtype)
        t = t.to(device=x.device, dtype=x.dtype)

        if t.dim() == 0:
            t = t.expand(x.shape[0])

        return t.long()

    def train_step(self, dict_ord):

        x = dict_ord["image"]
        self.schedule.to(x.device)

        with torch.no_grad():

            x = self._encode_latent(
                x
            )
        
        times_step = self.schedule.sample_time(x.shape[0])

        scal = self._expand_like(self.mean_forward(times_step),x)
        sigma = self._expand_like(self.std_forward(times_step),x)

        noise = self.noise_fn(x).to(x.device)

        x_noise = scal * x + sigma * noise
        if self.loss_type == "data":
            f_pred = self.network(x_noise, times_step.view(-1,))
            loss = torch.mean((f_pred - x)**2)

        elif self.loss_type == "noise":
            f_pred = self.network(x_noise, times_step.view(-1,))
            loss = torch.mean((f_pred - noise)**2)

        elif self.loss_type == "score":
            score = - noise / sigma
            f_pred = self.network(x_noise, times_step.view(-1,))
            loss = torch.mean(sigma**2 * (f_pred - score)**2)
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

        return loss

    
    @torch.no_grad()
    def sample_train(self, n_samples: int, batch) -> torch.Tensor:
        self.eval()  # ensure dropout/batchnorm use eval mode

        images = batch["image"].to(next(self.parameters()).device)  # move to same device as model
        self.schedule.to(images.device)

        n = int(n_samples**0.5)
        if n * n != n_samples:
            raise ValueError("n_samples must be a perfect square for visualization.")

        if images.size(0) < n_samples:
            raise ValueError("Not enough images in batch to sample from.")

        # Take first n_samples
        x = images[:n_samples]

        times_step = self.schedule.sample_time(x.shape[0])

        scal = self._expand_like(self.mean_forward(times_step),x)
        sigma = self._expand_like(self.std_forward(times_step),x)

        noise = self.noise_fn(x).to(x.device)

        x_noise = scal * x + sigma * noise

        if self.loss_type == "data":
            rec = self.network(x_noise, times_step.view(-1,))
        elif self.loss_type == "noise":
            f_pred = self.network(x_noise, times_step.view(-1,))
            rec = (x_noise - sigma * f_pred)/scal

        elif self.loss_type == "score":
            f_pred = self.network(x_noise, times_step.view(-1,))
            rec = (x_noise + sigma**2  * f_pred)/scal

        # Concatenate [original, reconstruction] pairs
        out = torch.cat([x_noise, rec], dim=0)

        self.train()  # restore training mode afterwards
        return out
    

    @torch.no_grad()
    def predict_x0(self, x_t: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Converts the network output into an x_0 prediction.

        Assumptions:
        - loss_type == "data":  network predicts x_0.
        - loss_type == "noise": network predicts epsilon.
        - loss_type == "score": network predicts score.
        """
        device = x_t.device
        self.schedule.to(device)
        t = self._batch_time(t, x_t)

        pred = self.network(x_t, t.view(-1))

        alpha_bar_t = self._expand_like(self.schedule.alphas_cum[t], x_t)
        sqrt_alpha_bar_t = torch.sqrt(alpha_bar_t)
        sqrt_one_minus_alpha_bar_t = torch.sqrt(1.0 - alpha_bar_t)

        if self.loss_type == "data":
            x0_pred = pred

        elif self.loss_type == "noise":
            eps_pred = pred
            x0_pred = (x_t - sqrt_one_minus_alpha_bar_t * eps_pred) / sqrt_alpha_bar_t

        elif self.loss_type == "score":
            score_pred = pred
            x0_pred = (x_t + (1.0 - alpha_bar_t) * score_pred) / sqrt_alpha_bar_t

        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

        return x0_pred


    @torch.no_grad()
    def sampling_step(
        self,
        x_t: torch.Tensor,
        time_step: torch.Tensor,
        next_time_step: torch.Tensor,
    ) -> torch.Tensor:
        """
        One DDPM reverse step from time_step to next_time_step.
        """
        device = x_t.device
        batch_size = x_t.shape[0]

        t = self._batch_time(time_step, x_t)
        t_prev = self._batch_time(next_time_step,x_t)

        x0_pred = self.predict_x0(x_t, t)

        alpha_t = self._expand_like(self.schedule.alphas[t], x_t)
        alpha_bar_t = self._expand_like(self.schedule.alphas_cum[t], x_t)
        alpha_bar_prev = self._expand_like(self.schedule.alphas_cum[t_prev], x_t)

        beta_t = 1.0 - alpha_t

        denom = 1.0 - alpha_bar_t
        denom = torch.clamp(denom, min=1e-12)

        coef_x0 = torch.sqrt(alpha_bar_prev) * beta_t / denom
        coef_xt = torch.sqrt(alpha_t) * (1.0 - alpha_bar_prev) / denom

        mean = coef_x0 * x0_pred + coef_xt * x_t

        var = beta_t * (1.0 - alpha_bar_prev) / denom
        var = torch.clamp(var, min=0.0)

        noise = self.noise_fn(x_t).to(device)

        # If next_time_step is the first timestep, do not inject new noise.
        nonzero_mask = (t_prev > 0).float().view(batch_size, *([1] * (x_t.ndim - 1)))

        x_prev = mean + nonzero_mask * torch.sqrt(var) * noise
        return x_prev


    def redefine_schedule(self, inference_steps: int) -> torch.Tensor:
        """
        Builds a reverse inference schedule.

        Handles both cases:
        - self.schedule.timesteps is an integer / 0-d tensor, e.g. 1000
        - self.schedule.timesteps is already a tensor of timestep values
        """
        training_steps = self.schedule.timesteps

        if torch.is_tensor(training_steps):
            device = training_steps.device

            if training_steps.ndim == 0:
                num_train_steps = int(training_steps.item())
                training_schedule = torch.arange(
                    num_train_steps,
                    device=device,
                    dtype=torch.long,
                )
            else:
                training_schedule = training_steps.to(device=device, dtype=torch.long)

        else:
            num_train_steps = int(training_steps)
            device = next(self.parameters()).device
            training_schedule = torch.arange(
                num_train_steps,
                device=device,
                dtype=torch.long,
            )

        num_train_steps = training_schedule.numel()

        if inference_steps < 2:
            raise ValueError("inference_steps must be at least 2.")

        if inference_steps > num_train_steps:
            raise ValueError(
                f"inference_steps={inference_steps} exceeds training schedule length "
                f"{num_train_steps}."
            )

        indices = torch.linspace(
            0,
            num_train_steps - 1,
            inference_steps,
            dtype=torch.long,
            device=training_schedule.device,
        )

        inference_schedule = training_schedule[indices]
        inference_schedule = torch.flip(inference_schedule, dims=[0])

        return inference_schedule


    @torch.no_grad()
    def sampling_loop(
        self,
        x_T: torch.Tensor,
        inference_steps: int,
        return_traj: bool = False,
    ):
        device = x_T.device
        inference_schedule = self.redefine_schedule(inference_steps).to(device)

        x_t = x_T

        traj = [x_t.detach().clone()] if return_traj else None

        for i in range(len(inference_schedule) - 1):
            t = inference_schedule[i]
            t_prev = inference_schedule[i + 1]

            x_t = self.sampling_step(
                x_t=x_t,
                time_step=t,
                next_time_step=t_prev,
            )

            if return_traj:
                traj.append(x_t.detach().clone())

        if return_traj:
            return x_t, traj

        return x_t


    @torch.no_grad()
    def sample(
        self,
        n_samples: int,
        inference_steps: int,
        shape=(128, 128),
        device=None,
        return_traj: bool = False,
    ):
        was_training = self.training
        self.eval()

        try:
            if device is None:
                device = next(self.parameters()).device

            x_T = torch.randn(
                n_samples,
                self.latent_channels,
                *shape,
                device=device,
            )

            return self.sampling_loop(
                x_T=x_T,
                inference_steps=inference_steps,
                return_traj=return_traj,
            )

        finally:
            if was_training:
                self.train()