import math
import torch
import torch.nn.functional as F
from torch import Tensor, nn
from models.base import UADFrozenBaseModel
from collections.abc import Mapping
from typing import Dict

class SpatialVarianceModel(UADFrozenBaseModel):
    def __init__(
        self,
        frozen_model: nn.Module,
        network: nn.Module,
        model_config=None, ):

        super().__init__(frozen_model=frozen_model)

        self.network = network
        self._init_config(model_config)

    def _init_config(self, model_config):
        if isinstance(model_config, Mapping):
            variance_floor = model_config.get("variance_floor", 1e-8)
        else:
            variance_floor = getattr(
                model_config, "variance_floor", 1e-8
            )

        self.variance_floor = float(variance_floor)

        if self.variance_floor <= 0:
            raise ValueError("variance_floor must be positive.")

    def forward(
        self,
        x_noise: Tensor,
        c_noise: Tensor,
        reconstruction: Tensor,
    ) -> Tensor:
        if reconstruction.shape != x_noise.shape:
            raise ValueError(
                "Reconstruction and noisy image must have the same shape."
            )

        # Le U-Net concatène lui-même reconstruction et x_noise.
        raw_variance = self.network(
            x_noise,
            c_noise.reshape(-1),
            x_self_cond=reconstruction.detach(),
        )

        return (
            F.softplus(raw_variance.float())
            + self.variance_floor
        )

    def train_step(self, dict_ord: Dict) -> Tensor:
        x = dict_ord["image"]
        batch_size = x.shape[0]

        with torch.no_grad():
            sigma = self.frozen_model.schedule.sample_sigma(x).to(
                device=x.device,
                dtype=x.dtype,
            ).reshape(-1)

            if sigma.numel() == 1:
                sigma = sigma.expand(batch_size)

            if sigma.numel() != batch_size:
                raise ValueError("Expected one sigma per image.")

            # Broadcast over channels and spatial dimensions.
            sigma_image = sigma.reshape(
                batch_size, *([1] * (x.ndim - 1))
            )

            x_noise = x + sigma_image * torch.randn_like(x)

            schedule = self.frozen_model.schedule

            c_skip = schedule.c_skip(sigma_image)
            c_out = schedule.c_out(sigma_image)
            c_in = schedule.c_in(sigma_image)
            c_noise = schedule.c_noise(sigma_image)

            f_pred = self.frozen_model.network(
                c_in * x_noise,
                c_noise.reshape(-1),
            )

            x_0_pred = c_skip * x_noise + c_out * f_pred

            target_variance = (
                x.float() - x_0_pred.float()
            ).square()

        predicted_variance = self(x_noise, c_noise, reconstruction=x_0_pred)

        if predicted_variance.shape != target_variance.shape:
            raise ValueError(
                "Predicted variance and squared error must have "
                "the same shape."
            )
        
        loss = 0.5 * (
            predicted_variance.log()
            + target_variance / predicted_variance
        )

        return loss.mean()
    
    @torch.no_grad()
    def sample_train(self, n_samples: int, batch: Dict) -> Tensor:
        was_training = self.training
        self.eval()

        try:
            if n_samples <= 0:
                raise ValueError("n_samples must be positive.")

            n = math.isqrt(n_samples)
            if n * n != n_samples:
                raise ValueError(
                    "n_samples must be a perfect square for visualization."
                )

            images = batch["image"]

            if images.size(0) < n_samples:
                raise ValueError(
                    f"Not enough images in batch: "
                    f"got {images.size(0)}, need {n_samples}."
                )

            x = images[:n_samples]
            schedule = self.frozen_model.schedule

            sigma = schedule.sample_sigma(x).to(
                device=x.device,
                dtype=x.dtype,
            ).reshape(-1)

            if sigma.numel() == 1:
                sigma = sigma.expand(n_samples)

            if sigma.numel() != n_samples:
                raise ValueError("Expected one sigma per image.")

            sigma_image = sigma.reshape(
                n_samples, *([1] * (x.ndim - 1))
            )

            x_noise = x + sigma_image * torch.randn_like(x)

            c_skip = schedule.c_skip(sigma_image)
            c_out = schedule.c_out(sigma_image)
            c_in = schedule.c_in(sigma_image)
            c_noise = schedule.c_noise(sigma_image)

            f_pred = self.frozen_model.network(
                c_in * x_noise,
                c_noise.reshape(-1),
            )
            rec = c_skip * x_noise + c_out * f_pred

            target_variance = (x.float() - rec.float()).square()
            predicted_variance = self(
                x_noise,
                c_noise,
                reconstruction=rec,
            )

            if predicted_variance.shape != target_variance.shape:
                raise ValueError(
                    "Predicted variance and squared error must have "
                    "the same shape."
                )

            return torch.cat(
                [
                    x_noise.float(),
                    rec.float(),
                    target_variance,
                    predicted_variance,
                ],
                dim=0,
            )

        finally:
            self.train(was_training)