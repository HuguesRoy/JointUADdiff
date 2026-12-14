import torch
from typing import Union

class VPLinearSchedule:
    """
    Variance-preserving linear beta schedule.
    """

    def __init__(
        self,
        beta_min: float,
        beta_max: float,
        timesteps: int = 1000,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ):
        if timesteps <= 0:
            raise ValueError("timesteps must be positive.")

        if beta_min < 0 or beta_max < 0:
            raise ValueError("beta_min and beta_max must be nonnegative.")

        if beta_max < beta_min:
            raise ValueError("beta_max must be greater than or equal to beta_min.")

        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.timesteps = int(timesteps)
        self.beta_d = self.beta_max - self.beta_min

        self.device = device
        self.dtype = dtype

        self._betas = self._make_betas()
        self._alphas = 1 - self._betas
        self._alphas_cum = torch.cumprod(self._alphas, axis = 0)

    def _make_betas(self) -> torch.Tensor:
        return torch.linspace(
            self.beta_min,
            self.beta_max,
            self.timesteps,
            device=self.device,
            dtype=self.dtype,
        )

    @property
    def betas(self) -> torch.Tensor:
        return self._betas
    
    @property
    def alphas(self) -> torch.Tensor:
        return self._alphas
    
    @property
    def alphas_cum(self) -> torch.Tensor:
        return self._alphas_cum

    def to(self, device: torch.device | str):
        """Move cached diffusion coefficients to ``device`` for indexing."""
        self.device = torch.device(device)
        self._betas = self._betas.to(self.device)
        self._alphas = self._alphas.to(self.device)
        self._alphas_cum = self._alphas_cum.to(self.device)
        return self
    
    def sample_time(self, batch_size : int) -> torch.Tensor:
        return torch.randint(0,self.timesteps, (batch_size,), device = self.device, dtype = torch.long)
    

    
