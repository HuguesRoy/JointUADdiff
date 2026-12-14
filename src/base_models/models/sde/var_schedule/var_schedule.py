from __future__ import annotations
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Union

class EDMSchedule:
    """
    EDM / Karras schedule with the SAME time orientation as VPLinearSchedule.

    Physical time convention:
        t = 0 -> sigma_min   (clean)
        t = 1 -> sigma_max   (noisy)

    Therefore sigma(t) increases with t.

    Karras schedule:
        sigma(t) = [
            sigma_min^(1/rho)
            + t * (
                sigma_max^(1/rho)
                - sigma_min^(1/rho)
            )
        ]^rho

    Training:
        log(sigma) ~ N(P_mean, P_std^2)
    """

    def __init__(
        self,
        P_mean: float = -1.2,
        P_std: float = 1.2,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        rho: float = 7.0,
        sigma_data: float = 0.5,
    ):
        self.P_mean = float(P_mean)
        self.P_std = float(P_std)

        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)

        self.rho = float(rho)
        self.sigma_data = float(sigma_data)

        if self.sigma_min <= 0:
            raise ValueError("sigma_min must be > 0.")

        if self.sigma_max <= self.sigma_min:
            raise ValueError(
                "sigma_max must be > sigma_min."
            )

        if self.rho <= 0:
            raise ValueError("rho must be > 0.")

        if self.sigma_data <= 0:
            raise ValueError("sigma_data must be > 0.")

    # ============================================================
    # Utilities
    # ============================================================

    @staticmethod
    def _as_tensor(
        x: Union[torch.Tensor, float],
    ) -> torch.Tensor:

        if torch.is_tensor(x):
            return x

        return torch.as_tensor(
            x,
            dtype=torch.float32,
        )

    # ============================================================
    # Sampling time grid
    # ============================================================

    def time_steps(
        self,
        step: Union[torch.Tensor, float],
    ) -> torch.Tensor:
        """
        Same convention as VPLinearSchedule.

        step = 0 -> t = 1  -> sigma_max
        step = 1 -> t = 0  -> sigma_min

        Therefore a linearly increasing step variable produces
        decreasing physical diffusion time.
        """

        step = self._as_tensor(step)

        return 1.0 - step

    # ============================================================
    # Noise schedule
    # ============================================================

    def sigma(
        self,
        t: Union[torch.Tensor, float],
    ) -> torch.Tensor:
        """
        EDM/Karras sigma schedule with VP orientation.

        t = 0 -> sigma_min
        t = 1 -> sigma_max
        """

        t = self._as_tensor(t)

        sigma_min_rho = (
            self.sigma_min ** (1.0 / self.rho)
        )

        sigma_max_rho = (
            self.sigma_max ** (1.0 / self.rho)
        )

        base = (
            sigma_min_rho
            + t * (
                sigma_max_rho
                - sigma_min_rho
            )
        )

        return base.pow(self.rho)

    def sigma_derivative(
        self,
        t: Union[torch.Tensor, float],
    ) -> torch.Tensor:
        """
        d sigma(t) / dt.

        Positive because sigma increases from sigma_min
        to sigma_max as t goes from 0 to 1.
        """

        t = self._as_tensor(t)

        sigma_min_rho = (
            self.sigma_min ** (1.0 / self.rho)
        )

        sigma_max_rho = (
            self.sigma_max ** (1.0 / self.rho)
        )

        delta = (
            sigma_max_rho
            - sigma_min_rho
        )

        base = (
            sigma_min_rho
            + t * delta
        )

        return (
            self.rho
            * delta
            * base.pow(self.rho - 1.0)
        )

    def sigma_inv(
        self,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """
        Inverse map sigma -> t.

        sigma^(1/rho)
            = sigma_min^(1/rho)
            + t * (
                sigma_max^(1/rho)
                - sigma_min^(1/rho)
            )
        """

        sigma = self._as_tensor(sigma)

        sigma = torch.clamp(
            sigma,
            min=self.sigma_min,
            max=self.sigma_max,
        )

        sigma_min_rho = (
            self.sigma_min ** (1.0 / self.rho)
        )

        sigma_max_rho = (
            self.sigma_max ** (1.0 / self.rho)
        )

        sigma_rho = sigma.pow(
            1.0 / self.rho
        )

        t = (
            sigma_rho
            - sigma_min_rho
        ) / (
            sigma_max_rho
            - sigma_min_rho
        )

        return t.clamp(0.0, 1.0)

    # ============================================================
    # EDM scaling
    # ============================================================

    def scaling(
        self,
        t: Union[torch.Tensor, float],
    ) -> torch.Tensor:
        """
        EDM perturbation:

            x_t = x_0 + sigma(t) epsilon

        Therefore s(t) = 1.
        """

        t = self._as_tensor(t)

        return torch.ones_like(t)

    def scaling_derivative(
        self,
        t: Union[torch.Tensor, float],
    ) -> torch.Tensor:

        t = self._as_tensor(t)

        return torch.zeros_like(t)

    # ============================================================
    # Training sigma sampling
    # ============================================================

    def sample_sigma(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        EDM training distribution:

            log sigma ~ N(P_mean, P_std^2)

        Shape:
            (B, 1, ..., 1)
        """

        shape = (
            x.shape[0],
        ) + (1,) * (x.ndim - 1)

        log_sigma = (
            self.P_mean
            + self.P_std
            * torch.randn(
                shape,
                device=x.device,
                dtype=x.dtype,
            )
        )

        sigma = torch.exp(log_sigma)

        return sigma

    # ============================================================
    # EDM preconditioning
    # ============================================================

    def c_skip(
        self,
        sigma: torch.Tensor,
    ) -> torch.Tensor:

        sigma_data_sq = self.sigma_data ** 2

        return (
            sigma_data_sq
            / (
                sigma.pow(2)
                + sigma_data_sq
            )
        )

    def c_out(
        self,
        sigma: torch.Tensor,
    ) -> torch.Tensor:

        sigma_data_sq = self.sigma_data ** 2

        return (
            sigma
            * self.sigma_data
            / torch.sqrt(
                sigma.pow(2)
                + sigma_data_sq
            )
        )

    def c_in(
        self,
        sigma: torch.Tensor,
    ) -> torch.Tensor:

        sigma_data_sq = self.sigma_data ** 2

        return 1.0 / torch.sqrt(
            sigma.pow(2)
            + sigma_data_sq
        )

    def c_noise(
        self,
        sigma: torch.Tensor,
    ) -> torch.Tensor:

        sigma = torch.clamp(
            sigma,
            min=torch.finfo(sigma.dtype).tiny,
        )

        return 0.25 * torch.log(sigma)

    # ============================================================
    # Loss weighting
    # ============================================================

    def loss_weight(
        self,
        sigma: torch.Tensor,
    ) -> torch.Tensor:

        sigma_sq = sigma.pow(2)
        sigma_data_sq = self.sigma_data ** 2

        return (
            sigma_sq
            + sigma_data_sq
        ) / (
            sigma
            * self.sigma_data
        ).pow(2)

class VPLinearSchedule:
    """
    EDM VP schedule.

    sigma(t) = sqrt(exp(0.5 * beta_d * t^2 + beta_min * t) - 1)
    s(t)     = 1 / sqrt(1 + sigma(t)^2)
    """

    def __init__(
        self,
        beta_min: float,
        beta_max: float,
        epsilon: float = 1e-3,
        M: int = 1000,
    ):
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.epsilon_s = float(epsilon)
        self.M = int(M)

        self.beta_d = self.beta_max - self.beta_min

    def _as_tensor_like(self, x, ref: torch.Tensor | None = None) -> torch.Tensor:
        if torch.is_tensor(x):
            return x

        if ref is None:
            return torch.as_tensor(x)

        return torch.as_tensor(x, device=ref.device, dtype=ref.dtype)

    def time_steps(self, t: Union[torch.Tensor, float]) -> torch.Tensor:
        t = torch.as_tensor(t)
        return 1.0 + t * (self.epsilon_s - 1.0)

    def beta_t(self, t: Union[torch.Tensor, float]) -> torch.Tensor:
        t = torch.as_tensor(t)
        return self.beta_min + self.beta_d * t

    def sigma(self, t: torch.Tensor | float) -> torch.Tensor:
        t = torch.as_tensor(t)
        exponent = (
            0.5 * self.beta_d * t.square()
            + self.beta_min * t
        )
        return torch.sqrt(torch.expm1(exponent))

    def sigma_derivative(self, t: Union[torch.Tensor, float]) -> torch.Tensor:
        t = torch.as_tensor(t)
        sigma = self.sigma(t)
        beta = self.beta_t(t)
        return 0.5 * beta * (sigma + 1.0 / sigma)

    def sigma_inv(self, sigma: torch.Tensor) -> torch.Tensor:
        sigma = torch.as_tensor(sigma)
        log_var = torch.log1p(sigma.square())

        root = torch.sqrt(
            self.beta_min**2 + 2.0 * self.beta_d * log_var
        )
        t = 2.0 * log_var / (root + self.beta_min)
        return t.clamp(0.0, 1.0)

    def scaling(self, t: Union[torch.Tensor, float]) -> torch.Tensor:
        t = torch.as_tensor(t)
        sigma = self.sigma(t)
        return 1.0 / torch.sqrt(1.0 + sigma.pow(2))

    def scaling_derivative(
        self, t: torch.Tensor | float
    ) -> torch.Tensor:
        t = torch.as_tensor(t)
        return -0.5 * self.beta_t(t) * self.scaling(t)

    def sample_sigma(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        shape = (batch,) + (1,) * (x.ndim - 1)

        t = self.epsilon_s + (1.0 - self.epsilon_s) * torch.rand(
            shape,
            device=x.device,
            dtype=x.dtype,
        )

        return self.sigma(t)

    def c_skip(self, sigma: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(sigma)

    def c_out(self, sigma: torch.Tensor) -> torch.Tensor:
        return -sigma

    def c_in(self, sigma: torch.Tensor) -> torch.Tensor:
        return 1.0 / torch.sqrt(1.0 + sigma.pow(2))

    def c_noise(self, sigma: torch.Tensor) -> torch.Tensor:
        return (self.M - 1) * self.sigma_inv(sigma)

    def loss_weight(self, sigma: torch.Tensor) -> torch.Tensor:
        return 1.0 / torch.clamp(sigma.pow(2), min=1e-20)