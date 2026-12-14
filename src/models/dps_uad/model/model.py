
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict
import copy

from tqdm import tqdm

from torch.cuda.amp import autocast


class SDE(nn.Module):

    def __init__(self,
                network : nn.Module,
                schedule,
                model_config):
        super().__init__()

        self._init_config(model_config)
        self.network = network
        self.schedule = schedule


    def _init_config(self,model_config):
        
        self.epsilon = model_config.epsilon
        self.loss_type = model_config.loss_type
        self.weighting = model_config.weighting

    def predict_x0(self, x_t, t):
        """
        Deterministic estimate of x0 from the diffusion state x_t.
        Standard VP formula: x0 = (x_t + std_marginal(t) * score) / mean_factor(t)
        """
        mean_factor = self.mean_factor(t.view(-1, 1, 1, 1))
        std_marginal = self.std_marginal(t.view(-1, 1, 1, 1))
        if self.loss_type == "score":
            score = self.network(x_t, t)

        elif self.loss_type == "noise":
            noise_pred =  self.network(x_t, t)
            score = - noise_pred / std_marginal
        
        else:
            raise ValueError(f"loss type. : {self.loss_type} unknown.")
        
        return (x_t + std_marginal * score) / mean_factor

    def train_step(self, dict_ord):

        x = dict_ord["image"]
        
        # 1. Sample random time steps for each batch element
        time = self.epsilon + (1 - 2 * self.epsilon) * torch.rand((x.shape[0],), device=x.device)
        
        mean_f = self.schedule.mean_factor(time.view(-1,1,1,1))
        std_marginal = self.schedule.std_marginal(time.view(-1,1,1,1))
        
        noise = torch.randn_like(x)

        xt = mean_f * x + std_marginal* noise

        pred = self.network(xt,time)

        if self.loss_type == "score":
            score_gt = - noise / std_marginal

            if self.weighting:
                lambda_t = std_marginal ** 2  # weight prop to sigma(t)^2
            else:
                lambda_t = 1.
            loss = torch.mean(lambda_t * (pred - score_gt)**2)

        elif self.loss_type == "noise":
            self.weighting = 1.
            loss = torch.mean((pred - noise)**2)
        
        else:
            raise ValueError(f"loss type. : {self.loss_type} unknown.")
        

        if not torch.isfinite(loss):
            print(f"[LOSS] Non-finite loss encountered: {loss.item():.3e}")
            return torch.tensor(0.0, device=x.device)

        return loss
    
    def drift(self, x, t):
        """
        Probability-flow ODE drift:
            dx/dt = f(x,t) - 0.5 * g(t)^2 * s_theta(x,t)
        """
        std_marginal = self.std_marginal(t.view(-1, 1, 1, 1))
        if self.loss_type == "score":
            score = self.network(x, t)

        elif self.loss_type == "noise":
            noise_pred = self.network(x, t)
            score = - noise_pred / std_marginal
        
        else:
            raise ValueError(f"loss type. : {self.loss_type} unknown.")
        beta_t = self.schedule.beta_fn(
            t.view(
                -1,
            )
        ).view(-1, 1, 1, 1)

        return -0.5 * beta_t * (x + score)

    @torch.no_grad()
    def sample_train(self, n_samples: int, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Draws noisy samples and corresponding predictions for visualization.
        Returns:
            Concatenated tensor [x_t1, x_pred1, x_t2, x_pred2, ...]
        """
        images = batch["image"]
        n = int(n_samples**0.5)

        if n * n != n_samples:
            raise ValueError("n_samples must be a perfect square for visualization.")

        if images.size(0) < n_samples:
            raise ValueError("Not enough images in batch to sample from.")

        x = images[:n_samples]
        device = x.device

        time = self.epsilon + (1 - 2 * self.epsilon) * torch.rand((x.shape[0],), device=x.device)
        
        mean_f = self.schedule.mean_factor(time.view(-1,1,1,1))
        std_marginal = self.schedule.std_marginal(time.view(-1,1,1,1))
        
        noise = torch.randn_like(x)

        xt = mean_f * x + std_marginal* noise

        if self.loss_type == "score":
            score = self.network(xt,time)
            noise_pred = -score * std_marginal
        elif self.loss_type == "noise":
            noise_pred =   self.network(xt,time)
        
        else:
            raise ValueError(f"loss type. : {self.loss_type} unknown.")
        
        x_pred = (xt - std_marginal * noise_pred)/(mean_f + 1e-6)

        # Concatenate along batch dimension for visualization
        out = torch.cat([xt, x_pred], dim=0)
        return out


class SDE_edm(nn.Module):

    def __init__(self,
                network : nn.Module,
                schedule,
                model_config):
        super().__init__()

        self._init_config(model_config)
        self.network = network
        self.schedule = schedule


    def _init_config(self,model_config):
        pass

    def train_step(self, dict_ord):

        x = dict_ord["image"]

        sigma = self.schedule.sample_sigma(x).to(x.device)
        
        c_skip = self.schedule.c_skip(sigma)
        c_out = self.schedule.c_out(sigma)
        c_in = self.schedule.c_in(sigma)
        c_noise = self.schedule.c_noise(sigma)

        noise = torch.randn_like(x)

        x_noise = x + sigma * noise

        f_pred = self.network(c_in * x_noise,c_noise.view(-1,))

        f_target = (x - c_skip * x_noise) / c_out

        loss_weight = self.schedule.loss_weight(sigma)

        mse = (f_pred - f_target).pow(2).mean(dim=(1,2,3))

        loss = (loss_weight * mse).mean()
        if not torch.isfinite(loss):
            print(f"[LOSS] Non-finite loss encountered: {loss.item():.3e}")
            return torch.tensor(0.0, device=x.device)

        return loss
    
    @torch.no_grad()
    def drift(self, x, sigma):
        """
        EDM probability-flow ODE drift:
            dx/dsigma = -(d(x,sigma) - x) / sigma
        """

        # Get EDM coefficients
        c_skip = self.schedule.c_skip(sigma)
        c_out  = self.schedule.c_out(sigma)
        c_in   = self.schedule.c_in(sigma)
        c_noise = self.schedule.c_noise(sigma)

        # Predict residual f
        f_pred = self.network(c_in * x, c_noise.view(-1,))

        # EDM denoiser
        d_pred = c_skip * x + c_out * f_pred

        # Probability-flow ODE drift
        drift = (x - d_pred) / (sigma + 1e-6)

        return drift

    @torch.no_grad()
    def predict_x0(self, x_sigma, sigma):
        """
        EDM denoiser:
            x0_hat = c_skip * x_sigma + c_out * f(x_sigma)
        """
        c_skip = self.schedule.c_skip(sigma)
        c_out  = self.schedule.c_out(sigma)
        c_in   = self.schedule.c_in(sigma)
        c_noise = self.schedule.c_noise(sigma)

        f_pred = self.network(c_in * x_sigma, c_noise.view(-1,))
        x0_hat = c_skip * x_sigma + c_out * f_pred
        return x0_hat
    
    @torch.no_grad()
    def score(self, x0, sigma):
        """
        Score wrt x0 under EDM forward process:
            score(x0; t) = (predict_x_sigma(x0) - x0) / sigma^2
        """
        # Convert x0 to a noisy x_t that would produce x0 under EDM
        # Forward process:  x_t = x0 + sigma * noise
        # But for score, the conditional mean is:
        #     mean[x_t | x0] ≈ x0
        # So EDM uses the denoiser identity:

        # Re-encode x0 back to x_t mean:
        x_t_mean = x0  # since forward noise is zero-mean

        # Decode it:
        x0_hat = self.predict_x0(x_t_mean, sigma)

        score = (x0_hat - x0) / (sigma ** 2 + 1e-8)
        return score
    
    @torch.no_grad()
    def score_daps(self, x0, xt, sigma):
        """
        Score wrt x0 under EDM forward process:
            score(x0; t) = (predict_x_sigma(x0) - x0) / sigma^2
        """
        # Convert x0 to a noisy x_t that would produce x0 under EDM
        # Forward process:  x_t = x0 + sigma * noise
        # But for score, the conditional mean is:
        #     mean[x_t | x0] ≈ x0
        # So EDM uses the denoiser identity:

        # Re-encode x0 back to x_t mean:
        x_t_mean = x0  # since forward noise is zero-mean

        # Decode it:
        x0_hat = self.predict_x0(x_t_mean, sigma)

        score = (x0_hat - x0) / (sigma**2 + 1e-8)
        return score



    @torch.no_grad()
    def sample_train(self, n_samples: int, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Draws noisy samples x_sigma and model reconstructions d_pred (EDM).
        Returns:
            Concatenated tensor [x_sigma_1, d_pred_1, x_sigma_2, d_pred_2, ...]
        """

        images = batch["image"]
        n = int(n_samples ** 0.5)

        if n * n != n_samples:
            raise ValueError("n_samples must be a perfect square for visualization.")

        if images.size(0) < n_samples:
            raise ValueError("Not enough images in batch.")

        x = images[:n_samples]
        device = x.device

        # --- EDM noise scale sampling ------------------------------------------------
        sigma = self.schedule.sample_sigma(x).to(device)  # shape (N,1,1,1)

        c_skip = self.schedule.c_skip(sigma)
        c_out  = self.schedule.c_out(sigma)
        c_in   = self.schedule.c_in(sigma)
        c_noise = self.schedule.c_noise(sigma)

        # --- Generate noisy inputs ---------------------------------------------------
        noise = torch.randn_like(x)
        x_sigma = x + sigma * noise                # EDM forward process

        # --- Model prediction --------------------------------------------------------
        f_pred = self.network(c_in * x_sigma, c_noise.view(-1,))
        d_pred = c_skip * x_sigma + c_out * f_pred  # EDM reconstruction of x_0

        # --- Output for visualization ------------------------------------------------
        out = torch.cat([x_sigma, d_pred], dim=0)
        return out

    @torch.no_grad()
    def sample_ode(self, batch_size, H=128,W =128,sigma_min=0.002, sigma_max=80, steps=100):
        """
        Classical EDM probability-flow ODE sampler.
        Deterministic DDIM-like sampling.

        Returns:
            x0 : sampled images (N,C,H,W)
        """
        device = next(self.network.parameters()).device

        # Create noise schedule
        sigmas = []
        for t in torch.linspace(0, 1, steps, device=device):
            s = self.schedule.time_steps(t)
            sigmas.append(s)
        sigmas = torch.stack(sigmas).view(steps, 1, 1, 1, 1)  # [steps,1,1,1,1]

        # Initial sample x_T = sigma_max * N(0, I)
        x = sigmas[0] * torch.randn(batch_size, 1, H, W, device=device)

        # ODE solve: Euler integration
        for i in range(steps - 1):
            sigma_i = sigmas[i]
            sigma_next = sigmas[i + 1]
            d_sigma = sigma_next - sigma_i

            # EDM drift: dx/dsigma
            drift = self.drift(x, sigma_i)

            # Euler step
            x = x + drift * d_sigma

        return x
    
    @torch.no_grad()
    def sample_ode_from_xt(self, x_t, sigma, steps=4):
        """
        Deterministic EDM ODE sampler applied locally around (x_t, sigma).

        Inputs:
            x_t   : noisy input at noise level sigma (B,C,H,W)
            sigma : (B,1,1,1) noise level corresponding to t
            steps : number of small ODE refinement steps

        Output:
            x0 : deterministic reconstruction through local ODE integration
        """

        sigma_scalar = sigma.view(-1)[0].item()   # extract value
        sigma_min = self.schedule.sigma_min

        # For small steps, linearly interpolate σ
        sigma_steps = torch.linspace(
            sigma_scalar, sigma_min, steps, device=x_t.device
        )  # shape: (steps,)

        x = x_t.clone()

        for i in range(steps - 1):
            # shape (1,1,1,1), will broadcast over (B,C,H,W)
            sigma_i = sigma_steps[i].view(1, 1, 1, 1)
            sigma_next = sigma_steps[i + 1].view(1, 1, 1, 1)
            ds = sigma_next - sigma_i

            drift = self.drift(x, sigma_i)   # dx/dσ, sigma_i broadcasts
            x = x + drift * ds               # Euler step, ds broadcasts

        return x




    