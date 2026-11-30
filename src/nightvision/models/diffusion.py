"""Processus de diffusion gaussien (DDPM) et échantillonneur DDIM."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


def linear_beta_schedule(timesteps: int) -> torch.Tensor:
    """Planning linéaire de Ho et al. (2020)."""
    scale = 1000.0 / timesteps
    return torch.linspace(scale * 1e-4, scale * 0.02, timesteps, dtype=torch.float64)


def cosine_beta_schedule(timesteps: int, offset: float = 0.008) -> torch.Tensor:
    """Planning cosinus de Nichol et Dhariwal (2021)."""
    steps = torch.arange(timesteps + 1, dtype=torch.float64) / timesteps
    alphas_cumprod = torch.cos((steps + offset) / (1 + offset) * math.pi / 2) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
    return betas.clamp(0, 0.999)


SCHEDULES = {"linear": linear_beta_schedule, "cosine": cosine_beta_schedule}


@dataclass
class DiffusionOutput:
    """Sorties d'un pas d'entraînement, utilisées par les fonctions de perte."""

    noise: torch.Tensor
    predicted_noise: torch.Tensor
    predicted_x0: torch.Tensor
    timesteps: torch.Tensor
    signal_weight: torch.Tensor


def _gather(values: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Extrait values[t] et le met en forme (B, 1, 1, 1)."""
    return values.gather(0, t).view(-1, 1, 1, 1)


class GaussianDiffusion(nn.Module):
    """DDPM conditionnel : q(x_t | x_0) pour l'entraînement, DDIM pour l'inférence."""

    def __init__(self, denoiser: nn.Module, timesteps: int = 1000, schedule: str = "cosine"):
        """Initialise le processus autour d'un débruiteur epsilon(x_t, t, cond)."""
        super().__init__()
        if schedule not in SCHEDULES:
            raise ValueError(f"planning inconnu : {schedule}")
        self.denoiser = denoiser
        self.timesteps = timesteps
        betas = SCHEDULES[schedule](timesteps)
        alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
        self.register_buffer("alphas_cumprod", alphas_cumprod.float())
        self.register_buffer("sqrt_alphas_cumprod", alphas_cumprod.sqrt().float())
        self.register_buffer("sqrt_one_minus", (1.0 - alphas_cumprod).sqrt().float())

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Bruite x0 au pas t : x_t = sqrt(a_t) x0 + sqrt(1 - a_t) eps."""
        return _gather(self.sqrt_alphas_cumprod, t) * x0 + _gather(self.sqrt_one_minus, t) * noise

    def predict_x0(self, x_t: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Reconstruit x0 à partir de x_t et du bruit prédit."""
        return (x_t - _gather(self.sqrt_one_minus, t) * noise) / _gather(
            self.sqrt_alphas_cumprod, t
        )

    def training_outputs(self, x0: torch.Tensor, cond: torch.Tensor) -> DiffusionOutput:
        """Tire t et le bruit, puis prédit epsilon (x0 et cond sont dans [-1, 1])."""
        t = torch.randint(0, self.timesteps, (x0.shape[0],), device=x0.device)
        noise = torch.randn_like(x0)
        x_t = self.q_sample(x0, t, noise)
        predicted = self.denoiser(x_t, t, cond)
        return DiffusionOutput(
            noise=noise,
            predicted_noise=predicted,
            predicted_x0=self.predict_x0(x_t, t, predicted).clamp(-1, 1),
            timesteps=t,
            signal_weight=self.alphas_cumprod.gather(0, t),
        )

    @torch.no_grad()
    def ddim_sample(
        self,
        cond: torch.Tensor,
        steps: int = 50,
        eta: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Génère x0 dans [-1, 1] par DDIM (Song et al., 2021) en ``steps`` pas."""
        if not 1 <= steps <= self.timesteps:
            raise ValueError(f"steps doit être dans [1, {self.timesteps}]")
        batch, _, height, width = cond.shape
        shape = (batch, 3, height, width)
        x = torch.randn(shape, generator=generator, device=cond.device)
        times = torch.linspace(self.timesteps - 1, 0, steps, device=cond.device).round().long()
        for index, t in enumerate(times):
            t_batch = t.expand(batch)
            eps = self.denoiser(x, t_batch, cond)
            a_t = self.alphas_cumprod[t]
            a_prev = (
                self.alphas_cumprod[times[index + 1]] if index + 1 < steps else a_t.new_tensor(1.0)
            )
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-1, 1)
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()
            sigma = eta * ((1 - a_prev) / (1 - a_t) * (1 - a_t / a_prev)).clamp(min=0).sqrt()
            direction = (1 - a_prev - sigma**2).clamp(min=0).sqrt() * eps
            x = a_prev.sqrt() * x0 + direction
            if eta > 0 and index + 1 < steps:
                x = x + sigma * torch.randn(shape, generator=generator, device=cond.device)
        return x.clamp(-1, 1)
