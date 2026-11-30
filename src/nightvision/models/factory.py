"""Assemblage des composants à partir de la configuration, et gestion des checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from nightvision.config import ExperimentConfig, ModelConfig
from nightvision.illumination import MaxRGBIlluminationEstimator
from nightvision.models.conditioning import Conditioner
from nightvision.models.diffusion import GaussianDiffusion
from nightvision.models.unet import ConditionalUNet


@dataclass
class DiffusionSystem:
    """Regroupe le processus de diffusion et son conditionneur."""

    diffusion: GaussianDiffusion
    conditioner: Conditioner


def build_conditioner(cfg: ModelConfig) -> Conditioner:
    """Crée le conditionneur de la variante demandée."""
    if cfg.uses_illumination:
        return Conditioner(MaxRGBIlluminationEstimator(sigma=cfg.illumination_sigma))
    return Conditioner(None)


def build_system(cfg: ModelConfig) -> DiffusionSystem:
    """Crée un DDPM initialisé aléatoirement (entraînement depuis zéro, règle F1)."""
    conditioner = build_conditioner(cfg)
    unet = ConditionalUNet(
        image_channels=3,
        cond_channels=conditioner.channels,
        base_channels=cfg.base_channels,
        channel_mults=cfg.channel_mults,
        attention_levels=cfg.attention_levels,
        dropout=cfg.dropout,
    )
    diffusion = GaussianDiffusion(unet, timesteps=cfg.timesteps, schedule=cfg.schedule)
    return DiffusionSystem(diffusion=diffusion, conditioner=conditioner)


def load_checkpoint(
    path: str | Path, device: torch.device, use_ema: bool = True
) -> tuple[DiffusionSystem, ExperimentConfig]:
    """Recharge un checkpoint produit par le Trainer de ce projet (poids EMA par défaut)."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    cfg = ExperimentConfig.from_dict(payload["config"])
    system = build_system(cfg.model)
    key = "ema" if use_ema or "model" not in payload else "model"
    system.diffusion.load_state_dict(payload[key])
    system.diffusion.to(device).eval()
    return system, cfg
