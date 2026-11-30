"""Moyenne mobile exponentielle des poids, utilisée pour l'échantillonnage."""

from __future__ import annotations

import copy

import torch
from torch import nn


class ExponentialMovingAverage:
    """Garde une copie lissée des poids : theta_ema ← d·theta_ema + (1 − d)·theta."""

    def __init__(self, model: nn.Module, decay: float = 0.999) -> None:
        """Copie le modèle de départ."""
        if not 0.0 < decay < 1.0:
            raise ValueError("decay doit être dans ]0, 1[")
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Met à jour les poids lissés et recopie les buffers."""
        for ema_param, param in zip(self.shadow.parameters(), model.parameters(), strict=True):
            ema_param.lerp_(param.detach(), 1.0 - self.decay)
        for ema_buffer, buffer in zip(self.shadow.buffers(), model.buffers(), strict=True):
            ema_buffer.copy_(buffer)

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Renvoie les poids lissés."""
        return self.shadow.state_dict()
