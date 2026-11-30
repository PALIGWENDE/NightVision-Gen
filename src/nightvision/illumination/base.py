"""Interface d'un estimateur d'illumination (principe d'inversion des dépendances)."""

from __future__ import annotations

from typing import Protocol

import torch


class IlluminationEstimator(Protocol):
    """Estime L telle que I ≈ R · L, utilisée comme guide du DDPM (règle F2)."""

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Transforme une image (B, 3, H, W) dans [0, 1] en carte (B, 1, H, W) dans [0, 1]."""
        ...
