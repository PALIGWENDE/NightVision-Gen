"""Références classiques imposées : correction gamma et CLAHE (règle F10)."""

from __future__ import annotations

import cv2
import torch

from nightvision.utils.image import from_uint8, to_uint8


class GammaEnhancer:
    """Correction gamma : I' = I^gamma, avec gamma < 1 pour éclaircir."""

    def __init__(self, gamma: float = 0.4) -> None:
        """Initialise la correction avec un gamma strictement positif."""
        if gamma <= 0:
            raise ValueError("gamma doit être strictement positif")
        self.gamma = gamma
        self.name = f"gamma_{gamma:g}"

    def enhance(self, image: torch.Tensor) -> torch.Tensor:
        """Applique la correction gamma."""
        return image.clamp(0, 1).pow(self.gamma)


class ClaheEnhancer:
    """CLAHE appliqué au canal L de l'espace Lab (les couleurs ne sont pas modifiées)."""

    def __init__(self, clip_limit: float = 2.0, tile_grid: int = 8) -> None:
        """Initialise CLAHE avec sa limite de contraste et la taille de sa grille."""
        self.clip_limit = clip_limit
        self.tile_grid = tile_grid
        self.name = "clahe"

    def enhance(self, image: torch.Tensor) -> torch.Tensor:
        """Égalise localement l'histogramme de la luminance."""
        rgb = to_uint8(image)
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(
            clipLimit=self.clip_limit, tileGridSize=(self.tile_grid, self.tile_grid)
        )
        lab[..., 0] = clahe.apply(lab[..., 0])
        return from_uint8(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)).to(image.device)
