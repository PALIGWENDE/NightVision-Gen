"""Construction du tenseur de condition du DDPM selon la variante (A, B ou C).

Retinex sert uniquement de guide (règle F2) : la carte d'illumination est une entrée
du débruiteur, et c'est la diffusion qui génère l'image.
"""

from __future__ import annotations

import torch

from nightvision.illumination import IlluminationEstimator
from nightvision.utils.image import to_model_range


class Conditioner:
    """Construit la condition : [image sombre] ou [image sombre, illumination]."""

    def __init__(self, illumination: IlluminationEstimator | None = None) -> None:
        """Initialise le conditionneur ; ``illumination=None`` correspond à la variante A."""
        self.illumination = illumination

    @property
    def channels(self) -> int:
        """Nombre de canaux de la condition."""
        return 3 if self.illumination is None else 4

    def __call__(self, dark01: torch.Tensor) -> torch.Tensor:
        """Transforme une image sombre (B, 3, H, W) dans [0, 1] en condition dans [-1, 1]."""
        parts = [to_model_range(dark01)]
        if self.illumination is not None:
            parts.append(to_model_range(self.illumination(dark01)))
        return torch.cat(parts, dim=1)
