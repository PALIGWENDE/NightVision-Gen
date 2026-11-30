"""Perte d'exposition : luminosité et couleur moyennes, comparées à basse résolution.

Le diagnostic sur la validation a montré que les sorties du DDPM sont environ 20 % trop claires
alors que les détails sont bons. Cette perte compare des versions très floues (moyennes par blocs)
du x0 prédit et de la référence : elle ne contraint que l'exposition et la teinte locales, pas les
détails, qui restent l'affaire de la diffusion.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from nightvision.utils.image import from_model_range


def block_means(image01: torch.Tensor, block: int) -> torch.Tensor:
    """Moyenne par blocs de ``block`` × ``block`` pixels : (B, 3, H, W) → (B, 3, H/b, W/b)."""
    size = min(block, image01.shape[-2], image01.shape[-1])
    return F.avg_pool2d(image01, kernel_size=size, stride=size, ceil_mode=True)


class ExposureLoss(nn.Module):
    """Écart L1 entre les moyennes par blocs du x0 prédit et de la référence.

    Args:
        block: Taille des blocs en pixels (16 : un patch de 128 px donne une grille 8 × 8).
    """

    def __init__(self, block: int = 16) -> None:
        """Initialise la perte avec une taille de bloc strictement positive."""
        super().__init__()
        if block <= 0:
            raise ValueError("block doit être strictement positif")
        self.block = block

    def forward(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Calcule la perte ; les entrées sont dans [-1, 1], ``weights`` a la forme (B,)."""
        diff = (
            block_means(from_model_range(predicted), self.block)
            - block_means(from_model_range(target), self.block)
        ).abs()
        per_sample = diff.mean(dim=(1, 2, 3))
        if weights is None:
            return per_sample.mean()
        return (per_sample * weights).sum() / weights.sum().clamp(min=1e-8)
