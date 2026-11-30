"""Perte de conservation des contours (variante C)."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from nightvision.utils.image import from_model_range, luminance

_SOBEL_X = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])


def sobel_magnitude(image01: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Calcule la norme du gradient de Sobel de la luminance : (B, 3, H, W) → (B, 1, H, W)."""
    gray = luminance(image01)
    kx = _SOBEL_X.to(image01.device, image01.dtype).view(1, 1, 3, 3)
    ky = kx.transpose(-1, -2)
    padded = F.pad(gray, (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(padded, kx)
    gy = F.conv2d(padded, ky)
    return torch.sqrt(gx**2 + gy**2 + eps)


class EdgePreservationLoss(nn.Module):
    """Écart L1 entre les contours de x0 prédit et ceux de la référence.

    La perte vise à préserver les contours des objets utiles à la détection.
    """

    def forward(
        self,
        predicted: torch.Tensor,
        target: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Calcule la perte ; les entrées sont dans [-1, 1], ``weights`` a la forme (B,)."""
        diff = (
            sobel_magnitude(from_model_range(predicted)) - sobel_magnitude(from_model_range(target))
        ).abs()
        per_sample = diff.mean(dim=(1, 2, 3))
        if weights is None:
            return per_sample.mean()
        return (per_sample * weights).sum() / weights.sum().clamp(min=1e-8)
