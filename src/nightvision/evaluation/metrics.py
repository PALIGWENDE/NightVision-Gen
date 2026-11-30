"""Métriques d'image avec référence (PSNR, SSIM), saturation et artefacts.

Toutes les entrées sont des tenseurs (3, H, W) ou (B, 3, H, W) dans [0, 1].
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F  # noqa: N812

from nightvision.utils.image import gaussian_blur, gaussian_kernel1d, luminance


def _batched(image: torch.Tensor) -> torch.Tensor:
    """Ajoute la dimension de lot si elle manque."""
    return image.unsqueeze(0) if image.ndim == 3 else image


def psnr(prediction: torch.Tensor, target: torch.Tensor, max_value: float = 1.0) -> float:
    """Peak Signal-to-Noise Ratio, en dB."""
    mse = F.mse_loss(prediction.float(), target.float()).item()
    if mse == 0:
        return math.inf
    return 10.0 * math.log10(max_value**2 / mse)


def ssim(prediction: torch.Tensor, target: torch.Tensor, sigma: float = 1.5) -> float:
    """SSIM de Wang et al. (2004), fenêtre gaussienne (11×11 pour sigma = 1,5), moyenné."""
    x, y = _batched(prediction).float(), _batched(target).float()
    c1, c2 = 0.01**2, 0.03**2
    window = _ssim_window(x.shape[1], sigma, x.device)

    def filt(img: torch.Tensor) -> torch.Tensor:
        return F.conv2d(img, window, groups=x.shape[1])

    mu_x, mu_y = filt(x), filt(y)
    var_x = filt(x * x) - mu_x**2
    var_y = filt(y * y) - mu_y**2
    cov = filt(x * y) - mu_x * mu_y
    numerator = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
    denominator = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    return (numerator / denominator).mean().item()


def _ssim_window(channels: int, sigma: float, device: torch.device) -> torch.Tensor:
    """Construit la fenêtre gaussienne 2D de SSIM."""
    kernel = gaussian_kernel1d(sigma, device)
    return (kernel[:, None] @ kernel[None, :]).expand(channels, 1, -1, -1).contiguous()


def clipped_fraction(image: torch.Tensor, low: float = 0.01, high: float = 0.99) -> float:
    """Saturation : proportion de pixels dont au moins un canal est écrêté."""
    x = _batched(image)
    clipped = ((x <= low) | (x >= high)).any(dim=1)
    return clipped.float().mean().item()


def high_frequency_energy(image: torch.Tensor, sigma: float = 1.0) -> float:
    """Indicateur d'artefacts : énergie moyenne de |Y - G_sigma * Y| sur la luminance.

    Si cette valeur est bien plus élevée que sur la référence, le bruit a été amplifié ou
    des textures ont été inventées.
    """
    gray = luminance(_batched(image).float())
    return (gray - gaussian_blur(gray, sigma)).abs().mean().item()
