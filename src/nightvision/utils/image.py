"""Entrées/sorties d'images et opérations élémentaires sur tenseurs."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812


def load_image(path: str | Path) -> torch.Tensor:
    """Charge une image RGB en tenseur (3, H, W) dans [0, 1]."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"image illisible : {path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0)


def save_image(image: torch.Tensor, path: str | Path) -> None:
    """Enregistre un tenseur (3, H, W) dans [0, 1] au format PNG/JPEG."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    array = to_uint8(image)
    cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR))


def to_uint8(image: torch.Tensor) -> np.ndarray:
    """Convertit un tenseur (3, H, W) dans [0, 1] en tableau HWC uint8."""
    array = image.detach().clamp(0, 1).mul(255).round().byte().cpu()
    return array.permute(1, 2, 0).numpy()


def from_uint8(array: np.ndarray) -> torch.Tensor:
    """Convertit un tableau HWC uint8 RGB en tenseur (3, H, W) dans [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(array)).permute(2, 0, 1).float().div(255.0)


def to_model_range(image01: torch.Tensor) -> torch.Tensor:
    """Passe de [0, 1] à [-1, 1], l'espace de travail du DDPM."""
    return image01 * 2.0 - 1.0


def from_model_range(image: torch.Tensor) -> torch.Tensor:
    """Passe de [-1, 1] à [0, 1]."""
    return ((image + 1.0) / 2.0).clamp(0.0, 1.0)


def gaussian_kernel1d(sigma: float, device: torch.device | None = None) -> torch.Tensor:
    """Noyau gaussien 1D normalisé de rayon ceil(3·sigma)."""
    if sigma <= 0:
        raise ValueError("sigma doit être strictement positif")
    radius = max(1, math.ceil(3 * sigma))
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=device)
    kernel = torch.exp(-(coords**2) / (2 * sigma**2))
    return kernel / kernel.sum()


def gaussian_blur(image: torch.Tensor, sigma: float) -> torch.Tensor:
    """Flou gaussien séparable d'un tenseur (B, C, H, W) avec bords réfléchis."""
    kernel = gaussian_kernel1d(sigma, image.device).to(image.dtype)
    channels = image.shape[1]
    radius = kernel.numel() // 2
    pad_mode = "reflect" if min(image.shape[-2:]) > radius else "replicate"
    horizontal = kernel.view(1, 1, 1, -1).repeat(channels, 1, 1, 1)
    vertical = kernel.view(1, 1, -1, 1).repeat(channels, 1, 1, 1)
    out = F.pad(image, (radius, radius, 0, 0), mode=pad_mode)
    out = F.conv2d(out, horizontal, groups=channels)
    out = F.pad(out, (0, 0, radius, radius), mode=pad_mode)
    return F.conv2d(out, vertical, groups=channels)


def luminance(image: torch.Tensor) -> torch.Tensor:
    """Luminance Rec. 709 d'un tenseur (B, 3, H, W) → (B, 1, H, W)."""
    weights = image.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
    return (image * weights).sum(dim=1, keepdim=True)


def pad_to_multiple(image: torch.Tensor, multiple: int) -> tuple[torch.Tensor, tuple[int, int]]:
    """Complète (B, C, H, W) par réflexion jusqu'à un multiple ; renvoie aussi (H, W) d'origine."""
    height, width = image.shape[-2:]
    pad_h = (-height) % multiple
    pad_w = (-width) % multiple
    if pad_h == 0 and pad_w == 0:
        return image, (height, width)
    mode = "reflect" if min(height, width) > max(pad_h, pad_w) else "replicate"
    return F.pad(image, (0, pad_w, 0, pad_h), mode=mode), (height, width)
