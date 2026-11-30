"""Validation pendant l'entraînement, sur des scènes du train mises de côté (jamais le test)."""

from __future__ import annotations

from dataclasses import replace
from statistics import mean

import torch

from nightvision.config import SamplingConfig
from nightvision.data.lol import ImagePair
from nightvision.enhancers.diffusion_enhancer import DiffusionEnhancer
from nightvision.evaluation.metrics import psnr, ssim
from nightvision.models.factory import DiffusionSystem
from nightvision.utils.image import load_image


class Validator:
    """Mesure PSNR et SSIM moyens d'un système, avec un DDIM court pour limiter le coût."""

    def __init__(
        self,
        pairs: list[ImagePair],
        sampling: SamplingConfig,
        device: torch.device,
        ddim_steps: int = 10,
        max_images: int | None = None,
    ) -> None:
        """Charge une fois pour toutes les images de validation en mémoire."""
        selected = pairs[:max_images] if max_images else pairs
        self.images = [(load_image(p.low), load_image(p.high)) for p in selected]
        self.sampling = replace(sampling, ddim_steps=ddim_steps)
        self.device = device

    def __call__(self, system: DiffusionSystem) -> dict[str, float]:
        """Renvoie ``{'psnr': ..., 'ssim': ...}`` sur la validation."""
        if not self.images:
            raise ValueError("aucune image de validation")
        was_training = system.diffusion.training
        system.diffusion.eval()
        enhancer = DiffusionEnhancer(system, self.sampling, self.device, "validation")
        scores_psnr, scores_ssim = [], []
        for low, high in self.images:
            restored = enhancer.enhance(low).cpu()
            scores_psnr.append(psnr(restored, high))
            scores_ssim.append(ssim(restored, high))
        system.diffusion.train(was_training)
        return {"psnr": mean(scores_psnr), "ssim": mean(scores_ssim)}
