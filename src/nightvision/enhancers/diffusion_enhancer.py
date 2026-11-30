"""Inférence DDIM du DDPM entraîné, exposée derrière l'interface ``Enhancer``."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812

from nightvision.config import SamplingConfig
from nightvision.models.factory import DiffusionSystem
from nightvision.utils.image import from_model_range, pad_to_multiple


class DiffusionEnhancer:
    """Applique le DDPM sur l'image entière (le réseau est entièrement convolutif).

    Les grandes images (ExDark) sont réduites à ``max_side`` pixels, traitées, puis remises
    à leur taille d'origine. Cette limite est à discuter dans le rapport.

    Avec ``samples > 1``, plusieurs tirages (bruits de départ différents) sont générés en un
    seul lot puis moyennés : la variance de l'échantillonneur baisse, au prix d'un temps de
    calcul multiplié par ``samples`` et d'une image un peu plus lisse.
    """

    def __init__(
        self,
        system: DiffusionSystem,
        sampling: SamplingConfig,
        device: torch.device,
        name: str,
        samples: int = 1,
    ) -> None:
        """Initialise l'enhancer à partir d'un système déjà chargé."""
        if samples < 1:
            raise ValueError("samples doit être au moins 1")
        self.samples = samples
        self.system = system
        self.sampling = sampling
        self.device = device
        self.name = name
        self.multiple = system.diffusion.denoiser.downscale

    @torch.no_grad()
    def enhance(self, image: torch.Tensor) -> torch.Tensor:
        """Restaure une image sombre (3, H, W) dans [0, 1]."""
        original_size = image.shape[-2:]
        batch = image.unsqueeze(0).to(self.device)
        batch = self._limit_size(batch)
        padded, (height, width) = pad_to_multiple(batch, self.multiple)
        cond = self.system.conditioner(padded).expand(self.samples, -1, -1, -1)
        generator = torch.Generator(device=self.device).manual_seed(self.sampling.seed)
        sample = self.system.diffusion.ddim_sample(
            cond, steps=self.sampling.ddim_steps, eta=self.sampling.eta, generator=generator
        )
        out = from_model_range(sample).mean(dim=0, keepdim=True)[..., :height, :width]
        if out.shape[-2:] != original_size:
            out = F.interpolate(out, size=original_size, mode="bilinear", align_corners=False)
        return out.squeeze(0).clamp(0, 1)

    def _limit_size(self, batch: torch.Tensor) -> torch.Tensor:
        """Réduit l'image si son plus grand côté dépasse ``max_side``."""
        longest = max(batch.shape[-2:])
        if longest <= self.sampling.max_side:
            return batch
        scale = self.sampling.max_side / longest
        return F.interpolate(batch, scale_factor=scale, mode="bilinear", align_corners=False)
