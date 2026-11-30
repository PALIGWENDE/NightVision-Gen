"""Illumination sans apprentissage : maximum des canaux RGB lissé (règle F3)."""

from __future__ import annotations

import torch

from nightvision.utils.image import gaussian_blur


class MaxRGBIlluminationEstimator:
    """Calcule L = G_sigma * max(R, G, B), bornée dans [eps, 1].

    Comme rien n'est appris, aucune information du jeu de test ne peut fuiter et le même
    guide s'applique sur LOL et sur ExDark. La justification est dans docs/REGLES.md.
    """

    def __init__(self, sigma: float = 3.0, eps: float = 1e-3) -> None:
        """Initialise l'estimateur.

        Args:
            sigma: écart-type du lissage gaussien, en pixels.
            eps: valeur plancher pour éviter les divisions par zéro (R = I / L).
        """
        if sigma <= 0:
            raise ValueError("sigma doit être strictement positif")
        self.sigma = sigma
        self.eps = eps

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        """Estime la carte d'illumination d'un lot d'images (B, 3, H, W)."""
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(f"attendu (B, 3, H, W), reçu {tuple(image.shape)}")
        max_channel = image.amax(dim=1, keepdim=True)
        return gaussian_blur(max_channel, self.sigma).clamp(self.eps, 1.0)
