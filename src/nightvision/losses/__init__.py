"""Fonctions de perte de l'entraînement."""

from nightvision.losses.diffusion_loss import DiffusionObjective
from nightvision.losses.edge import EdgePreservationLoss, sobel_magnitude
from nightvision.losses.exposure import ExposureLoss, block_means

__all__ = [
    "DiffusionObjective",
    "EdgePreservationLoss",
    "ExposureLoss",
    "block_means",
    "sobel_magnitude",
]
