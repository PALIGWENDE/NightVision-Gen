"""Interface commune des méthodes d'amélioration (principe d'inversion des dépendances)."""

from __future__ import annotations

from typing import Protocol

import torch


class Enhancer(Protocol):
    """Transforme une image sombre (3, H, W) dans [0, 1] en image éclaircie de même taille."""

    name: str

    def enhance(self, image: torch.Tensor) -> torch.Tensor:
        """Améliore une image."""
        ...


class IdentityEnhancer:
    """Ne modifie pas l'image : c'est la mesure « avant restauration »."""

    name = "sombre"

    def enhance(self, image: torch.Tensor) -> torch.Tensor:
        """Renvoie l'image telle quelle."""
        return image
