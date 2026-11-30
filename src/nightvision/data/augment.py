"""Augmentation des paires d'entraînement (lutte contre le sur-apprentissage sur 619 images).

Deux familles de transformations :

- **géométriques et de couleur, appliquées aux deux images** (rotations de 90°, permutation des
  canaux) : la paire reste cohérente, on fabrique simplement de nouvelles scènes plausibles ;
- **appliquées à l'image sombre seule** (exposition, bruit) : la référence ne change pas, le
  modèle apprend donc à produire la même image quel que soit le niveau d'obscurité ou de bruit
  du capteur.

Toutes les transformations sont désactivées par défaut (configurations existantes inchangées).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import torch

from nightvision.config import DataConfig

Pair = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class PairAugmenter:
    """Transformations aléatoires d'une paire (sombre, référence) au format (3, H, W) dans [0, 1].

    Args:
        rot90: Rotation aléatoire de 0, 90, 180 ou 270° (patchs carrés uniquement).
        exposure: Amplitude de la variation d'exposition de l'image sombre : le facteur est tiré
            entre ``1 / (1 + exposure)`` et ``1 + exposure`` (0 : désactivé).
        noise: Écart-type maximal du bruit gaussien ajouté à l'image sombre (0 : désactivé).
        channel_shuffle: Permutation aléatoire des canaux RVB, la même pour les deux images.
    """

    rot90: bool = False
    exposure: float = 0.0
    noise: float = 0.0
    channel_shuffle: bool = False

    def __post_init__(self) -> None:
        """Valide les amplitudes."""
        if self.exposure < 0 or self.noise < 0:
            raise ValueError("exposure et noise doivent être positifs ou nuls")

    @classmethod
    def from_config(cls, cfg: DataConfig) -> PairAugmenter:
        """Construit l'augmenteur à partir de la section ``data`` de la configuration."""
        return cls(cfg.aug_rot90, cfg.aug_exposure, cfg.aug_noise, cfg.aug_channel_shuffle)

    @property
    def active(self) -> bool:
        """Vrai si au moins une transformation est activée."""
        return self.rot90 or self.exposure > 0 or self.noise > 0 or self.channel_shuffle

    def __call__(self, low: torch.Tensor, high: torch.Tensor) -> Pair:
        """Applique les transformations activées et renvoie la nouvelle paire."""
        if self.rot90:
            low, high = rotate_pair(low, high, random.randint(0, 3))
        if self.channel_shuffle:
            order = torch.randperm(3)
            low, high = low[order], high[order]
        if self.exposure > 0:
            low = scale_exposure(low, random_factor(self.exposure))
        if self.noise > 0:
            low = add_noise(low, random.uniform(0.0, self.noise))
        return low, high


def rotate_pair(low: torch.Tensor, high: torch.Tensor, quarters: int) -> Pair:
    """Tourne les deux images de ``quarters`` × 90° ; refuse les images non carrées."""
    if quarters % 4 and low.shape[-1] != low.shape[-2]:
        raise ValueError("la rotation de 90° demande des patchs carrés")
    return torch.rot90(low, quarters, dims=(-2, -1)), torch.rot90(high, quarters, dims=(-2, -1))


def random_factor(amplitude: float) -> float:
    """Facteur tiré uniformément en échelle logarithmique dans [1/(1+a), 1+a]."""
    bound = math.log1p(amplitude)
    return math.exp(random.uniform(-bound, bound))


def scale_exposure(image: torch.Tensor, factor: float) -> torch.Tensor:
    """Multiplie l'intensité de l'image par ``factor`` (bornée à [0, 1])."""
    return (image * factor).clamp(0, 1)


def add_noise(image: torch.Tensor, std: float) -> torch.Tensor:
    """Ajoute un bruit gaussien d'écart-type ``std`` (borné à [0, 1])."""
    if std <= 0:
        return image
    return (image + torch.randn_like(image) * std).clamp(0, 1)
