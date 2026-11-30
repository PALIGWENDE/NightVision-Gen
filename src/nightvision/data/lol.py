"""Paires LOL (image sombre, référence) et jeu de patchs 128 px.

Arborescences prises en charge :
- LOL-v2 Real_captured : ``{Train,Test}/{Low,Normal}/*.png`` (version officielle)
  ou ``{Train,Test}/{Input,GT}/*.png`` (miroir Hugging Face okhater/lolv2-real) ;
- LOL-v1 : ``our485/{low,high}`` (train) et ``eval15/{low,high}`` (test).
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.utils.data import Dataset

from nightvision.config import DataConfig
from nightvision.utils.image import load_image

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}
_LAYOUTS = {
    "v2": {
        "train": [("Train/Low", "Train/Normal"), ("Train/Input", "Train/GT")],
        "test": [("Test/Low", "Test/Normal"), ("Test/Input", "Test/GT")],
    },
    "v1": {"train": [("our485/low", "our485/high")], "test": [("eval15/low", "eval15/high")]},
}


@dataclass(frozen=True)
class ImagePair:
    """Une paire alignée (image sombre, image de référence)."""

    low: Path
    high: Path
    source: str


def _index_key(path: Path) -> str:
    """Extrait l'identifiant numérique d'un nom de fichier (low00012 → 12)."""
    digits = re.findall(r"\d+", path.stem)
    return str(int(digits[-1])) if digits else path.stem


def _list_images(folder: Path) -> list[Path]:
    """Liste les images d'un dossier, triées."""
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def pair_by_index(low_dir: Path, high_dir: Path, source: str) -> list[ImagePair]:
    """Apparie les images de deux dossiers par identifiant numérique."""
    if not low_dir.is_dir() or not high_dir.is_dir():
        raise FileNotFoundError(f"dossiers introuvables : {low_dir} / {high_dir}")
    highs = {_index_key(p): p for p in _list_images(high_dir)}
    pairs = [
        ImagePair(low=low, high=highs[_index_key(low)], source=source)
        for low in _list_images(low_dir)
        if _index_key(low) in highs
    ]
    if not pairs:
        raise ValueError(f"aucune paire trouvée dans {low_dir}")
    return pairs


def discover_lol(root: str | Path, version: str, split: str) -> list[ImagePair]:
    """Trouve les paires LOL d'une version (``v1`` ou ``v2``) et d'une partition."""
    if version not in _LAYOUTS:
        raise ValueError(f"version LOL inconnue : {version}")
    if split not in ("train", "test"):
        raise ValueError("split doit valoir 'train' ou 'test'")
    root = Path(root)
    candidates = _LAYOUTS[version][split]
    for low_rel, high_rel in candidates:
        if (root / low_rel).is_dir():
            return pair_by_index(root / low_rel, root / high_rel, source=f"LOL-{version}")
    low_rel, high_rel = candidates[0]
    return pair_by_index(root / low_rel, root / high_rel, source=f"LOL-{version}")


def load_lol_pairs(cfg: DataConfig, split: str) -> list[ImagePair]:
    """Charge les paires des versions déclarées dans ``cfg.lol_version`` (v2, v1 ou v1+v2)."""
    roots = {"v1": cfg.lol_v1_root, "v2": cfg.lol_root}
    pairs: list[ImagePair] = []
    for version in cfg.lol_version.split("+"):
        pairs.extend(discover_lol(roots[version], version, split))
    return pairs


class PairedPatchDataset(Dataset):
    """Jeu de paires. En entraînement : patchs aléatoires alignés et retournements.

    Args:
        pairs: Paires (sombre, référence).
        patch_size: Taille des patchs, ou ``None`` pour les images entières (évaluation).
        augment: Active les retournements aléatoires.
        augmenter: Augmentation supplémentaire, appliquée après les retournements
            (``nightvision.data.augment.PairAugmenter``) ; ``None`` pour aucune.
    """

    def __init__(
        self,
        pairs: list[ImagePair],
        patch_size: int | None = 128,
        augment: bool = True,
        augmenter: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]
        | None = None,
    ) -> None:
        """Initialise le jeu ; ``patch_size=None`` renvoie les images entières (évaluation)."""
        self.pairs = pairs
        self.patch_size = patch_size
        self.augment = augment
        self.augmenter = augmenter

    def __len__(self) -> int:
        """Renvoie le nombre de paires."""
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        """Charge une paire et applique le même recadrage aux deux images."""
        pair = self.pairs[index]
        low, high = load_image(pair.low), load_image(pair.high)
        if low.shape != high.shape:
            raise ValueError(f"paire non alignée : {pair.low.name}")
        if self.patch_size is not None:
            low, high = self._crop(low, high)
        if self.augment:
            low, high = self._flip(low, high)
            if self.augmenter is not None:
                low, high = self.augmenter(low, high)
        return {"low": low, "high": high, "name": pair.low.name}

    def _crop(self, low: torch.Tensor, high: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Découpe un patch, au même endroit, dans les deux images."""
        size = self.patch_size
        height, width = low.shape[-2:]
        if height < size or width < size:
            raise ValueError(f"image plus petite que le patch ({height}x{width} < {size})")
        top = random.randint(0, height - size)
        left = random.randint(0, width - size)
        window = (slice(None), slice(top, top + size), slice(left, left + size))
        return low[window], high[window]

    @staticmethod
    def _flip(low: torch.Tensor, high: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Applique les mêmes retournements aléatoires aux deux images."""
        if random.random() < 0.5:
            low, high = low.flip(-1), high.flip(-1)
        if random.random() < 0.5:
            low, high = low.flip(-2), high.flip(-2)
        return low, high
