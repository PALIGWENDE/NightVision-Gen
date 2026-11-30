"""Partition train/validation par scène et contrôle des fuites (règle F12).

Dans LOL-v2 Real, une même scène est photographiée plusieurs fois (expositions et cadrages
voisins). Les 689 paires d'entraînement ne couvrent qu'environ 250 scènes. Si la validation
était tirée image par image, des vues de la même scène se retrouveraient des deux côtés et la
validation serait trop optimiste. On regroupe donc les images par scène, puis on tire des
scènes entières. La validation est prise dans le train ; le test LOL ne sert jamais à faire
des choix.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from nightvision.data.lol import ImagePair

SCENE_THRESHOLD = 0.95
"""Corrélation (images 48×32 centrées-réduites) au-delà de laquelle deux vues = même scène."""


def scene_vector(path: Path) -> np.ndarray:
    """Vecteur de scène : luminance 48×32, centrée et normée (insensible à l'exposition)."""
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"image illisible : {path}")
    small = cv2.resize(gray, (48, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    small -= small.mean()
    return small / (np.linalg.norm(small) + 1e-8)


def _vectors(pairs: list[ImagePair]) -> np.ndarray:
    """Empile les vecteurs de scène des images de référence."""
    return np.stack([scene_vector(p.high) for p in pairs])


def _find(parent: list[int], i: int) -> int:
    """Racine d'un élément (union-find avec compression de chemin)."""
    while parent[i] != i:
        parent[i] = parent[parent[i]]
        i = parent[i]
    return i


def scene_groups(pairs: list[ImagePair], threshold: float = SCENE_THRESHOLD) -> list[int]:
    """Associe à chaque paire l'identifiant de sa scène (composantes connexes de similarité)."""
    vectors = _vectors(pairs)
    similar = np.triu(vectors @ vectors.T >= threshold, k=1)
    parent = list(range(len(pairs)))
    for i, j in zip(*np.nonzero(similar), strict=True):
        parent[_find(parent, int(i))] = _find(parent, int(j))
    return [_find(parent, i) for i in range(len(pairs))]


def split_train_val(
    pairs: list[ImagePair],
    val_fraction: float,
    seed: int,
    threshold: float = SCENE_THRESHOLD,
) -> tuple[list[ImagePair], list[ImagePair]]:
    """Sépare de façon déterministe des scènes entières de validation, prises dans le train."""
    ordered = sorted(pairs, key=lambda p: str(p.low))
    if val_fraction == 0:
        return ordered, []
    groups: dict[int, list[ImagePair]] = {}
    for pair, group in zip(ordered, scene_groups(ordered, threshold), strict=True):
        groups.setdefault(group, []).append(pair)
    scenes = sorted(groups.values(), key=lambda g: str(g[0].low))
    random.Random(seed).shuffle(scenes)
    target = round(len(ordered) * val_fraction)
    val: list[ImagePair] = []
    train: list[ImagePair] = []
    for scene in scenes:
        (val if len(val) < target else train).extend(scene)
    return train, val


@dataclass
class LeakageReport:
    """Résultat du contrôle des fuites entre deux partitions."""

    shared_files: list[str] = field(default_factory=list)
    shared_content: list[tuple[str, str, float]] = field(default_factory=list)
    max_similarity: float = 0.0

    @property
    def is_clean(self) -> bool:
        """Vrai si aucun fichier ni aucune scène n'est commun aux deux partitions."""
        return not self.shared_files and not self.shared_content


def check_leakage(
    train: list[ImagePair], test: list[ImagePair], threshold: float = SCENE_THRESHOLD
) -> LeakageReport:
    """Détecte les fichiers communs et les vues d'une même scène entre deux partitions."""
    train_files = {p.low.resolve() for p in train} | {p.high.resolve() for p in train}
    test_files = {p.low.resolve() for p in test} | {p.high.resolve() for p in test}
    shared = sorted(str(p) for p in train_files & test_files)
    if not train or not test:
        return LeakageReport(shared_files=shared)
    similarity = _vectors(train) @ _vectors(test).T
    duplicates = [
        (train[i].high.name, test[j].high.name, float(similarity[i, j]))
        for i, j in zip(*np.nonzero(similarity >= threshold), strict=True)
    ]
    return LeakageReport(shared, duplicates, float(similarity.max()))
