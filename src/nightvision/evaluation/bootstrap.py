"""Intervalles de confiance par bootstrap sur les scènes (et non sur les images).

Les 100 images du test LOL-v2 ne couvrent que 43 scènes : les images d'une même scène sont
corrélées. Tirer les images une à une donnerait des intervalles trop étroits. On tire donc des
scènes entières avec remise (« bootstrap par grappes »), et on recalcule la moyenne par image
sur les scènes tirées.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Interval:
    """Moyenne et intervalle de confiance (bornes ``low`` et ``high``)."""

    mean: float
    low: float
    high: float


def _clusters(values: Mapping[str, float], scenes: Mapping[str, int]) -> list[np.ndarray]:
    """Regroupe les valeurs par scène (seules les images présentes dans ``values`` comptent)."""
    groups: dict[int, list[float]] = {}
    for image, value in values.items():
        groups.setdefault(scenes[image], []).append(value)
    if not groups:
        raise ValueError("aucune valeur à rééchantillonner")
    return [np.asarray(v, dtype=float) for v in groups.values()]


def scene_bootstrap(
    values: Mapping[str, float],
    scenes: Mapping[str, int],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Intervalle de confiance de la moyenne par image, en rééchantillonnant les scènes.

    Args:
        values: Valeur de la métrique pour chaque image.
        scenes: Identifiant de scène de chaque image.
        n_resamples: Nombre de tirages bootstrap.
        confidence: Niveau de confiance (0,95 : intervalle à 95 %).
        seed: Graine du générateur (résultat reproductible).

    Returns:
        La moyenne observée et les percentiles du bootstrap.
    """
    if not 0 < confidence < 1:
        raise ValueError("confidence doit être strictement entre 0 et 1")
    clusters = _clusters(values, scenes)
    sums = np.array([c.sum() for c in clusters])
    counts = np.array([len(c) for c in clusters])
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(clusters), size=(n_resamples, len(clusters)))
    means = sums[picks].sum(axis=1) / counts[picks].sum(axis=1)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(means, [tail, 100 - tail])
    return Interval(float(sums.sum() / counts.sum()), float(low), float(high))


def paired_difference(
    first: Mapping[str, float],
    second: Mapping[str, float],
    scenes: Mapping[str, int],
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Interval:
    """Intervalle de confiance de l'écart moyen ``first - second`` sur les mêmes images.

    Si l'intervalle ne contient pas 0, l'écart entre les deux méthodes est significatif.
    """
    differences = {image: first[image] - second[image] for image in set(first) & set(second)}
    return scene_bootstrap(differences, scenes, n_resamples, confidence, seed)
