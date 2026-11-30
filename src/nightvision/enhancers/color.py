"""Correction de teinte après restauration, guidée par l'image sombre d'entrée.

Dans une image sombre, les proportions entre rouge, vert et bleu (la chromaticité globale) sont
en général justes : seule la luminosité manque. Le DDPM, entraîné sur des patchs de 128 px, voit
mal l'ambiance globale et peut dériver vers une dominante (bleue sur LOL). On recale donc les
moyennes des canaux de la sortie sur les proportions de l'entrée, en gardant la luminosité
moyenne de la sortie. Seule l'image d'entrée est utilisée : jamais la référence.
"""

from __future__ import annotations

import torch

from nightvision.enhancers.base import Enhancer

EPS = 1e-4


def channel_proportions(image: torch.Tensor) -> torch.Tensor:
    """Proportions moyennes des canaux d'une image (3, H, W), de moyenne 1.

    Args:
        image: Image dans [0, 1].

    Returns:
        Tenseur (3,) dont la moyenne vaut 1 (par exemple ``[1, 1, 1]`` pour une image grise).
    """
    means = image.mean(dim=(-2, -1)) + EPS
    return means / means.mean()


def match_chromaticity(
    output: torch.Tensor, source: torch.Tensor, strength: float = 1.0
) -> torch.Tensor:
    """Recale la teinte globale de ``output`` sur celle de ``source``.

    Chaque canal de ``output`` est multiplié par un gain, de sorte que ses proportions moyennes
    deviennent celles de ``source`` ; la luminosité moyenne de ``output`` est conservée.

    Args:
        output: Image restaurée (3, H, W) dans [0, 1].
        source: Image sombre d'entrée (3, H', W') dans [0, 1].
        strength: 0 ne change rien, 1 applique la correction complète.

    Returns:
        Image corrigée, de même taille que ``output``, dans [0, 1].
    """
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength doit être compris entre 0 et 1")
    gains = channel_proportions(source.to(output.device)) / channel_proportions(output)
    gains = 1.0 + strength * (gains - 1.0)
    return (output * gains.view(3, 1, 1)).clamp(0, 1)


class ColorCorrectedEnhancer:
    """Enveloppe un ``Enhancer`` et corrige la teinte de sa sortie (patron décorateur).

    Args:
        base: Méthode d'amélioration à corriger.
        strength: Intensité de la correction, entre 0 et 1.
    """

    def __init__(self, base: Enhancer, strength: float = 1.0) -> None:
        """Garde la méthode de base et nomme la méthode corrigée."""
        if not 0.0 <= strength <= 1.0:
            raise ValueError("strength doit être compris entre 0 et 1")
        self.base = base
        self.strength = strength
        self.name = f"{base.name}+teinte" if strength == 1.0 else f"{base.name}+teinte{strength:g}"

    def enhance(self, image: torch.Tensor) -> torch.Tensor:
        """Restaure l'image avec la méthode de base, puis corrige sa teinte."""
        return match_chromaticity(self.base.enhance(image), image, self.strength)
