"""Méthodes d'amélioration : toutes respectent l'interface ``Enhancer`` (principe de Liskov)."""

from nightvision.enhancers.base import Enhancer, IdentityEnhancer
from nightvision.enhancers.classical import ClaheEnhancer, GammaEnhancer
from nightvision.enhancers.color import ColorCorrectedEnhancer

__all__ = [
    "ClaheEnhancer",
    "ColorCorrectedEnhancer",
    "Enhancer",
    "GammaEnhancer",
    "IdentityEnhancer",
]
