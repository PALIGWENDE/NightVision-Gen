"""Estimation de la carte d'illumination selon le principe Retinex (I = R · L)."""

from nightvision.illumination.base import IlluminationEstimator
from nightvision.illumination.max_rgb import MaxRGBIlluminationEstimator

__all__ = ["IlluminationEstimator", "MaxRGBIlluminationEstimator"]
