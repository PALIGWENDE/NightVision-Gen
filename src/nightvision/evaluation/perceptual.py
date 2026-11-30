"""Métriques perceptuelles optionnelles : LPIPS (avec référence) et NIQE (sans référence).

Les réseaux de LPIPS et NIQE ne servent qu'à mesurer, jamais à générer : la règle F1
ne concerne que le générateur.
"""

from __future__ import annotations

import torch


class LpipsMetric:
    """LPIPS-AlexNet (package ``lpips``) ; plus la valeur est basse, mieux c'est."""

    def __init__(self, device: torch.device) -> None:
        """Charge le réseau LPIPS (dépendance optionnelle ``nightvision[metrics]``)."""
        try:
            import lpips
        except ImportError as error:
            raise ImportError("pip install lpips pour activer LPIPS") from error
        self.model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        self.device = device

    @torch.no_grad()
    def __call__(self, prediction: torch.Tensor, target: torch.Tensor) -> float:
        """Calcule la distance LPIPS entre deux images (3, H, W) dans [0, 1]."""
        x = prediction.unsqueeze(0).to(self.device) * 2 - 1
        y = target.unsqueeze(0).to(self.device) * 2 - 1
        return self.model(x, y).item()


class NiqeMetric:
    """NIQE (package ``pyiqa``), sans référence ; plus la valeur est basse, mieux c'est."""

    def __init__(self, device: torch.device) -> None:
        """Initialise NIQE (dépendance optionnelle ``nightvision[metrics]``)."""
        try:
            import pyiqa
        except ImportError as error:
            raise ImportError("pip install pyiqa pour activer NIQE") from error
        self.model = pyiqa.create_metric("niqe", device=device)
        self.device = device

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> float:
        """Calcule le score NIQE d'une image (3, H, W) dans [0, 1]."""
        return float(self.model(image.unsqueeze(0).to(self.device)).item())
