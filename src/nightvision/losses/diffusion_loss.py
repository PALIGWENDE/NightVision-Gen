"""Objectif d'entraînement : MSE sur epsilon, plus les pertes auxiliaires sur le x0 prédit."""

from __future__ import annotations

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from nightvision.losses.edge import EdgePreservationLoss
from nightvision.losses.exposure import ExposureLoss
from nightvision.models.diffusion import DiffusionOutput


class DiffusionObjective:
    """Combine L_simple = ||eps - eps_theta||², lambda_c · L_contours et lambda_e · L_exposition.

    Les pertes auxiliaires sont pondérées par alpha_bar_t : aux pas très bruités, le x0
    prédit n'est pas fiable, ces pas comptent donc peu.

    Args:
        edge_weight: Poids de la perte de contours (variante C ; 0 pour A et B).
        exposure_weight: Poids de la perte d'exposition (0 : désactivée).
    """

    def __init__(self, edge_weight: float = 0.0, exposure_weight: float = 0.0) -> None:
        """Initialise l'objectif ; un poids nul désactive la perte correspondante."""
        if edge_weight < 0 or exposure_weight < 0:
            raise ValueError("les poids des pertes doivent être positifs ou nuls")
        self.auxiliary: dict[str, tuple[float, nn.Module]] = {}
        if edge_weight > 0:
            self.auxiliary["edge_loss"] = (edge_weight, EdgePreservationLoss())
        if exposure_weight > 0:
            self.auxiliary["exposure_loss"] = (exposure_weight, ExposureLoss())

    def __call__(self, output: DiffusionOutput, target: torch.Tensor) -> dict[str, torch.Tensor]:
        """Renvoie la perte totale et ses composantes (pour la journalisation)."""
        noise_loss = F.mse_loss(output.predicted_noise.float(), output.noise.float())
        losses = {"noise_loss": noise_loss}
        total = noise_loss
        for name, (weight, loss) in self.auxiliary.items():
            value = loss(output.predicted_x0.float(), target.float(), output.signal_weight.float())
            losses[name] = value
            total = total + weight * value
        losses["loss"] = total
        return losses
