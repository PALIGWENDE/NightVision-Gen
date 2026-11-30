"""Figures avant/après avec les détections superposées (livrable de la fiche)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch

from nightvision.evaluation.detection import Detection
from nightvision.utils.image import to_uint8


def draw_detections(
    image: torch.Tensor, detections: Sequence[Detection], min_score: float = 0.5
) -> np.ndarray:
    """Dessine les détections de score ≥ ``min_score`` ; renvoie une image RGB uint8."""
    canvas = np.ascontiguousarray(to_uint8(image))
    for det in detections:
        if det.score < min_score:
            continue
        top_left = (int(det.x1), int(det.y1))
        cv2.rectangle(canvas, top_left, (int(det.x2), int(det.y2)), (0, 255, 0), 2)
        cv2.putText(
            canvas,
            f"{det.label} {det.score:.2f}",
            (top_left[0], max(12, top_left[1] - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


def save_before_after(before: np.ndarray, after: np.ndarray, path: str | Path) -> None:
    """Enregistre côte à côte l'image avant et l'image après restauration."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    panel = np.concatenate([before, after], axis=1)
    cv2.imwrite(str(path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
