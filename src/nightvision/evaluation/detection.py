"""Utilité applicative : détecteur COCO gelé, mAP@0,5 et rappel sur ExDark (règle F9)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import torch

from nightvision.data.exdark import EXDARK_TO_COCO, Box

COCO_TARGETS = frozenset(EXDARK_TO_COCO.values())


@dataclass(frozen=True)
class Detection:
    """Une détection : boîte (x1, y1, x2, y2), classe COCO et score de confiance."""

    label: str
    score: float
    x1: float
    y1: float
    x2: float
    y2: float


class Detector(Protocol):
    """Détecteur d'objets appliqué à une image (3, H, W) dans [0, 1]."""

    def __call__(self, image: torch.Tensor) -> list[Detection]:
        """Détecte les objets d'une image."""
        ...


class TorchvisionCocoDetector:
    """Faster R-CNN ResNet50-FPN v2 préentraîné sur COCO, **gelé** (eval + aucun gradient).

    Seules les 12 classes qui correspondent à ExDark sont conservées.
    """

    def __init__(self, device: torch.device, score_threshold: float = 0.05) -> None:
        """Charge le détecteur (dépendance optionnelle ``nightvision[detection]``)."""
        try:
            from torchvision.models.detection import (
                FasterRCNN_ResNet50_FPN_V2_Weights,
                fasterrcnn_resnet50_fpn_v2,
            )
        except ImportError as error:
            raise ImportError("pip install torchvision pour activer la détection") from error
        weights = FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
        self.model = fasterrcnn_resnet50_fpn_v2(weights=weights, box_score_thresh=score_threshold)
        self.model.eval().requires_grad_(False).to(device)
        self.categories = weights.meta["categories"]
        self.device = device

    @torch.no_grad()
    def __call__(self, image: torch.Tensor) -> list[Detection]:
        """Applique le détecteur et ne garde que les classes ExDark."""
        output = self.model([image.to(self.device)])[0]
        detections = []
        for box, label, score in zip(
            output["boxes"].tolist(),
            output["labels"].tolist(),
            output["scores"].tolist(),
            strict=True,
        ):
            name = self.categories[label]
            if name in COCO_TARGETS:
                detections.append(Detection(name, score, *box))
        return detections


def iou(a: Box | Detection, b: Box | Detection) -> float:
    """Intersection sur union de deux boîtes."""
    inter_w = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    inter_h = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = inter_w * inter_h
    union = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter
    return inter / union if union > 0 else 0.0


def _match_image(
    detections: Sequence[Detection], truths: Sequence[Box], threshold: float
) -> list[tuple[float, bool]]:
    """Apparie les détections d'une image (une classe), par score décroissant."""
    matched = [False] * len(truths)
    results = []
    for det in sorted(detections, key=lambda d: -d.score):
        overlaps = [iou(det, truth) for truth in truths]
        best = int(np.argmax(overlaps)) if overlaps else -1
        is_tp = best >= 0 and overlaps[best] >= threshold and not matched[best]
        if is_tp:
            matched[best] = True
        results.append((det.score, is_tp))
    return results


def average_precision(matches: Iterable[tuple[float, bool]], n_truths: int) -> tuple[float, float]:
    """Calcule l'AP (interpolation sur tous les points, VOC 2010+) et le rappel final."""
    ordered = sorted(matches, key=lambda m: -m[0])
    if n_truths == 0:
        return 0.0, 0.0
    if not ordered:
        return 0.0, 0.0
    tp = np.cumsum([m[1] for m in ordered], dtype=float)
    fp = np.cumsum([not m[1] for m in ordered], dtype=float)
    recall = tp / n_truths
    precision = tp / np.maximum(tp + fp, 1e-12)
    recall = np.concatenate([[0.0], recall, [1.0]])
    precision = np.concatenate([[0.0], precision, [0.0]])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    steps = np.where(recall[1:] != recall[:-1])[0]
    ap = float(np.sum((recall[steps + 1] - recall[steps]) * precision[steps + 1]))
    return ap, float(recall[-2])


@dataclass
class DetectionReport:
    """Résultats de détection agrégés."""

    mean_ap: float
    mean_recall: float
    per_class: dict[str, dict[str, float]] = field(default_factory=dict)


def evaluate_detections(
    predictions: dict[str, list[Detection]],
    truths: dict[str, list[Box]],
    iou_threshold: float = 0.5,
) -> DetectionReport:
    """Calcule l'AP et le rappel par classe, puis leurs moyennes sur les classes présentes."""
    per_class = {}
    for label in sorted(COCO_TARGETS):
        matches: list[tuple[float, bool]] = []
        n_truths = 0
        for image_id, image_truths in truths.items():
            gts = [t for t in image_truths if t.label == label]
            dets = [d for d in predictions.get(image_id, []) if d.label == label]
            n_truths += len(gts)
            matches.extend(_match_image(dets, gts, iou_threshold))
        if n_truths:
            ap, rec = average_precision(matches, n_truths)
            per_class[label] = {"ap": ap, "recall": rec, "n_truths": float(n_truths)}
    if not per_class:
        return DetectionReport(0.0, 0.0, {})
    return DetectionReport(
        mean_ap=float(np.mean([v["ap"] for v in per_class.values()])),
        mean_recall=float(np.mean([v["recall"] for v in per_class.values()])),
        per_class=per_class,
    )
