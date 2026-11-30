"""Protocoles d'évaluation sur LOL (qualité d'image) et ExDark (utilité pour la détection)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

import torch

from nightvision.data.exdark import Box, ExDarkSample, ImageMetadata, parse_annotation
from nightvision.data.lol import ImagePair
from nightvision.enhancers.base import Enhancer
from nightvision.evaluation.detection import Detection, Detector, evaluate_detections
from nightvision.evaluation.metrics import clipped_fraction, high_frequency_energy, psnr, ssim
from nightvision.evaluation.progress import ProgressLog
from nightvision.evaluation.timing import timed
from nightvision.evaluation.visualize import draw_detections, save_before_after
from nightvision.utils.image import load_image, save_image

PairMetric = Callable[[torch.Tensor, torch.Tensor], float]
ImageMetric = Callable[[torch.Tensor], float]


def _summary(rows: list[dict[str, Any]], keys: Sequence[str]) -> dict[str, float]:
    """Calcule la moyenne de chaque métrique sur les images (valeurs infinies exclues)."""
    out = {}
    for key in keys:
        values = [r[key] for r in rows if key in r and r[key] != float("inf")]
        if values:
            out[key] = mean(values)
    return out


def evaluate_lol(
    enhancer: Enhancer,
    pairs: Sequence[ImagePair],
    device: torch.device,
    lpips: PairMetric | None = None,
    output_dir: Path | None = None,
    dataset_name: str = "LOL-test",
) -> dict[str, Any]:
    """Évalue PSNR, SSIM, LPIPS, saturation, artefacts et temps par image sur LOL.

    ``dataset_name`` vaut ``"LOL-test"`` pour le résultat final, ``"LOL-val"`` pour les réglages
    (validation prise dans le train).
    """
    rows = []
    for pair in pairs:
        low, high = load_image(pair.low), load_image(pair.high)
        restored, seconds = timed(lambda low=low: enhancer.enhance(low.to(device)), device)
        restored = restored.cpu()
        row = {
            "image": pair.low.name,
            "psnr": psnr(restored, high),
            "ssim": ssim(restored, high),
            "clipped_fraction": clipped_fraction(restored),
            "hf_energy": high_frequency_energy(restored),
            "hf_energy_reference": high_frequency_energy(high),
            "seconds": seconds,
        }
        if lpips is not None:
            row["lpips"] = lpips(restored, high)
        if output_dir is not None:
            save_image(restored, output_dir / pair.low.name)
        rows.append(row)
    keys = ["psnr", "ssim", "lpips", "clipped_fraction", "hf_energy", "hf_energy_reference"]
    return {
        "method": enhancer.name,
        "dataset": dataset_name,
        "n_images": len(rows),
        "summary": _summary(rows, [*keys, "seconds"]),
        "per_image": rows,
    }


def _per_group_detection(
    predictions: dict[str, list[Detection]],
    truths: dict[str, list[Box]],
    groups: dict[str, str],
) -> dict[str, dict[str, float]]:
    """Calcule mAP et rappel par groupe d'images (type d'éclairage, intérieur/extérieur)."""
    out = {}
    for group in sorted(set(groups.values())):
        ids = [image_id for image_id, g in groups.items() if g == group]
        report = evaluate_detections({i: predictions[i] for i in ids}, {i: truths[i] for i in ids})
        out[group] = {"mAP@0.5": report.mean_ap, "recall@0.5": report.mean_recall, "n": len(ids)}
    return out


def _save_figure(
    image: torch.Tensor,
    restored: torch.Tensor,
    detector: Detector,
    after: list[Detection],
    path: Path,
) -> None:
    """Enregistre la figure avant/après, avec les détections sur les deux images."""
    before = draw_detections(image, detector(image))
    save_before_after(before, draw_detections(restored, after), path)


def _evaluate_sample(
    sample: ExDarkSample,
    enhancer: Enhancer,
    detector: Detector,
    device: torch.device,
    niqe: ImageMetric | None,
    figure: Path | None,
) -> dict[str, Any]:
    """Restaure une image, la passe au détecteur et renvoie son entrée de journal."""
    image = load_image(sample.image)
    restored, seconds = timed(lambda image=image: enhancer.enhance(image.to(device)), device)
    restored = restored.cpu()
    detections = detector(restored)
    row: dict[str, Any] = {
        "image": f"{sample.folder_class}/{sample.image.name}",
        "seconds": seconds,
        "clipped_fraction": clipped_fraction(restored),
    }
    if niqe is not None:
        row["niqe"] = niqe(restored)
    if figure is not None:
        _save_figure(image, restored, detector, detections, figure)
    return {"image": row["image"], "row": row, "detections": [asdict(d) for d in detections]}


def evaluate_exdark(
    enhancer: Enhancer,
    samples: Sequence[ExDarkSample],
    detector: Detector,
    device: torch.device,
    niqe: ImageMetric | None = None,
    figures_dir: Path | None = None,
    max_figures: int = 24,
    metadata: dict[str, ImageMetadata] | None = None,
    progress: ProgressLog | None = None,
) -> dict[str, Any]:
    """Applique le détecteur gelé aux images améliorées ; mesure mAP, rappel et NIQE.

    Si ``metadata`` (imageclasslist.txt) est fourni, les résultats sont aussi ventilés par
    type d'éclairage et par scène intérieure/extérieure, pour l'analyse des échecs. Avec
    ``progress``, chaque image terminée est journalisée et une reprise saute les images déjà
    faites (leurs résultats, temps compris, sont relus dans le journal).
    """
    predictions, truths, rows = {}, {}, []
    for index, sample in enumerate(samples):
        image_id = f"{sample.folder_class}/{sample.image.name}"
        if progress is not None and image_id in progress:
            record = progress.get(image_id)
        else:
            figure = None
            if figures_dir is not None and index < max_figures:
                figure = figures_dir / f"{sample.folder_class}_{sample.image.stem}.jpg"
            record = _evaluate_sample(sample, enhancer, detector, device, niqe, figure)
            if progress is not None:
                progress.add(record)
                _report_progress(len(progress), len(samples))
        predictions[image_id] = [Detection(**d) for d in record["detections"]]
        truths[image_id] = parse_annotation(sample.annotation)
        rows.append(record["row"])
    report = evaluate_detections(predictions, truths)
    result = {
        "method": enhancer.name,
        "dataset": "ExDark-subset",
        "n_images": len(rows),
        "summary": {
            "mAP@0.5": report.mean_ap,
            "recall@0.5": report.mean_recall,
            **_summary(rows, ["niqe", "clipped_fraction", "seconds"]),
        },
        "per_class": report.per_class,
        "per_image": rows,
    }
    if metadata:
        result.update(_breakdowns(predictions, truths, metadata))
    return result


def _report_progress(done: int, total: int, every: int = 25) -> None:
    """Affiche l'avancement toutes les ``every`` images (lu dans le journal d'évaluation)."""
    if done % every == 0 or done == total:
        print(f"[progression] {done}/{total} images", flush=True)


def _breakdowns(
    predictions: dict[str, list[Detection]],
    truths: dict[str, list[Box]],
    metadata: dict[str, ImageMetadata],
) -> dict[str, Any]:
    """Ventile les résultats de détection selon les métadonnées ExDark connues."""
    known = {i: metadata[i.split("/", 1)[1]] for i in truths if i.split("/", 1)[1] in metadata}
    lighting = {i: m.lighting for i, m in known.items()}
    scene = {i: ("extérieur" if m.outdoor else "intérieur") for i, m in known.items()}
    return {
        "per_lighting": _per_group_detection(predictions, truths, lighting),
        "per_scene": _per_group_detection(predictions, truths, scene),
    }
