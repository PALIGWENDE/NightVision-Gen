"""Évalue une méthode (sombre, gamma, CLAHE ou checkpoint A/B/C) sur LOL-test ou ExDark.

Exemples :
    python -m nightvision.cli.evaluate --method clahe --dataset lol
    python -m nightvision.cli.evaluate --checkpoint models/model_b/last.pt --dataset exdark
    python -m nightvision.cli.evaluate --checkpoint models/model_a/best.pt --dataset lol --split val

Ajouter ``--teinte 1`` applique la correction de teinte après la méthode ; ``--samples 4``
moyenne 4 tirages du DDPM pour chaque image.
``--split val`` évalue sur la validation (prise dans le train) : c'est elle qui sert aux
réglages. Le test ne sert qu'au résultat final.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from nightvision.config import DataConfig, ExperimentConfig, load_config
from nightvision.data.exdark import discover_exdark, load_image_metadata, stratified_subset
from nightvision.data.lol import ImagePair, load_lol_pairs
from nightvision.data.splits import split_train_val
from nightvision.enhancers import (
    ClaheEnhancer,
    ColorCorrectedEnhancer,
    Enhancer,
    GammaEnhancer,
    IdentityEnhancer,
)
from nightvision.enhancers.diffusion_enhancer import DiffusionEnhancer
from nightvision.evaluation.detection import TorchvisionCocoDetector
from nightvision.evaluation.perceptual import LpipsMetric, NiqeMetric
from nightvision.evaluation.progress import ProgressLog
from nightvision.evaluation.runner import evaluate_exdark, evaluate_lol
from nightvision.models.factory import load_checkpoint
from nightvision.utils.seed import resolve_device

BASELINES = {"sombre": IdentityEnhancer, "gamma": GammaEnhancer, "clahe": ClaheEnhancer}


def parse_args() -> argparse.Namespace:
    """Lit les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--method", choices=sorted(BASELINES))
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--dataset", choices=["lol", "exdark"], required=True)
    parser.add_argument(
        "--split", choices=["test", "val"], default="test", help="LOL : test (final) ou val"
    )
    parser.add_argument(
        "--teinte", type=float, default=None, help="correction de teinte (0 à 1) après la méthode"
    )
    parser.add_argument(
        "--config", type=Path, default=None, help="YAML dont on lit la section data (références)"
    )
    parser.add_argument("--ddim-steps", type=int, default=None)
    parser.add_argument(
        "--samples", type=int, default=1, help="DDPM : nombre de tirages moyennés par image"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-perceptual", action="store_true", help="désactive LPIPS/NIQE")
    parser.add_argument("--output", type=Path, default=Path("reports/runs"))
    return parser.parse_args()


def build_enhancer(
    args: argparse.Namespace, device: torch.device
) -> tuple[Enhancer, ExperimentConfig | None]:
    """Instancie la méthode demandée, avec la correction de teinte si elle est demandée."""
    enhancer, cfg = _base_enhancer(args, device)
    if args.teinte is not None:
        enhancer = ColorCorrectedEnhancer(enhancer, args.teinte)
    return enhancer, cfg


def _base_enhancer(
    args: argparse.Namespace, device: torch.device
) -> tuple[Enhancer, ExperimentConfig | None]:
    """Instancie la méthode de base (référence classique ou checkpoint)."""
    if args.method is not None:
        return BASELINES[args.method](), None
    system, cfg = load_checkpoint(args.checkpoint, device)
    sampling = cfg.sampling
    if args.ddim_steps is not None:
        sampling = replace(sampling, ddim_steps=args.ddim_steps)
    name = f"{cfg.name}_ddim{sampling.ddim_steps}"
    if args.samples > 1:
        name = f"{name}_x{args.samples}"
    return DiffusionEnhancer(system, sampling, device, name, args.samples), cfg


def lol_pairs(data_cfg: DataConfig, split: str) -> list[ImagePair]:
    """Paires LOL du test, ou de la validation tirée du train (découpage de l'entraînement)."""
    if split == "test":
        return load_lol_pairs(data_cfg, "test")
    _, val = split_train_val(
        load_lol_pairs(data_cfg, "train"), data_cfg.val_fraction, data_cfg.seed
    )
    return val


def _optional_metric(factory: type, device: torch.device, enabled: bool) -> Any:
    """Instancie une métrique optionnelle, ou renvoie None si son package est absent."""
    if not enabled:
        return None
    try:
        return factory(device)
    except ImportError as error:
        print(f"[avertissement] {error}")
        return None


def run(args: argparse.Namespace) -> dict:
    """Exécute l'évaluation et renvoie le rapport."""
    device = resolve_device(args.device)
    enhancer, cfg = build_enhancer(args, device)
    if cfg is not None:
        data_cfg = cfg.data
    else:
        data_cfg = load_config(args.config).data if args.config else DataConfig()
    perceptual = not args.no_perceptual
    if args.dataset == "lol":
        label = "lol" if args.split == "test" else "lol-val"
        run_dir = args.output / f"{label}_{enhancer.name}"
        pairs = lol_pairs(data_cfg, args.split)
        lpips = _optional_metric(LpipsMetric, device, perceptual)
        name = "LOL-test" if args.split == "test" else "LOL-val"
        return evaluate_lol(enhancer, pairs, device, lpips, run_dir / "images", name)

    run_dir = args.output / f"{args.dataset}_{enhancer.name}"

    samples = stratified_subset(
        discover_exdark(data_cfg.exdark_images, data_cfg.exdark_annotations),
        data_cfg.exdark_subset_size,
        data_cfg.seed,
    )
    niqe = _optional_metric(NiqeMetric, device, perceptual)
    detector = TorchvisionCocoDetector(device)
    meta_path = Path(data_cfg.exdark_metadata)
    metadata = load_image_metadata(meta_path) if meta_path.is_file() else None
    progress = ProgressLog(run_dir / "progression.jsonl")
    if len(progress):
        print(f"[reprise] {len(progress)} images déjà évaluées : on continue")
    return evaluate_exdark(
        enhancer,
        samples,
        detector,
        device,
        niqe,
        run_dir / "figures",
        metadata=metadata,
        progress=progress,
    )


def main() -> None:
    """Lance l'évaluation et enregistre le rapport JSON."""
    args = parse_args()
    report = run(args)
    out = args.output / f"{report['dataset']}_{report['method']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    if report["dataset"] == "ExDark-subset":  # rapport écrit : le journal ne sert plus
        ProgressLog(args.output / f"exdark_{report['method']}" / "progression.jsonl").clear()
    print(json.dumps(report["summary"], indent=2))
    print(f"[ok] rapport : {out}")


if __name__ == "__main__":
    main()
