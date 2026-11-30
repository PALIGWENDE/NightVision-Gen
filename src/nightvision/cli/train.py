"""Entraîne une variante (A, B ou C) du DDPM sur le train LOL.

Exemples :
    ``python -m nightvision.cli.train --config configs/model_b.yaml``
    ``python -m nightvision.cli.train --config configs/model_b.yaml --resume --stop-at 07:00``

Ctrl+C, la fermeture de la fenêtre ou l'heure limite déclenchent une sauvegarde de ``last.pt``
avant l'arrêt (code de sortie 3). ``--resume`` repart de ce ``last.pt`` s'il existe.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace

import torch
from torch.utils.data import DataLoader

from nightvision.config import ExperimentConfig, load_config
from nightvision.data.augment import PairAugmenter
from nightvision.data.lol import ImagePair, PairedPatchDataset, load_lol_pairs
from nightvision.data.splits import check_leakage, split_train_val
from nightvision.losses import DiffusionObjective
from nightvision.models.factory import build_system
from nightvision.tracking import ConsoleLogger, MetricLogger, MlflowLogger
from nightvision.training.interruption import EXIT_INTERRUPTED, StopSignal, ignore_interrupts
from nightvision.training.schedule import keep_awake, parse_deadline
from nightvision.training.trainer import Trainer
from nightvision.training.validation import Validator
from nightvision.utils.seed import resolve_device, seed_everything


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Lit les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="fichier YAML d'expérience")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-steps", type=int, default=None, help="surcharge max_steps")
    parser.add_argument("--mlflow", action="store_true", help="journaliser dans MLflow")
    parser.add_argument(
        "--resume", action="store_true", help="reprendre depuis last.pt s'il existe"
    )
    parser.add_argument(
        "--stop-at", default=None, help="heure limite (HH:MM ou date ISO) : sauvegarde puis arrêt"
    )
    return parser.parse_args(argv)


def prepare_pairs(cfg: ExperimentConfig) -> tuple[list[ImagePair], list[ImagePair]]:
    """Découpe train/val par scène et s'arrête si une fuite est détectée (règle F12)."""
    train_pairs, val_pairs = split_train_val(
        load_lol_pairs(cfg.data, "train"), cfg.data.val_fraction, cfg.data.seed
    )
    test_pairs = load_lol_pairs(cfg.data, "test")
    for label, other in (("test", test_pairs), ("val", val_pairs)):
        leakage = check_leakage(train_pairs, other)
        print(
            f"[fuites] train/{label} propre : {leakage.is_clean} "
            f"(similarité max {leakage.max_similarity:.3f})"
        )
        if not leakage.is_clean:
            print(json.dumps(leakage.__dict__, indent=2, default=str))
            raise SystemExit(f"fuite détectée entre train et {label} : entraînement interrompu")
    print(f"[données] train={len(train_pairs)} val={len(val_pairs)} ({cfg.data.lol_version})")
    return train_pairs, val_pairs


def build_loader(cfg: ExperimentConfig, pairs: list[ImagePair], device: torch.device) -> DataLoader:
    """Chargeur de patchs ; les workers ignorent Ctrl+C pour laisser le temps de sauvegarder."""
    workers = cfg.train.num_workers
    return DataLoader(
        PairedPatchDataset(
            pairs, cfg.data.patch_size, augment=True, augmenter=PairAugmenter.from_config(cfg.data)
        ),
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        drop_last=True,
        persistent_workers=workers > 0,
        worker_init_fn=ignore_interrupts if workers > 0 else None,
    )


def build_validator(
    cfg: ExperimentConfig, pairs: list[ImagePair], device: torch.device
) -> Validator | None:
    """Validateur sur les scènes de validation (prises dans le train), s'il y en a."""
    if not pairs:
        return None
    return Validator(
        pairs, cfg.sampling, device, cfg.train.val_ddim_steps, cfg.train.val_max_images
    )


def resume_if_possible(trainer: Trainer, seed: int) -> None:
    """Recharge ``last.pt`` s'il existe, puis recale les graines sur le pas atteint.

    Recaler les graines évite de revoir exactement la même suite de patchs à chaque reprise.
    """
    last = trainer.checkpoint_path("last")
    if last.exists():
        trainer.load(last)
        print(f"[reprise] pas {trainer.step}")
    else:
        print("[reprise] aucun last.pt : on part de zéro")
    seed_everything(seed + trainer.step)


def main(argv: Sequence[str] | None = None) -> None:
    """Lance (ou reprend) l'entraînement."""
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.max_steps is not None:
        cfg = replace(cfg, train=replace(cfg.train, max_steps=args.max_steps))
    seed_everything(cfg.data.seed)
    device = resolve_device(args.device)
    train_pairs, val_pairs = prepare_pairs(cfg)
    loader = build_loader(cfg, train_pairs, device)
    validator = build_validator(cfg, val_pairs, device)
    logger: MetricLogger = MlflowLogger("nightvision", cfg.name) if args.mlflow else ConsoleLogger()
    system = build_system(cfg.model)
    objective = DiffusionObjective(cfg.model.edge_loss_weight, cfg.model.exposure_loss_weight)
    trainer = Trainer(system, objective, cfg, logger, device)
    if args.resume:
        resume_if_possible(trainer, cfg.data.seed)
    with keep_awake(), StopSignal(parse_deadline(args.stop_at)) as stop:
        best = trainer.fit(loader, validator, stop)
    if trainer.interrupted:
        print(
            f"[arrêt] {stop.reason} : last.pt sauvegardé au pas {trainer.step}. "
            "Reprendre avec --resume."
        )
        raise SystemExit(EXIT_INTERRUPTED)
    print(f"[ok] checkpoint retenu : {best}")


if __name__ == "__main__":
    main()
