"""Boucle d'entraînement du DDPM conditionnel."""

from __future__ import annotations

import time
from collections.abc import Iterable, Iterator
from pathlib import Path

import torch

from nightvision.config import ExperimentConfig
from nightvision.losses.diffusion_loss import DiffusionObjective
from nightvision.models.factory import DiffusionSystem
from nightvision.tracking import MetricLogger
from nightvision.training.ema import ExponentialMovingAverage
from nightvision.training.interruption import StopSignal
from nightvision.training.validation import Validator
from nightvision.utils.image import to_model_range


def _infinite(loader: Iterable[dict]) -> Iterator[dict]:
    """Parcourt le chargeur de données sans fin."""
    while True:
        yield from loader


class Trainer:
    """Entraîne le système de diffusion. Les données, la perte et le logger sont injectés."""

    def __init__(
        self,
        system: DiffusionSystem,
        objective: DiffusionObjective,
        config: ExperimentConfig,
        logger: MetricLogger,
        device: torch.device,
    ) -> None:
        """Prépare l'optimiseur, l'EMA et la précision mixte."""
        self.system = system
        self.objective = objective
        self.config = config
        self.logger = logger
        self.device = device
        self.model = system.diffusion.to(device)
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=config.train.learning_rate, weight_decay=0.0
        )
        self.ema = ExponentialMovingAverage(self.model, config.train.ema_decay)
        self.use_amp = config.train.mixed_precision and device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)
        self.step = 0
        self.best_val_psnr = float("-inf")
        self.interrupted = False
        self._last_save = time.monotonic()

    def train_step(self, batch: dict[str, torch.Tensor]) -> dict[str, float]:
        """Fait un pas d'optimisation sur un lot {'low', 'high'} dans [0, 1]."""
        self.model.train()
        low = batch["low"].to(self.device, non_blocking=True)
        target = to_model_range(batch["high"].to(self.device, non_blocking=True))
        cond = self.system.conditioner(low)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.use_amp):
            output = self.model.training_outputs(target, cond)
        losses = self.objective(output, target)
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(losses["loss"]).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.train.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.ema.update(self.model)
        self.step += 1
        return {name: value.item() for name, value in losses.items()}

    def fit(
        self,
        loader: Iterable[dict],
        validator: Validator | None = None,
        stop: StopSignal | None = None,
    ) -> Path:
        """Entraîne jusqu'à ``max_steps`` ; renvoie le chemin du meilleur checkpoint.

        ``last.pt`` (complet, pour reprendre) est écrasé tous les ``checkpoint_every`` pas **et**
        toutes les ``checkpoint_minutes`` minutes. ``best.pt`` (poids EMA seulement) est choisi sur
        la **validation**, jamais sur le test. Si ``stop`` est levé, on sauvegarde ``last.pt``,
        on met ``interrupted`` à vrai et on s'arrête sans validation finale.
        """
        cfg = self.config.train
        self.logger.log_params(self.config.to_dict())
        if not self._should_stop(stop):
            for batch in _infinite(loader):
                self._after_step(self.train_step(batch), validator)
                if self._should_stop(stop):
                    break
        self.save(self.checkpoint_path("last"))
        if self.interrupted and stop is not None:
            stop.acknowledge()
            return self.checkpoint_path("last")
        if validator is not None and self.step % cfg.validate_every != 0:
            self._validate(validator)
        best = self.checkpoint_path("best")
        return best if best.exists() else self.checkpoint_path("last")

    def _should_stop(self, stop: StopSignal | None) -> bool:
        """Vrai si ``max_steps`` est atteint ou si l'arrêt est demandé (``interrupted``)."""
        if self.step >= self.config.train.max_steps:
            return True
        if stop is not None and stop.requested:
            self.interrupted = True
            return True
        return False

    def _after_step(self, metrics: dict[str, float], validator: Validator | None) -> None:
        """Journalise, sauvegarde et valide selon les fréquences configurées."""
        cfg = self.config.train
        if self.step % cfg.log_every == 0:
            self.logger.log_metrics(metrics, self.step)
        if self._checkpoint_due():
            self.save(self.checkpoint_path("last"))
        if validator is not None and self.step % cfg.validate_every == 0:
            self._validate(validator)

    def _checkpoint_due(self) -> bool:
        """Vrai tous les ``checkpoint_every`` pas ou après ``checkpoint_minutes`` minutes."""
        cfg = self.config.train
        minutes = (time.monotonic() - self._last_save) / 60
        return self.step % cfg.checkpoint_every == 0 or minutes >= cfg.checkpoint_minutes

    def _validate(self, validator: Validator) -> None:
        """Évalue les poids EMA sur la validation et garde le meilleur checkpoint (PSNR)."""
        scores = validator(DiffusionSystem(self.ema.shadow, self.system.conditioner))
        self.logger.log_metrics({f"val_{k}": v for k, v in scores.items()}, self.step)
        if scores["psnr"] > self.best_val_psnr:
            self.best_val_psnr = scores["psnr"]
            self.save(self.checkpoint_path("best"), full=False)

    def load(self, path: Path) -> None:
        """Reprend un entraînement à partir d'un ``last.pt``."""
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(payload["model"])
        self.ema.shadow.load_state_dict(payload["ema"])
        self.optimizer.load_state_dict(payload["optimizer"])
        if payload.get("scaler"):
            self.scaler.load_state_dict(payload["scaler"])
        self.step = payload["step"]
        self.best_val_psnr = payload.get("best_val_psnr", float("-inf"))

    def checkpoint_path(self, tag: str) -> Path:
        """Construit le chemin ``models/<expérience>/<tag>.pt``."""
        return Path(self.config.train.output_dir) / self.config.name / f"{tag}.pt"

    def save(self, path: Path, full: bool = True) -> None:
        """Sauvegarde l'EMA et la configuration (règle D2) ; ``full`` ajoute de quoi reprendre."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "step": self.step,
            "config": self.config.to_dict(),
            "ema": self.ema.state_dict(),
            "best_val_psnr": self.best_val_psnr,
        }
        if full:
            payload["model"] = self.model.state_dict()
            payload["optimizer"] = self.optimizer.state_dict()
            payload["scaler"] = self.scaler.state_dict()
        tmp = path.with_suffix(".tmp")
        torch.save(payload, tmp)
        tmp.replace(path)
        if full:
            self._last_save = time.monotonic()
