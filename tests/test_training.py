import math
from dataclasses import replace

import pytest
import torch
import yaml
from torch.utils.data import DataLoader

from conftest import tiny_experiment
from nightvision.cli import train as train_cli
from nightvision.data.lol import PairedPatchDataset, discover_lol
from nightvision.losses import DiffusionObjective
from nightvision.models.factory import build_system, load_checkpoint
from nightvision.training.ema import ExponentialMovingAverage
from nightvision.training.interruption import EXIT_INTERRUPTED
from nightvision.training.trainer import Trainer
from nightvision.training.validation import Validator


class _RecordingLogger:
    def __init__(self):
        self.params, self.metrics = None, []

    def log_params(self, params):
        self.params = params

    def log_metrics(self, metrics, step):
        self.metrics.append((step, metrics))


@pytest.mark.parametrize("variant", ["A", "C"])
def test_fit_validate_and_checkpoint_roundtrip(tmp_path, lol_v2_tree, variant):
    cfg = tiny_experiment(tmp_path, variant)
    # validate only at the end, so best.pt holds the final EMA weights
    cfg = replace(cfg, train=replace(cfg.train, validate_every=100))
    pairs = discover_lol(lol_v2_tree, "v2", "train")
    loader = DataLoader(PairedPatchDataset(pairs, patch_size=16), batch_size=2)
    validator = Validator(
        discover_lol(lol_v2_tree, "v2", "test"), cfg.sampling, torch.device("cpu"), 2, 1
    )
    logger = _RecordingLogger()
    system = build_system(cfg.model)
    trainer = Trainer(
        system, DiffusionObjective(cfg.model.edge_loss_weight), cfg, logger, torch.device("cpu")
    )
    path = trainer.fit(loader, validator)

    assert path.name == "best.pt"
    assert trainer.checkpoint_path("last").exists()
    assert trainer.step == cfg.train.max_steps
    assert logger.params["model"]["variant"] == variant
    train_logs = [m for _, m in logger.metrics if "loss" in m]
    assert all(math.isfinite(m["loss"]) for m in train_logs)
    assert ("edge_loss" in train_logs[0]) == (variant == "C")
    assert any("val_psnr" in m for _, m in logger.metrics)

    reloaded, reloaded_cfg = load_checkpoint(path, torch.device("cpu"))
    assert reloaded_cfg == cfg
    ema_state = trainer.ema.state_dict()
    for name, tensor in reloaded.diffusion.state_dict().items():
        assert torch.equal(tensor, ema_state[name])


def test_resume_restores_step(tmp_path, lol_v2_tree):
    cfg = tiny_experiment(tmp_path, "A")
    loader = DataLoader(
        PairedPatchDataset(discover_lol(lol_v2_tree, "v2", "train"), patch_size=16),
        batch_size=2,
    )
    device = torch.device("cpu")
    first = Trainer(build_system(cfg.model), DiffusionObjective(), cfg, _RecordingLogger(), device)
    assert first.fit(loader).name == "last.pt"
    second = Trainer(build_system(cfg.model), DiffusionObjective(), cfg, _RecordingLogger(), device)
    second.load(second.checkpoint_path("last"))
    assert second.step == cfg.train.max_steps
    for a, b in zip(first.model.parameters(), second.model.parameters(), strict=True):
        assert torch.equal(a, b)


def test_best_checkpoint_keeps_best_validation_step(tmp_path, lol_v2_tree):
    cfg = tiny_experiment(tmp_path, "A")
    cfg = replace(cfg, train=replace(cfg.train, max_steps=3, validate_every=1))
    loader = DataLoader(
        PairedPatchDataset(discover_lol(lol_v2_tree, "v2", "train"), patch_size=16),
        batch_size=2,
    )
    scores = iter([20.0, 25.0, 22.0])  # best at step 2

    def fake_validator(system):
        return {"psnr": next(scores), "ssim": 0.5}

    trainer = Trainer(
        build_system(cfg.model), DiffusionObjective(), cfg, _RecordingLogger(), torch.device("cpu")
    )
    best = trainer.fit(loader, fake_validator)
    payload = torch.load(best, weights_only=False)
    assert payload["step"] == 2
    assert payload["best_val_psnr"] == 25.0
    assert "optimizer" not in payload  # best.pt is light (EMA + config)


def test_ema_moves_towards_model():
    model = torch.nn.Linear(2, 2)
    ema = ExponentialMovingAverage(model, decay=0.5)
    with torch.no_grad():
        model.weight.add_(1.0)
    before = ema.shadow.weight.clone()
    ema.update(model)
    assert torch.allclose(ema.shadow.weight, (before + model.weight) / 2)


def test_ema_invalid_decay():
    with pytest.raises(ValueError):
        ExponentialMovingAverage(torch.nn.Linear(1, 1), decay=1.0)


class _StopAfter:
    """Arrêt demandé dès que le Trainer a fait ``steps`` pas."""

    def __init__(self, trainer, steps):
        self.trainer, self.steps, self.acknowledged = trainer, steps, False

    @property
    def requested(self):
        return self.trainer.step >= self.steps

    def acknowledge(self):
        self.acknowledged = True


def _tiny_loader(lol_v2_tree):
    pairs = discover_lol(lol_v2_tree, "v2", "train")
    return DataLoader(PairedPatchDataset(pairs, patch_size=16), batch_size=2)


def test_stop_saves_last_and_skips_final_validation(tmp_path, lol_v2_tree):
    cfg = tiny_experiment(tmp_path, "A")
    cfg = replace(cfg, train=replace(cfg.train, max_steps=10, validate_every=100))
    trainer = Trainer(
        build_system(cfg.model), DiffusionObjective(), cfg, _RecordingLogger(), torch.device("cpu")
    )
    stop = _StopAfter(trainer, 2)
    calls = []
    path = trainer.fit(_tiny_loader(lol_v2_tree), lambda s: calls.append(1), stop)
    assert trainer.interrupted and stop.acknowledged
    assert path.name == "last.pt" and calls == []
    payload = torch.load(path, weights_only=False)
    assert payload["step"] == 2
    assert "scaler" in payload


def test_checkpoint_is_also_time_based(tmp_path):
    cfg = tiny_experiment(tmp_path, "A")
    cfg = replace(cfg, train=replace(cfg.train, checkpoint_every=10**6, checkpoint_minutes=0))
    trainer = Trainer(
        build_system(cfg.model), DiffusionObjective(), cfg, _RecordingLogger(), torch.device("cpu")
    )
    trainer.step = 1
    assert trainer._checkpoint_due()
    slow = replace(cfg, train=replace(cfg.train, checkpoint_minutes=60))
    trainer.config = slow
    trainer.save(trainer.checkpoint_path("last"))
    assert not trainer._checkpoint_due()


def _write_yaml_config(tmp_path, lol_v2_tree):
    raw = tiny_experiment(tmp_path, "A").to_dict()
    raw["model"] = {k: list(v) if isinstance(v, tuple) else v for k, v in raw["model"].items()}
    raw["data"].update(lol_root=str(lol_v2_tree), patch_size=16, val_fraction=0.0)
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_cli_train_stop_then_resume(tmp_path, lol_v2_tree, capsys):
    config = str(_write_yaml_config(tmp_path, lol_v2_tree))
    last = tmp_path / "models" / "tiny_a" / "last.pt"
    with pytest.raises(SystemExit) as exc:
        train_cli.main(["--config", config, "--device", "cpu", "--stop-at", "2000-01-01T00:00"])
    assert exc.value.code == EXIT_INTERRUPTED
    assert torch.load(last, weights_only=False)["step"] == 0
    train_cli.main(["--config", config, "--device", "cpu", "--resume"])
    assert torch.load(last, weights_only=False)["step"] == 2
    assert "[reprise] pas 0" in capsys.readouterr().out
