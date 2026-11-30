import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import torch
import yaml

from nightvision.cli import train_all
from nightvision.cli.train_all import Journal, Plan, build_command, run_all, run_child, train_one
from nightvision.training.interruption import EXIT_INTERRUPTED


def _write_config(tmp_path: Path, name: str, max_steps: int = 10) -> str:
    path = tmp_path / f"{name}.yaml"
    raw = {"name": name, "train": {"max_steps": max_steps, "output_dir": str(tmp_path / "models")}}
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return str(path)


def _last(tmp_path: Path, name: str) -> Path:
    return tmp_path / "models" / name / "last.pt"


def _save_step(path: Path, step: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": step}, path)


class _FakeRunner:
    """Simule nightvision.cli.train : chaque appel renvoie le code suivant de ``codes``."""

    def __init__(self, tmp_path: Path, codes: list[int], steps: int = 10):
        self.tmp_path, self.codes, self.steps, self.commands = tmp_path, codes, steps, []

    def __call__(self, command: list[str]) -> int:
        self.commands.append(command)
        code = self.codes.pop(0)
        if code == 0:
            name = Path(command[command.index("--config") + 1]).stem
            _save_step(_last(self.tmp_path, name), self.steps)
        return code


def test_build_command_passes_resume_and_options():
    plan = Plan(max_steps=300, deadline=datetime(2026, 11, 10, 7, 0), mlflow=True)
    command = build_command("configs/model_a.yaml", plan)
    assert command[:3] == [sys.executable, "-m", "nightvision.cli.train"]
    assert "--resume" in command
    assert command[command.index("--max-steps") + 1] == "300"
    assert command[command.index("--stop-at") + 1] == "2026-11-10T07:00"
    assert command[-1] == "--mlflow"


def test_run_all_trains_each_variant_in_order(tmp_path):
    configs = [_write_config(tmp_path, n) for n in ("model_a", "model_b")]
    runner = _FakeRunner(tmp_path, [0, 0])
    assert run_all(configs, Plan(), runner, Journal()) == 0
    assert [c[c.index("--config") + 1] for c in runner.commands] == configs


def test_finished_variant_is_skipped(tmp_path):
    config = _write_config(tmp_path, "model_a")
    _save_step(_last(tmp_path, "model_a"), 10)
    runner = _FakeRunner(tmp_path, [])
    assert train_one(config, Plan(), runner, Journal()) == 0
    assert runner.commands == []


def test_crash_is_retried_then_succeeds(tmp_path):
    config = _write_config(tmp_path, "model_a")
    runner = _FakeRunner(tmp_path, [1, 0])
    assert train_one(config, Plan(retries=2), runner, Journal()) == 0
    assert len(runner.commands) == 2


def test_gives_up_after_retries(tmp_path):
    config = _write_config(tmp_path, "model_a")
    runner = _FakeRunner(tmp_path, [1, 1])
    assert train_one(config, Plan(retries=1), runner, Journal()) == 1


def test_interruption_stops_the_sequence(tmp_path):
    configs = [_write_config(tmp_path, n) for n in ("model_a", "model_b")]
    runner = _FakeRunner(tmp_path, [EXIT_INTERRUPTED])
    assert run_all(configs, Plan(), runner, Journal()) == EXIT_INTERRUPTED
    assert len(runner.commands) == 1


def test_past_deadline_starts_nothing(tmp_path):
    configs = [_write_config(tmp_path, "model_a")]
    runner = _FakeRunner(tmp_path, [])
    plan = Plan(deadline=datetime.now() - timedelta(minutes=1))
    assert run_all(configs, plan, runner, Journal()) == EXIT_INTERRUPTED
    assert runner.commands == []


def test_journal_writes_to_file(tmp_path):
    log = tmp_path / "logs" / "train.log"
    journal = Journal(log)
    journal.line("bonjour")
    assert "bonjour" in log.read_text(encoding="utf-8")


def test_run_child_relays_output_and_exit_code(tmp_path):
    log = tmp_path / "child.log"
    code = run_child([sys.executable, "-c", "print('pas 1'); raise SystemExit(5)"], Journal(log))
    assert code == 5
    assert "pas 1" in log.read_text(encoding="utf-8")


def test_main_exits_with_run_all_code(tmp_path):
    config = _write_config(tmp_path, "model_a")
    _save_step(_last(tmp_path, "model_a"), 10)
    with pytest.raises(SystemExit) as exc:
        train_all.main(
            ["--configs", config, "--stop-at", "23:59", "--log", str(tmp_path / "l.log")]
        )
    assert exc.value.code == 0
