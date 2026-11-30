import os
import subprocess
import sys
from pathlib import Path

import pytest

from nightvision.cli import evaluate_all
from nightvision.cli.evaluate_all import (
    POWER_LOST,
    Job,
    evaluate_one,
    gpu_ready,
    is_done,
    load_jobs,
    report_outdated,
    run_all,
    run_guarded,
    single_instance,
    wait_for_power,
)
from nightvision.cli.train_all import Journal


def _job(name: str = "LOL-test_x") -> Job:
    return Job(name, ("--method", "gamma", "--dataset", "lol"))


class _Runner:
    """Renvoie successivement les codes de ``codes`` et crée le JSON quand le code vaut 0."""

    def __init__(self, runs: Path, codes: list[int], name: str = "LOL-test_x"):
        self.runs, self.codes, self.name, self.calls = runs, codes, name, 0

    def __call__(self, command: list[str]) -> int:
        self.calls += 1
        code = self.codes.pop(0)
        if code == 0:
            (self.runs / f"{self.name}.json").write_text("{}", encoding="utf-8")
        return code


def test_project_jobs_file_is_valid():
    jobs = load_jobs(Path("configs/evaluation/finale.yaml"))
    assert jobs[0].name == "LOL-test_model_c_expo_ddim50"
    assert all("--dataset" in job.args for job in jobs)


def test_load_jobs_rejects_empty(tmp_path):
    path = tmp_path / "jobs.yaml"
    path.write_text("jobs: []\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_jobs(path)


def test_is_done_ignores_case(tmp_path):
    (tmp_path / "LOL-test_X.json").write_text("{}", encoding="utf-8")
    assert is_done(_job("lol-test_x"), tmp_path)
    assert not is_done(_job("autre"), tmp_path)


def test_power_cut_is_retried_without_counting_as_failure(tmp_path):
    runner = _Runner(tmp_path, [POWER_LOST, POWER_LOST, 0])
    assert evaluate_one(_job(), runner, Journal(), retries=0) == 0
    assert runner.calls == 3


def test_crashes_are_retried_then_given_up(tmp_path):
    runner = _Runner(tmp_path, [1, 1, 1])
    assert evaluate_one(_job(), runner, Journal(), retries=2) == 1
    assert runner.calls == 3


def test_run_all_skips_finished_jobs(tmp_path):
    (tmp_path / "LOL-test_x.json").write_text("{}", encoding="utf-8")
    runner = _Runner(tmp_path, [])
    assert run_all([_job()], tmp_path, runner, Journal(), lambda: True) == 0
    assert runner.calls == 0


def test_run_all_reports_failures(tmp_path):
    runner = _Runner(tmp_path, [1, 1, 1])
    assert run_all([_job()], tmp_path, runner, Journal(), lambda: True) == 1


def test_wait_for_power_polls_until_plugged(tmp_path):
    states = iter([False, False, True])
    journal = Journal(tmp_path / "log.txt")
    wait_for_power(lambda: next(states), journal, poll=0)
    assert "secteur revenu" in (tmp_path / "log.txt").read_text(encoding="utf-8")


def test_run_guarded_returns_exit_code(tmp_path):
    journal = Journal(tmp_path / "log.txt")
    command = [sys.executable, "-c", "print('bonjour'); raise SystemExit(3)"]
    assert run_guarded(command, journal, lambda: True, poll=5) == 3
    assert "bonjour" in (tmp_path / "log.txt").read_text(encoding="utf-8")


def test_run_guarded_stops_child_when_unplugged():
    command = [sys.executable, "-c", "import time; time.sleep(30)"]
    assert run_guarded(command, Journal(), lambda: False, poll=0.2) == POWER_LOST


def test_report_outdated(tmp_path):
    report = tmp_path / "RESULTATS.md"
    assert report_outdated(tmp_path, report)
    (tmp_path / "a.json").write_text("{}", encoding="utf-8")
    report.write_text("x", encoding="utf-8")
    assert not report_outdated(tmp_path, report)


def test_single_instance_blocks_second_process(tmp_path):
    lock = tmp_path / ".lock"
    with single_instance(lock) as first:
        assert first
        code = (
            "import sys; from pathlib import Path; "
            "from nightvision.cli.evaluate_all import single_instance\n"
            f"with single_instance(Path(r'{lock}')) as ok: sys.exit(0 if ok else 5)"
        )
        src = str(Path(evaluate_all.__file__).resolve().parents[2])
        env = {**os.environ, "PYTHONPATH": src}
        assert subprocess.call([sys.executable, "-c", code], env=env) == 5


def test_on_ac_power_returns_bool():
    assert isinstance(evaluate_all.on_ac_power(), bool)


def test_gpu_ready_refuses_without_gpu(tmp_path):
    journal = Journal(tmp_path / "log.txt")
    assert not gpu_ready([_job()], tmp_path, journal, check=lambda: False)
    assert "CUDA indisponible" in (tmp_path / "log.txt").read_text(encoding="utf-8")
    assert gpu_ready([_job()], tmp_path, journal, check=lambda: True)


def test_gpu_not_needed_when_everything_is_done(tmp_path):
    (tmp_path / "LOL-test_x.json").write_text("{}", encoding="utf-8")
    assert gpu_ready([_job()], tmp_path, Journal(), check=lambda: False)


def test_power_cut_waits_for_mains_before_relaunch(tmp_path):
    events = []
    runner = _Runner(tmp_path, [POWER_LOST, 0])

    def wait():
        events.append(f"attente avant l'appel {runner.calls + 1}")

    assert evaluate_one(_job(), runner, Journal(), before_attempt=wait) == 0
    assert events == ["attente avant l'appel 1", "attente avant l'appel 2"]


def test_run_all_waits_for_power_after_cut(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_all.time, "sleep", lambda _seconds: None)
    states = iter([True, False, False, True])
    runner = _Runner(tmp_path, [POWER_LOST, 0])
    journal = Journal(tmp_path / "log.txt")
    assert run_all([_job()], tmp_path, runner, journal, lambda: next(states, True)) == 0
    text = (tmp_path / "log.txt").read_text(encoding="utf-8")
    assert text.count("[début]") == 2
    assert "attente du secteur" in text
