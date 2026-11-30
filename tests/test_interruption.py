import signal
from datetime import datetime, timedelta
from pathlib import Path

import torch

from nightvision.training.interruption import StopSignal, ignore_interrupts
from nightvision.training.schedule import completed_steps, keep_awake, parse_deadline


def test_request_keeps_first_reason():
    stop = StopSignal()
    assert not stop.requested
    stop.request("première")
    stop.request("seconde")
    assert stop.requested
    assert stop.reason == "première"


def test_deadline_triggers_stop():
    now = datetime(2026, 11, 9, 23, 0)
    clock = iter([now, now + timedelta(hours=9)])
    stop = StopSignal(deadline=datetime(2026, 11, 10, 7, 0), clock=lambda: next(clock))
    assert not stop.requested
    assert stop.requested
    assert "07:00" in stop.reason


def test_install_replaces_and_restores_sigint():
    before = signal.getsignal(signal.SIGINT)
    with StopSignal() as stop:
        handler = signal.getsignal(signal.SIGINT)
        assert handler != before
        handler(signal.SIGINT, None)  # simule Ctrl+C
        assert stop.requested
        assert "SIGINT" in stop.reason
    assert signal.getsignal(signal.SIGINT) == before


def test_console_close_waits_for_save():
    stop = StopSignal(grace_seconds=0.01)
    assert stop._on_console_event(0) is False  # Ctrl+C : laissé à Python
    assert not stop.requested
    stop.acknowledge()
    assert stop._on_console_event(2) is True  # fermeture de la fenêtre
    assert stop.reason == "fermeture de la console"


def test_ignore_interrupts_sets_sig_ign():
    before = signal.getsignal(signal.SIGINT)
    try:
        ignore_interrupts(0)
        assert signal.getsignal(signal.SIGINT) == signal.SIG_IGN
    finally:
        signal.signal(signal.SIGINT, before)


def test_parse_deadline_next_occurrence():
    evening = datetime(2026, 11, 9, 23, 0)
    assert parse_deadline("07:00", evening) == datetime(2026, 11, 10, 7, 0)
    night = datetime(2026, 11, 10, 2, 0)
    assert parse_deadline("07:00", night) == datetime(2026, 11, 10, 7, 0)
    assert parse_deadline("2026-11-10T07:00") == datetime(2026, 11, 10, 7, 0)
    assert parse_deadline(None) is None
    assert parse_deadline("") is None


def test_completed_steps(tmp_path: Path):
    checkpoint = tmp_path / "last.pt"
    assert completed_steps(checkpoint) == 0
    torch.save({"step": 1234}, checkpoint)
    assert completed_steps(checkpoint) == 1234


def test_keep_awake_is_a_context_manager():
    with keep_awake():
        pass
