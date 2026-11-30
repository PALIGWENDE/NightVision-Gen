"""Planification de l'entraînement : heure limite, avancement et maintien hors veille."""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import torch

_ES_CONTINUOUS = 0x80000000
_ES_SYSTEM_REQUIRED = 0x00000001


def parse_deadline(text: str | None, now: datetime | None = None) -> datetime | None:
    """Convertit une heure limite en date absolue.

    Args:
        text: ``"HH:MM"`` (prochaine occurrence de cette heure) ou date ISO
            (``"2026-11-10T07:00"``). ``None`` ou chaîne vide : pas de limite.
        now: Instant de référence ; l'heure courante par défaut.

    Returns:
        L'heure limite absolue, ou ``None``.
    """
    if not text:
        return None
    if "T" in text or "-" in text:
        return datetime.fromisoformat(text)
    now = now or datetime.now()
    deadline = datetime.combine(now.date(), datetime.strptime(text, "%H:%M").time())
    return deadline if deadline > now else deadline + timedelta(days=1)


def completed_steps(checkpoint: Path) -> int:
    """Nombre de pas déjà effectués d'après ``last.pt`` (0 s'il n'existe pas encore).

    Args:
        checkpoint: Chemin du ``last.pt`` d'une expérience.

    Returns:
        Le pas enregistré dans le checkpoint.
    """
    if not checkpoint.exists():
        return 0
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    return int(payload["step"])


@contextmanager
def keep_awake() -> Iterator[None]:
    """Empêche la mise en veille automatique de Windows (inactivité) pendant le bloc.

    N'empêche ni la veille provoquée par la fermeture du capot, ni l'arrêt du PC. Sans effet hors
    de Windows.
    """
    if sys.platform != "win32":
        yield
        return
    kernel32 = ctypes.windll.kernel32
    kernel32.SetThreadExecutionState(_ES_CONTINUOUS | _ES_SYSTEM_REQUIRED)
    try:
        yield
    finally:
        kernel32.SetThreadExecutionState(_ES_CONTINUOUS)
