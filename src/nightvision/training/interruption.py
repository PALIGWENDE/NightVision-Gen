"""Arrêt propre de l'entraînement : on sauvegarde ``last.pt`` avant de quitter.

Trois déclencheurs sont gérés : Ctrl+C (ou Ctrl+Pause), la fermeture de la fenêtre de console
sous Windows et une heure limite (``--stop-at``). La boucle d'entraînement consulte
:class:`StopSignal` après chaque pas, écrit ``last.pt``, puis s'arrête.

La mise en veille et la coupure de courant ne préviennent pas les programmes : elles sont couvertes
par la sauvegarde périodique (``checkpoint_minutes``) et par l'écriture atomique des checkpoints.
"""

from __future__ import annotations

import ctypes
import signal
import sys
import threading
from collections.abc import Callable
from datetime import datetime
from types import FrameType, TracebackType
from typing import Any

EXIT_INTERRUPTED = 3
"""Code de sortie d'un entraînement arrêté proprement, à reprendre plus tard avec ``--resume``."""

# CTRL_CLOSE_EVENT, CTRL_LOGOFF_EVENT, CTRL_SHUTDOWN_EVENT (API console de Windows)
_CONSOLE_CLOSE_EVENTS = (2, 5, 6)


def _available_signals(names: tuple[str, ...]) -> list[signal.Signals]:
    """Renvoie les signaux de ``names`` qui existent sur la plateforme."""
    return [getattr(signal, name) for name in names if hasattr(signal, name)]


def ignore_interrupts(_worker_id: int = 0) -> None:
    """Fait ignorer Ctrl+C aux processus du DataLoader (à passer en ``worker_init_fn``).

    Sous Windows, Ctrl+C est envoyé à tous les processus de la console. Sans cette précaution,
    les workers s'arrêteraient avant que le processus principal ait pu sauvegarder.

    Args:
        _worker_id: Numéro du worker, fourni par le DataLoader et inutilisé.
    """
    for sig in _available_signals(("SIGINT", "SIGBREAK")):
        signal.signal(sig, signal.SIG_IGN)


class StopSignal:
    """Drapeau d'arrêt levé par un signal, la fermeture de la console ou une heure limite.

    S'utilise comme gestionnaire de contexte : les gestionnaires de signaux sont installés à
    l'entrée et les précédents sont restaurés à la sortie.

    Args:
        deadline: Heure à partir de laquelle l'arrêt est demandé (``None`` : pas de limite).
        grace_seconds: Temps laissé à la sauvegarde quand Windows ferme la console (environ 5 s
            avant que le système ne termine le processus).
        clock: Horloge injectable, pour les tests.
    """

    def __init__(
        self,
        deadline: datetime | None = None,
        grace_seconds: float = 4.5,
        clock: Callable[[], datetime] = datetime.now,
    ) -> None:
        """Prépare le drapeau sans rien installer."""
        self.deadline = deadline
        self.grace_seconds = grace_seconds
        self.reason = ""
        self._clock = clock
        self._requested = threading.Event()
        self._saved = threading.Event()
        self._previous: dict[signal.Signals, Any] = {}
        self._console_handler: Any = None

    @property
    def requested(self) -> bool:
        """Indique si l'entraînement doit s'arrêter (signal reçu ou heure limite dépassée)."""
        if not self._requested.is_set() and self._deadline_passed():
            self.request(f"heure limite {self.deadline:%H:%M} atteinte")
        return self._requested.is_set()

    def _deadline_passed(self) -> bool:
        """Compare l'horloge à l'heure limite."""
        return self.deadline is not None and self._clock() >= self.deadline

    def request(self, reason: str = "arrêt demandé") -> None:
        """Demande l'arrêt ; seule la première raison est conservée."""
        if not self._requested.is_set():
            self.reason = reason
            self._requested.set()

    def acknowledge(self) -> None:
        """Signale que ``last.pt`` est écrit : la fermeture de la console peut se terminer."""
        self._saved.set()

    def install(self) -> StopSignal:
        """Installe les gestionnaires (Ctrl+C, Ctrl+Pause, SIGTERM, fermeture de console)."""
        for sig in _available_signals(("SIGINT", "SIGTERM", "SIGBREAK")):
            self._previous[sig] = signal.signal(sig, self._on_signal)
        if sys.platform == "win32":
            self._install_console_handler()
        return self

    def uninstall(self) -> None:
        """Restaure les gestionnaires précédents."""
        for sig, handler in self._previous.items():
            signal.signal(sig, handler)
        self._previous.clear()
        if self._console_handler is not None:
            ctypes.windll.kernel32.SetConsoleCtrlHandler(self._console_handler, False)
            self._console_handler = None

    def __enter__(self) -> StopSignal:
        """Installe les gestionnaires."""
        return self.install()

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Restaure les gestionnaires."""
        self.uninstall()

    def _on_signal(self, signum: int, _frame: FrameType | None) -> None:
        """Gestionnaire de signal : demande l'arrêt au lieu de lever KeyboardInterrupt."""
        self.request(f"signal {signal.Signals(signum).name} reçu")

    def _install_console_handler(self) -> None:
        """Intercepte la fermeture de la fenêtre, la déconnexion et l'arrêt de Windows."""
        handler_type = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_uint)
        self._console_handler = handler_type(self._on_console_event)
        ctypes.windll.kernel32.SetConsoleCtrlHandler(self._console_handler, True)

    def _on_console_event(self, event: int) -> bool:
        """Demande l'arrêt et attend la sauvegarde (Windows laisse environ 5 s).

        Args:
            event: Code de l'événement console Windows.

        Returns:
            ``True`` si l'événement est traité ici, ``False`` pour laisser Ctrl+C à Python.
        """
        if event not in _CONSOLE_CLOSE_EVENTS:
            return False
        self.request("fermeture de la console")
        self._saved.wait(self.grace_seconds)
        return True
