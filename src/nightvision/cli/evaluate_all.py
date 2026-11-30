"""Enchaîne l'évaluation finale (test LOL puis ExDark), avec reprise automatique.

La liste des évaluations est lue dans un YAML (``configs/evaluation/finale.yaml``). Une
évaluation est terminée quand son rapport ``reports/runs/<nom>.json`` existe : elle est alors
sautée. On peut donc couper le PC à tout moment, relancer la même commande reprend à la
première évaluation non faite.

Sur batterie, le GPU est bridé et la mise en veille fait planter CUDA : l'évaluation en cours
est arrêtée dès que le chargeur est débranché, puis relancée dès qu'il est rebranché.

Exemple : ``python -m nightvision.cli.evaluate_all --log reports/logs/evaluation_finale.log``
"""

from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import IO

import yaml

from nightvision.cli.train_all import Journal
from nightvision.training.schedule import keep_awake

DEFAULT_JOBS = Path("configs/evaluation/finale.yaml")
POWER_LOST = -100
EXIT_LOCKED = 4
EXIT_NO_GPU = 5

PowerCheck = Callable[[], bool]
Runner = Callable[[list[str]], int]


@dataclass(frozen=True)
class Job:
    """Une évaluation : nom de son rapport JSON et arguments de ``nightvision.cli.evaluate``."""

    name: str
    args: tuple[str, ...]


def load_jobs(path: Path) -> list[Job]:
    """Lit la liste des évaluations (clé ``jobs`` : ``name`` et ``args``)."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    jobs = [Job(str(item["name"]), tuple(str(a) for a in item["args"])) for item in raw["jobs"]]
    if not jobs:
        raise ValueError(f"aucune évaluation dans {path}")
    return jobs


def is_done(job: Job, runs: Path) -> bool:
    """Vrai si le rapport de l'évaluation existe déjà (comparaison insensible à la casse)."""
    target = job.name.lower()
    return any(path.stem.lower() == target for path in runs.glob("*.json"))


def on_ac_power() -> bool:
    """Vrai si le PC est sur secteur (toujours vrai hors de Windows ou sans batterie)."""
    if sys.platform != "win32":
        return True

    class _PowerStatus(ctypes.Structure):
        _fields_ = [
            ("ac_line", ctypes.c_ubyte),
            ("battery_flag", ctypes.c_ubyte),
            ("battery_percent", ctypes.c_ubyte),
            ("reserved", ctypes.c_ubyte),
            ("life_time", ctypes.c_ulong),
            ("full_life_time", ctypes.c_ulong),
        ]

    status = _PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):
        return True
    return status.ac_line != 0


def wait_for_power(power: PowerCheck, journal: Journal, poll: float = 30.0) -> None:
    """Attend le retour du secteur en vérifiant toutes les ``poll`` secondes."""
    if power():
        return
    journal.line("[alimentation] sur batterie : attente du secteur")
    while not power():
        time.sleep(poll)
    journal.line("[alimentation] secteur revenu : reprise")


def run_guarded(command: list[str], journal: Journal, power: PowerCheck, poll: float = 30.0) -> int:
    """Lance la commande ; l'arrête et renvoie ``POWER_LOST`` si le secteur est coupé."""
    with journal_file(journal) as output:
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT, env=env)
        while True:
            try:
                return process.wait(timeout=poll)
            except subprocess.TimeoutExpired:
                if not power():
                    process.terminate()
                    process.wait()
                    return POWER_LOST


@contextmanager
def journal_file(journal: Journal) -> Iterator[IO[str] | None]:
    """Fichier du journal ouvert en ajout (``None`` : sortie dans la console)."""
    if journal.path is None:
        yield None
        return
    with journal.path.open("a", encoding="utf-8") as handle:
        yield handle


def evaluate_one(
    job: Job,
    runner: Runner,
    journal: Journal,
    retries: int = 2,
    before_attempt: Callable[[], None] = lambda: None,
) -> int:
    """Lance une évaluation jusqu'au succès ; une coupure de courant ne compte pas comme échec.

    ``before_attempt`` est appelé avant chaque tentative : il attend le retour du secteur, ce qui
    évite de relancer en boucle sur batterie après une coupure.
    """
    command = [sys.executable, "-m", "nightvision.cli.evaluate", *job.args]
    failures = 0
    while failures <= retries:
        before_attempt()
        journal.line(f"[début] {job.name}")
        start = time.monotonic()
        code = runner(command)
        minutes = (time.monotonic() - start) / 60
        if code == 0:
            journal.line(f"[fin] {job.name} en {minutes:.0f} min")
            return 0
        if code == POWER_LOST:
            journal.line(f"[coupure] {job.name} arrêté (secteur débranché) : relance au retour")
            continue
        failures += 1
        journal.line(f"[erreur] {job.name} code {code} (échec {failures}/{retries + 1})")
    return 1


def run_all(
    jobs: Sequence[Job], runs: Path, runner: Runner, journal: Journal, power: PowerCheck
) -> int:
    """Enchaîne les évaluations non faites ; renvoie 0 si toutes ont réussi, 1 sinon."""
    failed = []
    for job in jobs:
        if is_done(job, runs):
            journal.line(f"[déjà fait] {job.name}")
            continue
        wait = partial(wait_for_power, power, journal)
        if evaluate_one(job, runner, journal, before_attempt=wait) != 0:
            failed.append(job.name)
    if failed:
        journal.line(f"[bilan] échecs : {', '.join(failed)}")
        return 1
    journal.line("[bilan] toutes les évaluations sont faites")
    return 0


def report_outdated(runs: Path, report: Path) -> bool:
    """Vrai si le rapport manque ou est plus ancien que le dernier résultat JSON."""
    newest = max((path.stat().st_mtime for path in runs.glob("*.json")), default=0.0)
    return not report.exists() or report.stat().st_mtime < newest


@contextmanager
def single_instance(lock: Path) -> Iterator[bool]:
    """Verrou exclusif sur ``lock`` : renvoie faux si une autre instance tourne déjà."""
    lock.parent.mkdir(parents=True, exist_ok=True)
    handle = lock.open("a+")
    try:
        acquired = _try_lock(handle)
        yield acquired
    finally:
        handle.close()


def _try_lock(handle: IO[str]) -> bool:
    """Pose un verrou non bloquant (libéré automatiquement à la fin du processus)."""
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def gpu_available() -> bool:
    """Vrai si un GPU CUDA est utilisable par PyTorch."""
    import torch

    return torch.cuda.is_available()


def gpu_ready(
    jobs: Sequence[Job], runs: Path, journal: Journal, check: Callable[[], bool] = gpu_available
) -> bool:
    """Vrai si l'on peut lancer les évaluations restantes (GPU présent, ou plus rien à faire).

    Sans GPU, l'évaluation basculerait sur le processeur : plus de 20 fois plus lente, et des
    temps d'inférence faux dans le rapport. On refuse donc de démarrer.
    """
    if all(is_done(job, runs) for job in jobs) or check():
        return True
    journal.line(
        "[GPU] CUDA indisponible (pilote NVIDIA ?) : rien n'est lancé, nouvel essai plus tard"
    )
    return False


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Lit les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, default=DEFAULT_JOBS, help="liste des évaluations")
    parser.add_argument("--runs", type=Path, default=Path("reports/runs"))
    parser.add_argument("--log", type=Path, default=None, help="fichier de journal")
    parser.add_argument("--report", type=Path, default=Path("reports/RESULTATS.md"))
    parser.add_argument("--allow-cpu", action="store_true", help="autorise l'évaluation sans GPU")
    parser.add_argument("--no-report", action="store_true", help="ne pas régénérer RESULTATS.md")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Enchaîne les évaluations, puis régénère le rapport si tout est fait."""
    args = parse_args(argv)
    journal = Journal(args.log)
    with single_instance(args.runs / ".evaluation.lock") as acquired:
        if not acquired:
            print("évaluation déjà en cours dans un autre processus : rien à faire")
            raise SystemExit(EXIT_LOCKED)
        jobs = load_jobs(args.jobs)
        if not args.allow_cpu and not gpu_ready(jobs, args.runs, journal):
            raise SystemExit(EXIT_NO_GPU)
        with keep_awake():
            code = run_all(jobs, args.runs, _runner(journal), journal, on_ac_power)
        if code == 0 and not args.no_report and report_outdated(args.runs, args.report):
            report = ["--runs", str(args.runs), "--output", str(args.report)]
            subprocess.call([sys.executable, "-m", "nightvision.cli.report", *report])
            journal.line(f"[rapport] {args.report} régénéré")
    raise SystemExit(code)


def _runner(journal: Journal) -> Runner:
    """Exécuteur réel : sous-processus surveillé par l'état de l'alimentation."""
    return lambda command: run_guarded(command, journal, on_ac_power)


if __name__ == "__main__":
    main()
