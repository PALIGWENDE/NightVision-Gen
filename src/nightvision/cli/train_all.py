"""Enchaîne l'entraînement de A, B puis C, avec reprise automatique.

On peut éteindre le PC ou le mettre en veille à tout moment : relancer la même commande reprend
chaque variante à son dernier ``last.pt``, et une variante terminée est sautée. Si l'entraînement
plante (par exemple au réveil de la veille), il est relancé depuis ``last.pt``.

Exemple : ``python -m nightvision.cli.train_all --max-steps 30000 --stop-at 07:00``
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

from nightvision.config import load_config
from nightvision.training.interruption import EXIT_INTERRUPTED
from nightvision.training.schedule import completed_steps, keep_awake, parse_deadline

DEFAULT_CONFIGS = ("configs/model_a.yaml", "configs/model_b.yaml", "configs/model_c.yaml")

Runner = Callable[[list[str]], int]


class Journal:
    """Affiche les messages et les recopie dans un fichier de journal (optionnel).

    Args:
        path: Fichier de journal, ou ``None`` pour la console seule.
    """

    def __init__(self, path: Path | None = None) -> None:
        """Crée le dossier du journal si besoin."""
        self.path = path
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, text: str) -> None:
        """Écrit ``text`` tel quel (sans ajouter de saut de ligne)."""
        print(text, end="", flush=True)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(text)

    def line(self, text: str) -> None:
        """Écrit une ligne horodatée."""
        self.write(f"{datetime.now():%Y-%m-%d %H:%M} {text}\n")


@dataclass(frozen=True)
class Plan:
    """Paramètres communs à toutes les variantes."""

    max_steps: int | None = None
    deadline: datetime | None = None
    retries: int = 3
    mlflow: bool = False


def build_command(config: str, plan: Plan) -> list[str]:
    """Commande ``nightvision.cli.train`` qui reprend ``config`` depuis son ``last.pt``."""
    command = [sys.executable, "-m", "nightvision.cli.train", "--config", config, "--resume"]
    if plan.max_steps is not None:
        command += ["--max-steps", str(plan.max_steps)]
    if plan.deadline is not None:
        command += ["--stop-at", plan.deadline.isoformat(timespec="minutes")]
    if plan.mlflow:
        command.append("--mlflow")
    return command


def run_child(command: list[str], journal: Journal) -> int:
    """Lance l'entraînement et recopie sa sortie dans le journal.

    Ctrl+C est laissé au processus enfant, qui sauvegarde avant de quitter : on continue donc
    à attendre sa fin au lieu de le tuer.
    """
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    while True:
        try:
            for line in process.stdout or ():
                journal.write(line)
            return process.wait()
        except KeyboardInterrupt:
            journal.line("[planning] Ctrl+C reçu : l'entraînement sauvegarde avant de s'arrêter")


def train_one(config_path: str, plan: Plan, runner: Runner, journal: Journal) -> int:
    """Entraîne une variante jusqu'au bout, avec des relances en cas d'arrêt anormal.

    Returns:
        0 si la variante est terminée, ``EXIT_INTERRUPTED`` si l'arrêt a été demandé,
        1 si toutes les tentatives ont échoué.
    """
    cfg = load_config(config_path)
    target = plan.max_steps or cfg.train.max_steps
    last = Path(cfg.train.output_dir) / cfg.name / "last.pt"
    for attempt in range(1, plan.retries + 2):
        done = completed_steps(last)
        if done >= target:
            journal.line(f"[{cfg.name}] terminé ({done}/{target} pas)")
            return 0
        journal.line(f"[{cfg.name}] départ au pas {done}/{target} (tentative {attempt})")
        code = runner(build_command(config_path, plan))
        if code in (0, EXIT_INTERRUPTED):
            return code
        journal.line(f"[{cfg.name}] arrêt anormal (code {code}) : relance depuis last.pt")
    journal.line(f"[{cfg.name}] échec après {plan.retries + 1} tentatives")
    return 1


def run_all(configs: Sequence[str], plan: Plan, runner: Runner, journal: Journal) -> int:
    """Entraîne les variantes dans l'ordre ; s'arrête à l'heure limite ou au premier échec."""
    for config_path in configs:
        if plan.deadline is not None and datetime.now() >= plan.deadline:
            journal.line("[planning] heure limite atteinte : reprise au prochain lancement")
            return EXIT_INTERRUPTED
        code = train_one(config_path, plan, runner, journal)
        if code != 0:
            return code
    journal.line("[planning] toutes les variantes sont entraînées")
    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Lit les arguments de la ligne de commande."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=list(DEFAULT_CONFIGS))
    parser.add_argument("--max-steps", type=int, default=None, help="surcharge max_steps")
    parser.add_argument("--stop-at", default=None, help="heure limite (HH:MM ou date ISO)")
    parser.add_argument("--retries", type=int, default=3, help="relances après un plantage")
    parser.add_argument("--log", type=Path, default=None, help="fichier de journal")
    parser.add_argument("--mlflow", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Enchaîne les entraînements et sort avec 0 (fini), 3 (à reprendre) ou 1 (échec)."""
    args = parse_args(argv)
    plan = Plan(args.max_steps, parse_deadline(args.stop_at), args.retries, args.mlflow)
    journal = Journal(args.log)
    if plan.deadline is not None:
        journal.line(f"[planning] arrêt prévu le {plan.deadline:%d/%m à %H:%M}")
    with keep_awake():
        code = run_all(args.configs, plan, partial(run_child, journal=journal), journal)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
