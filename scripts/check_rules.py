"""Vérifie automatiquement les règles du projet (voir docs/REGLES.md).

À lancer après chaque avancée : ``python scripts/check_rules.py``.
Le code de sortie vaut 1 si au moins une règle échoue.
Options : ``--fast`` saute pytest ; ``--fix`` applique ``ruff format`` et ``ruff check --fix``.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "nightvision"
COVERAGE_MIN = 70

REQUIRED_PATHS = [
    "src/nightvision",
    "tests",
    "configs",
    "data/raw",
    "data/processed",
    "models",
    "notebooks",
    "reports/figures",
    "docs/REGLES.md",
    "README.md",
    "pyproject.toml",
    "requirements.txt",
    ".gitignore",
    "Dockerfile",
    ".github/workflows/ci.yml",
    "sonar-project.properties",
]
PRETRAINED_PATTERNS = re.compile(
    r"from_pretrained|load_state_dict_from_url|pretrained\s*=\s*True|weights\s*=\s*\"?(DEFAULT|IMAGENET)"
)
SECRET_PATTERNS = re.compile(
    r"(api[_-]?key|secret|token|password)\s*=\s*['\"][A-Za-z0-9_\-]{12,}['\"]", re.IGNORECASE
)

EXDARK_USAGE = re.compile(
    r"data\.exdark|discover_exdark|stratified_subset|ExDarkSample|exdark_(images|annotations)"
)


@dataclass
class Result:
    """Résultat d'une règle."""

    rule: str
    passed: bool
    detail: str = ""


def _run(command: list[str]) -> tuple[int, str]:
    """Exécute une commande depuis la racine du projet."""
    proc = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _python_files(folder: Path) -> list[Path]:
    """Liste les fichiers Python d'un dossier."""
    return sorted(folder.rglob("*.py"))


def _grep(files: list[Path], pattern: re.Pattern[str]) -> list[str]:
    """Renvoie les lignes ``fichier:ligne`` qui correspondent au motif."""
    hits = []
    for path in files:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line):
                hits.append(f"{path.relative_to(ROOT)}:{number}")
    return hits


def check_structure() -> Result:
    """Q1 : arborescence de type cookiecutter-data-science."""
    missing = [p for p in REQUIRED_PATHS if not (ROOT / p).exists()]
    return Result("Q1 structure du projet", not missing, ", ".join(missing))


def check_pep8() -> Result:
    """Q2/Q3/Q4 : PEP 8, complexité ≤ 10 et docstrings (ruff check)."""
    code, out = _run([sys.executable, "-m", "ruff", "check", "src", "tests", "scripts"])
    return Result("Q2-Q4 PEP 8, complexité, docstrings", code == 0, "" if code == 0 else out)


def check_format() -> Result:
    """Q2 : formatage homogène (ruff format)."""
    code, out = _run([sys.executable, "-m", "ruff", "format", "--check", "src", "tests", "scripts"])
    return Result("Q2 formatage", code == 0, "" if code == 0 else out)


def check_tests() -> Result:
    """Q6 : tests unitaires réussis, couverture ≥ COVERAGE_MIN %."""
    code, out = _run(
        [
            sys.executable, "-m", "pytest",
            "--cov=nightvision", "--cov-report=term", "--cov-report=xml",
            f"--cov-fail-under={COVERAGE_MIN}",
        ]
    )  # fmt: skip
    total = re.search(r"TOTAL.*?(\d+)%", out)
    detail = f"couverture {total.group(1)} %" if total else ""
    return Result(
        f"Q6 tests + couverture ≥ {COVERAGE_MIN} %", code == 0, detail if code == 0 else out
    )


def check_no_notebook_in_src() -> Result:
    """Q7 : pas de notebook dans le code de production."""
    notebooks = [str(p.relative_to(ROOT)) for p in SRC.rglob("*.ipynb")]
    return Result("Q7 aucun notebook dans src/", not notebooks, ", ".join(notebooks))


def check_gitignore() -> Result:
    """Q10 : données et modèles exclus de Git."""
    text = (ROOT / ".gitignore").read_text(encoding="utf-8")
    missing = [entry for entry in ("data/raw/*", "models/*", ".env") if entry not in text]
    return Result("Q10 .gitignore (données, modèles, secrets)", not missing, ", ".join(missing))


def check_secrets() -> Result:
    """Q11 : pas de secret en clair."""
    hits = _grep(_python_files(ROOT / "src") + _python_files(ROOT / "scripts"), SECRET_PATTERNS)
    return Result("Q11 aucun secret en clair", not hits, ", ".join(hits))


def check_from_scratch() -> Result:
    """F1 : le générateur (models/, training/) ne charge aucun poids préentraîné."""
    files = _python_files(SRC / "models") + _python_files(SRC / "training")
    hits = _grep(files, PRETRAINED_PATTERNS)
    return Result("F1 DDPM entraîné depuis zéro", not hits, ", ".join(hits))


def check_exdark_not_in_training() -> Result:
    """F7 : ExDark n'apparaît ni dans l'entraînement ni dans la CLI d'entraînement."""
    files = [*_python_files(SRC / "training"), SRC / "cli" / "train.py"]
    hits = _grep(files, EXDARK_USAGE)
    return Result("F7 ExDark réservé à l'évaluation", not hits, ", ".join(hits))


def check_patch_size() -> Result:
    """F4 : toutes les configurations utilisent des patchs de 128 px."""
    bad = [
        p.name
        for p in sorted((ROOT / "configs").glob("*.yaml"))
        if not re.search(r"^\s*patch_size:\s*128\b", p.read_text(encoding="utf-8"), re.M)
    ]
    return Result("F4 patchs 128 px", not bad, ", ".join(bad))


def check_variants() -> Result:
    """F5 : les trois variantes A, B et C ont chacune une configuration."""
    found = {
        m.group(1)
        for p in (ROOT / "configs").glob("*.yaml")
        if (m := re.search(r"^\s*variant:\s*([ABC])\b", p.read_text(encoding="utf-8"), re.M))
    }
    missing = sorted({"A", "B", "C"} - found)
    return Result("F5 variantes A/B/C configurées", not missing, ", ".join(missing))


CHECKS: list[Callable[[], Result]] = [
    check_structure,
    check_pep8,
    check_format,
    check_no_notebook_in_src,
    check_gitignore,
    check_secrets,
    check_from_scratch,
    check_exdark_not_in_training,
    check_patch_size,
    check_variants,
    check_tests,
]


def main() -> int:
    """Lance toutes les vérifications et affiche le bilan."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast", action="store_true", help="sans pytest")
    parser.add_argument("--fix", action="store_true", help="corrige le style automatiquement")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)
    if args.fix:
        _run([sys.executable, "-m", "ruff", "format", "src", "tests", "scripts"])
        _run([sys.executable, "-m", "ruff", "check", "--fix", "src", "tests", "scripts"])
    checks = [c for c in CHECKS if not (args.fast and c is check_tests)]
    results = [check() for check in checks]
    for result in results:
        status = "OK  " if result.passed else "ÉCHEC"
        print(f"[{status}] {result.rule}" + (f" — {result.detail}" if result.detail else ""))
    failed = [r for r in results if not r.passed]
    print(f"\n{len(results) - len(failed)}/{len(results)} règles respectées")
    print("Règles à vérifier en revue humaine : F2, F6, F13, Q5, Q9, D3 (docs/REGLES.md)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
