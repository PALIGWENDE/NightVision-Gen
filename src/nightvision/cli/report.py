"""Génère reports/RESULTATS.md à partir des rapports JSON de reports/runs/.

Exemple : ``python -m nightvision.cli.report``
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nightvision.reporting import build_markdown, load_reports


def main() -> None:
    """Écrit le tableau de résultats Markdown."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("reports/runs"))
    parser.add_argument("--output", type=Path, default=Path("reports/RESULTATS.md"))
    args = parser.parse_args()
    reports = load_reports(args.runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_markdown(reports), encoding="utf-8")
    print(f"[ok] {len(reports)} rapports → {args.output}")


if __name__ == "__main__":
    main()
