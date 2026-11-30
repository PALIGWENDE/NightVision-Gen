"""Tableaux comparatifs et d'ablation à partir des rapports JSON d'évaluation (livrable F13)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Column:
    """Colonne de tableau ; ``higher_is_better=None`` : pas de meilleure valeur à souligner."""

    key: str
    label: str
    higher_is_better: bool | None
    digits: int = 3


LOL_COLUMNS = (
    Column("psnr", "PSNR ↑", True, 2),
    Column("ssim", "SSIM ↑", True),
    Column("lpips", "LPIPS ↓", False),
    Column("clipped_fraction", "Saturation ↓", False),
    Column("hf_energy", "Énergie HF", None, 4),
    Column("seconds", "s/image ↓", False, 3),
)
EXDARK_COLUMNS = (
    Column("mAP@0.5", "mAP@0,5 ↑", True),
    Column("recall@0.5", "Rappel ↑", True),
    Column("niqe", "NIQE ↓", False, 2),
    Column("clipped_fraction", "Saturation ↓", False),
    Column("seconds", "s/image ↓", False, 3),
)


def load_reports(directory: str | Path) -> list[dict[str, Any]]:
    """Charge tous les rapports JSON d'un dossier, triés par nom de méthode."""
    reports = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(Path(directory).glob("*.json"))
    ]
    return sorted(reports, key=lambda r: r["method"])


def _best(values: list[float | None], higher_is_better: bool | None) -> float | None:
    """Renvoie la meilleure valeur d'une colonne, ou None."""
    present = [v for v in values if v is not None]
    if higher_is_better is None or not present:
        return None
    return max(present) if higher_is_better else min(present)


def _cell(value: float | None, column: Column, best: float | None) -> str:
    """Formate une cellule, en gras si c'est la meilleure valeur."""
    if value is None:
        return "–"
    text = f"{value:.{column.digits}f}"
    return f"**{text}**" if best is not None and value == best else text


def comparison_table(reports: Sequence[dict[str, Any]], columns: Sequence[Column]) -> str:
    """Construit un tableau Markdown (une ligne par méthode), meilleure valeur en gras."""
    header = "| Méthode | " + " | ".join(c.label for c in columns) + " |"
    separator = "|---" * (len(columns) + 1) + "|"
    values = [[r["summary"].get(c.key) for c in columns] for r in reports]
    bests = [_best([row[i] for row in values], c.higher_is_better) for i, c in enumerate(columns)]
    lines = [header, separator]
    for report, row in zip(reports, values, strict=True):
        cells = [_cell(v, c, b) for v, c, b in zip(row, columns, bests, strict=True)]
        lines.append(f"| {report['method']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def utility_table(reports: Sequence[dict[str, Any]], reference: str = "sombre") -> str:
    """Écart de mAP et de rappel par rapport à la détection sur l'image sombre d'origine."""
    base = next((r for r in reports if r["method"] == reference), None)
    if base is None:
        return f"_Pas de rapport « {reference} » : lancer `--method {reference} --dataset exdark`._"
    lines = ["| Méthode | Δ mAP@0,5 | Δ Rappel |", "|---|---|---|"]
    for report in reports:
        if report["method"] == reference:
            continue
        d_map = report["summary"]["mAP@0.5"] - base["summary"]["mAP@0.5"]
        d_rec = report["summary"]["recall@0.5"] - base["summary"]["recall@0.5"]
        lines.append(f"| {report['method']} | {d_map:+.3f} | {d_rec:+.3f} |")
    return "\n".join(lines)


def breakdown_table(reports: Sequence[dict[str, Any]], field: str) -> str:
    """Tableau de la mAP par groupe (``per_lighting``, ``per_scene``), une colonne par méthode."""
    with_field = [r for r in reports if field in r]
    if not with_field:
        return "_Pas de métadonnées ExDark (imageclasslist.txt)._"
    groups = sorted({g for r in with_field for g in r[field]})
    header = "| Groupe | n | " + " | ".join(r["method"] for r in with_field) + " |"
    lines = [header, "|---" * (len(with_field) + 2) + "|"]
    for group in groups:
        n = next(int(r[field][group]["n"]) for r in with_field if group in r[field])
        cells = [
            f"{r[field][group]['mAP@0.5']:.3f}" if group in r[field] else "–" for r in with_field
        ]
        lines.append(f"| {group} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def build_markdown(reports: Sequence[dict[str, Any]]) -> str:
    """Assemble le document de résultats complet."""
    lol = [r for r in reports if r["dataset"] == "LOL-test"]
    exdark = [r for r in reports if r["dataset"] == "ExDark-subset"]
    sections = [
        "# Résultats NightVision Gen",
        "## Qualité de restauration (LOL-v2 Real, 100 paires de test)",
        comparison_table(lol, LOL_COLUMNS) if lol else "_Aucun rapport LOL._",
        "## Utilité pour la détection (ExDark, sous-ensemble stratifié)",
        comparison_table(exdark, EXDARK_COLUMNS) if exdark else "_Aucun rapport ExDark._",
        "### Écart par rapport à l'image sombre",
        utility_table(exdark),
        "### mAP par type d'éclairage (analyse des échecs)",
        breakdown_table(exdark, "per_lighting"),
        "### mAP selon la scène (décalage de domaine LOL intérieur → ExDark)",
        breakdown_table(exdark, "per_scene"),
    ]
    return "\n\n".join(sections) + "\n"
