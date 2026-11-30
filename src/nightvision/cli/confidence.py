"""Intervalles de confiance à 95 % par scène sur le test LOL (bootstrap sur les 43 scènes).

Lit les rapports ``reports/runs/LOL-test_*.json`` et écrit ``reports/INTERVALLES.md`` :
- la moyenne et l'intervalle de chaque métrique, pour chaque méthode ;
- l'écart de chaque méthode avec le modèle retenu, et s'il est significatif.

Exemple : ``python -m nightvision.cli.confidence --reference model_c_expo_ddim50``
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from nightvision.config import load_config
from nightvision.data.lol import load_lol_pairs
from nightvision.data.splits import scene_groups
from nightvision.evaluation.bootstrap import Interval, paired_difference, scene_bootstrap

METRICS = ("psnr", "ssim", "lpips")
Scores = dict[str, dict[str, float]]


def load_scores(runs: Path, prefix: str = "LOL-test_") -> dict[str, Scores]:
    """Valeurs par image de chaque méthode : ``{méthode: {métrique: {image: valeur}}}``."""
    out = {}
    for path in sorted(runs.glob(f"{prefix}*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))["per_image"]
        method = path.stem.removeprefix(prefix)
        out[method] = {m: {r["image"]: r[m] for r in rows if m in r} for m in METRICS}
    return out


def _fmt(interval: Interval, digits: int) -> str:
    """Formate « moyenne [basse ; haute] » avec une virgule décimale."""
    text = f"{interval.mean:.{digits}f} [{interval.low:.{digits}f} ; {interval.high:.{digits}f}]"
    return text.replace(".", ",")


def intervals_table(scores: dict[str, Scores], scenes: dict[str, int]) -> str:
    """Tableau Markdown des moyennes et intervalles à 95 % par méthode."""
    lines = ["| Méthode | PSNR | SSIM | LPIPS |", "|---|---|---|---|"]
    for method, values in scores.items():
        cells = [
            _fmt(scene_bootstrap(values[m], scenes), 2 if m == "psnr" else 3) if values[m] else "–"
            for m in METRICS
        ]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def differences_table(scores: dict[str, Scores], scenes: dict[str, int], reference: str) -> str:
    """Écart « référence − méthode » ; un astérisque marque un écart significatif (0 exclu)."""
    lines = [
        f"| {reference} − méthode | PSNR | SSIM | LPIPS |",
        "|---|---|---|---|",
    ]
    for method, values in scores.items():
        if method == reference:
            continue
        cells = []
        for m in METRICS:
            if not values[m] or not scores[reference][m]:
                cells.append("–")
                continue
            diff = paired_difference(scores[reference][m], values[m], scenes)
            significant = diff.low > 0 or diff.high < 0
            cells.append(_fmt(diff, 2 if m == "psnr" else 3) + (" *" if significant else ""))
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    """Calcule les scènes du test, puis écrit les deux tableaux."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/model_c_expo.yaml"))
    parser.add_argument("--runs", type=Path, default=Path("reports/runs"))
    parser.add_argument("--reference", default="model_c_expo_ddim50")
    parser.add_argument("--output", type=Path, default=Path("reports/INTERVALLES.md"))
    args = parser.parse_args()
    pairs = load_lol_pairs(load_config(args.config).data, "test")
    scenes = {p.low.name: g for p, g in zip(pairs, scene_groups(pairs), strict=True)}
    scores = load_scores(args.runs)
    text = (
        f"# Test LOL : intervalles de confiance à 95 % ({len(set(scenes.values()))} scènes, "
        f"{len(scenes)} images, bootstrap par scène)\n\n"
        f"{intervals_table(scores, scenes)}\n\n"
        f"## Écart avec le modèle retenu (* : significatif, 0 hors de l'intervalle)\n\n"
        f"{differences_table(scores, scenes, args.reference)}\n"
    )
    args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
