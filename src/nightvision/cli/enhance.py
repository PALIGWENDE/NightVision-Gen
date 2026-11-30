"""Restaure une image sombre avec un checkpoint entraîné.

Exemple :
    python -m nightvision.cli.enhance --checkpoint models/model_c/last.pt -i nuit.png -o out.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

from nightvision.enhancers.diffusion_enhancer import DiffusionEnhancer
from nightvision.evaluation.timing import timed
from nightvision.models.factory import load_checkpoint
from nightvision.utils.image import load_image, save_image
from nightvision.utils.seed import resolve_device


def main() -> None:
    """Restaure une image et affiche le temps d'inférence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("-i", "--input", type=Path, required=True)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = resolve_device(args.device)
    system, cfg = load_checkpoint(args.checkpoint, device)
    enhancer = DiffusionEnhancer(system, cfg.sampling, device, cfg.name)
    image = load_image(args.input).to(device)
    restored, seconds = timed(lambda: enhancer.enhance(image), device)
    save_image(restored, args.output)
    print(f"[ok] {args.output} ({seconds:.2f} s, DDIM {cfg.sampling.ddim_steps} pas)")


if __name__ == "__main__":
    main()
