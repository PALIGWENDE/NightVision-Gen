<div align="center">

# NightVision Gen

**Low-light image enhancement with a Retinex-guided conditional diffusion model, trained from scratch**

[![CI](https://github.com/PALIGWENDE/NightVision-Gen/actions/workflows/ci.yml/badge.svg)](https://github.com/PALIGWENDE/NightVision-Gen/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PALIGWENDE/NightVision-Gen/blob/main/notebooks/NightVisionGen.ipynb)
[![Release](https://img.shields.io/github/v/release/PALIGWENDE/NightVision-Gen)](https://github.com/PALIGWENDE/NightVision-Gen/releases/tag/v1.0)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Mouad AMALIK · Steven Hassane KABRE · Soufiane SADDOUN · Hamza ATMANI

[Paper](reports/latex/main.tex) · [Notebook](notebooks/NightVisionGen.ipynb) · [Weights & outputs](https://github.com/PALIGWENDE/NightVision-Gen/releases/tag/v1.0) · [Version française](README.fr.md)

![Dark input, gamma, CLAHE, our model and ground truth on a LOL-v2 test image](reports/latex/figures/methods_test.png)

</div>

## Overview

Night photos are dark, noisy and colour-shifted. NightVision Gen restores them with a **conditional
DDPM** that is guided by a **Retinex illumination map**, and asks two separate questions:

1. **Fidelity**: does the restored image match the real well-lit photo? (LOL-v2 Real, PSNR / SSIM / LPIPS)
2. **Utility**: does a frozen object detector work better on the restored image? (ExDark, mAP@0.5)

Key points:

- The diffusion model is the generator and is **trained from scratch** (13.6 M parameters, no pretrained weights).
- The illumination map `L = Gσ * max(R, G, B)` is **learning-free** and only **guides** the model.
- All choices were made on a **scene-level validation split** taken from LOL train; the LOL test set was measured once.
- ExDark is used **for evaluation only**.

## Results

**LOL-v2 Real test** (100 pairs, 43 scenes, 95 % scene-level bootstrap intervals in [reports/INTERVALLES.md](reports/INTERVALLES.md)):

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | s / image |
|---|---|---|---|---|
| Dark input | 9.72 | 0.199 | 0.519 | – |
| Gamma 0.4 | **18.75** | 0.658 | 0.319 | 0.002 |
| CLAHE | 11.54 | 0.423 | 0.424 | 0.010 |
| A · dark image only | 16.26 | 0.768 | 0.247 | 5.9 |
| B · + illumination map | 16.86 | 0.534 | 0.329 | 5.2 |
| C · + edge loss | 16.03 | 0.781 | 0.247 | 5.1 |
| **C + exposure loss (selected)** | 17.01 | 0.784 | **0.236** | 5.3 |
| C + exposure, mean of 4 samples | 17.54 | **0.815** | 0.258 | 26.0 |

Against gamma, the selected model is significantly better in SSIM (+0.126 [0.077; 0.172]) and LPIPS
(−0.082 [−0.130; −0.030]); gamma's PSNR lead (−1.75 dB [−3.84; 0.30]) is not significant.

**ExDark** (1,000 class-stratified images, frozen COCO Faster R-CNN):

| | Dark input | Gamma | CLAHE | A | B | C | C + exposure |
|---|---|---|---|---|---|---|---|
| mAP@0.5 ↑ | 0.627 | 0.570 | **0.628** | 0.382 | 0.391 | 0.432 | 0.408 |
| Recall ↑ | 0.804 | 0.760 | **0.809** | 0.566 | 0.580 | 0.629 | 0.604 |

**Negative result:** the diffusion outputs lower detection accuracy. The detector is already robust to
darkness, and a model trained on indoor LOL scenes shifts the colours of outdoor ExDark scenes (domain
shift). The ablation still holds on ExDark (A < B < C). Per-lighting and indoor/outdoor breakdowns
are in [reports/RESULTATS.md](reports/RESULTATS.md).

## Method

```mermaid
flowchart LR
    Y[Dark image y] --> CAT
    Y --> L[Illumination map<br/>L = blur max R,G,B]
    L --> CAT[Concatenate<br/>6 or 7 channels]
    X[Noisy image x_t] --> CAT
    CAT --> U[Conditional U-Net<br/>64-128-128-256, attention<br/>13.6 M params]
    T[Step t] --> U
    U --> E[Predicted noise ε̂]
    E --> D[DDIM, 50 steps]
    D --> O[Restored image]
    O --> F[Frozen Faster R-CNN<br/>mAP on ExDark]
```

| Variant | Condition | Training loss | Config |
|---|---|---|---|
| **A** | dark image | MSE on ε | [model_a.yaml](configs/model_a.yaml) |
| **B** | dark image ⊕ illumination map | MSE on ε | [model_b.yaml](configs/model_b.yaml) |
| **C** | as B | + 0.1 · ᾱ_t · ‖Sobel(x̂₀) − Sobel(x₀)‖₁ | [model_c.yaml](configs/model_c.yaml) |
| **C + exposure** | as B | + exposure loss (16 px block means of x̂₀) | [model_c_expo.yaml](configs/model_c_expo.yaml) |

Auxiliary losses act on the predicted clean image x̂₀ and are weighted by ᾱ_t, so they only count at
low noise levels. Training uses 128 px patches, batch 16, AdamW 2e-4, EMA 0.999 and mixed precision
on one RTX 3070 Laptop (8 GB), about 2 h 30 per model.

## Deliverables

| Requested deliverable | Where |
|---|---|
| Source code | [src/nightvision/](src/nightvision/), [configs/](configs/), [tests/](tests/) |
| Before / after dataset | [Release v1.0](https://github.com/PALIGWENDE/NightVision-Gen/releases/tag/v1.0) (all LOL test outputs, per-image metrics) · [reports/figures/](reports/figures/) |
| Notebook | [notebooks/NightVisionGen.ipynb](notebooks/NightVisionGen.ipynb) · [Open in Colab](https://colab.research.google.com/github/PALIGWENDE/NightVision-Gen/blob/main/notebooks/NightVisionGen.ipynb) |
| IEEE paper (English) | [reports/latex/main.tex](reports/latex/main.tex) with figures in [reports/latex/figures/](reports/latex/figures/) |
| Models A / B / C | [Release v1.0](https://github.com/PALIGWENDE/NightVision-Gen/releases/tag/v1.0) (6 checkpoints) |
| Before / after with detections | [reports/latex/figures/](reports/latex/figures/) (`exdark_detections_*.jpg`) |
| Comparison tables, ablation | [reports/RESULTATS.md](reports/RESULTATS.md), [reports/INTERVALLES.md](reports/INTERVALLES.md) |
| Leakage control | [docs/DONNEES.md](docs/DONNEES.md) and [src/nightvision/data/splits.py](src/nightvision/data/splits.py) |
| Failure analysis, applied utility | Paper, sections Results and Discussion; mAP per lighting type in [reports/RESULTATS.md](reports/RESULTATS.md) |

## Quick start

The fastest way to reproduce the numbers is the [Colab notebook](https://colab.research.google.com/github/PALIGWENDE/NightVision-Gen/blob/main/notebooks/NightVisionGen.ipynb):
it downloads LOL-v2, re-runs the leakage check, fetches the weights and outputs from the release,
recomputes PSNR / SSIM / LPIPS and the confidence intervals, and runs the final model live.

Local installation:

```bash
git clone https://github.com/PALIGWENDE/NightVision-Gen.git
cd NightVision-Gen
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-dev.txt
pip install -e .
```

Enhance one image with the released model:

```bash
curl -L -o models/model_c_expo_best.pt https://github.com/PALIGWENDE/NightVision-Gen/releases/download/v1.0/model_c_expo_best.pt
python -m nightvision.cli.enhance --checkpoint models/model_c_expo_best.pt -i night.png -o restored.png
```

## Data

```bash
pip install huggingface_hub gdown
python scripts/download_data.py            # LOL-v2 Real and ExDark into data/raw/
```

| Dataset | Use | Notes |
|---|---|---|
| [LOL-v2 Real](https://huggingface.co/datasets/okhater/lolv2-real) | training, validation, fidelity test | 689 train / 100 test pairs; validation = 70 images taken **by scene** from train |
| [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) | detection evaluation only | 1,000 images stratified over 12 classes mapped to COCO; academic, non-commercial use |

LOL-v2 photographs each scene up to 12 times: a random image-level split put 26 near-duplicate scenes
on both sides. The split is therefore done by scene and checked automatically before every training
run ([docs/DONNEES.md](docs/DONNEES.md)).

## Training and evaluation

```bash
# Train (LOL train only; leakage is checked first)
python -m nightvision.cli.train --config configs/model_c_expo.yaml

# Fidelity on LOL test
python -m nightvision.cli.evaluate --checkpoint models/model_c_expo/last.pt --dataset lol
python -m nightvision.cli.evaluate --method gamma --dataset lol

# Detection utility on ExDark
python -m nightvision.cli.evaluate --checkpoint models/model_c_expo/last.pt --dataset exdark
python -m nightvision.cli.evaluate --method sombre --dataset exdark      # dark-input baseline

# Tables and confidence intervals
python -m nightvision.cli.report
python -m nightvision.cli.confidence
```

Training and evaluation resume after interruptions (atomic checkpoints every 10 minutes); see
[docs/ENTRAINEMENT.md](docs/ENTRAINEMENT.md) for overnight scheduling on Windows.

## Repository structure

```
configs/             experiment configurations (A, B, C and their exposure versions)
docs/                data sheet, project rules, training guide
notebooks/           reproducibility notebook
reports/             result tables, figures, IEEE paper (LaTeX)
scripts/             data download, rule checker, Windows scheduling
src/nightvision/
  data/              LOL pairs and 128 px patches, ExDark (COCO mapping), scene-level split
  illumination/      learning-free Retinex estimator (smoothed max RGB)
  models/            conditional U-Net, DDPM / DDIM, conditioning
  losses/            noise MSE, edge loss, exposure loss
  enhancers/         common Enhancer interface: dark, gamma, CLAHE, diffusion
  evaluation/        PSNR, SSIM, LPIPS, NIQE, mAP / recall, bootstrap, timing
  training/          trainer, EMA, interruption handling
  cli/               train, evaluate, enhance, report, confidence
tests/               pytest suite
```

## Code quality

`python scripts/check_rules.py` runs every automatic check: ruff (PEP 8, complexity ≤ 10,
docstrings), formatting, tests with coverage ≥ 70 % (currently 96 %), no secrets, no pretrained
weights, ExDark kept out of training, 128 px patches. The same script runs in CI on every push.
Code comments and docstrings are written in French.

## Limitations

- **Domain shift**: LOL is indoor, ExDark is mostly outdoor with coloured street lights and screens.
- **Resolution**: ExDark images are resized to 768 px for diffusion, while gamma and CLAHE keep the
  native resolution; part of the mAP drop may come from this difference.
- **Coloured lighting**: max RGB overestimates illumination under sodium lamps.
- **Compute**: one laptop GPU; larger patches, a supervised U-Net baseline and residual restoration
  are left for future work.

## Citation

```bibtex
@misc{nightvisiongen2026,
  title  = {NightVision Gen: Retinex-Guided Conditional Diffusion for Low-Light Enhancement},
  author = {Amalik, Mouad and Kabre, Steven Hassane and Saddoun, Soufiane and Atmani, Hamza},
  year   = {2026},
  url    = {https://github.com/PALIGWENDE/NightVision-Gen}
}
```

See also [CITATION.cff](CITATION.cff).

## Acknowledgements

Course project for *Déploiement des systèmes intelligents* (Pr. Driss ESSABBAR). We thank the authors
of LOL-v2 and ExDark, and of [denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch)
and [RetinexNet](https://github.com/weichen582/RetinexNet), which served as references.

## License

Code released under the [MIT License](LICENSE). Datasets keep their own licenses: ExDark is for
academic, non-commercial use only.
