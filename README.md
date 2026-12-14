# NightVision Gen

Amélioration de scènes nocturnes par **diffusion conditionnelle guidée par Retinex** (Fiche 10).

**Problème** : rendre visibles des images peu éclairées sans altérer les objets utiles à la détection.
**Architecture imposée** : un DDPM conditionnel, entraîné **depuis zéro**, guidé par une carte
d'illumination de type Retinex. Retinex est un guide, la diffusion est le générateur.

## Livrables

| Livrable | Où |
|---|---|
| Code (Git) | ce dépôt : [src/nightvision/](src/nightvision/), [configs/](configs/), [tests/](tests/) |
| Dataset avant / après | [release v1.0](https://github.com/PALIGWENDE/NightVision-Gen/releases/tag/v1.0) (images générées et modèles) et [reports/figures/](reports/figures/) |
| Notebook | [notebooks/NightVisionGen.ipynb](notebooks/NightVisionGen.ipynb) ([Colab](https://colab.research.google.com/github/PALIGWENDE/NightVision-Gen/blob/main/notebooks/NightVisionGen.ipynb)) |
| Article IEEE (anglais) | [reports/latex/main.tex](reports/latex/main.tex) et ses figures dans [reports/latex/figures/](reports/latex/figures/) |

## Reproduire les résultats (notebook)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/PALIGWENDE/NightVision-Gen/blob/main/notebooks/NightVisionGen.ipynb)

[notebooks/NightVisionGen.ipynb](notebooks/NightVisionGen.ipynb) télécharge LOL-v2, refait le
contrôle des fuites, récupère les poids et les images générées de la
[release v1.0](https://github.com/PALIGWENDE/NightVision-Gen/releases/tag/v1.0), recalcule
PSNR/SSIM/LPIPS et les intervalles de confiance, puis lance le modèle final en direct.
Le papier (IEEE, anglais) est dans [reports/latex/main.tex](reports/latex/main.tex).

## Résultats en bref

Rapport complet : [reports/latex/main.tex](reports/latex/main.tex) · tableaux :
[reports/RESULTATS.md](reports/RESULTATS.md) · intervalles de confiance :
[reports/INTERVALLES.md](reports/INTERVALLES.md).

**Test LOL-v2 Real** (100 paires, mesuré une seule fois, modèle choisi sur la validation) :

| Méthode | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| Image sombre | 9,72 | 0,199 | 0,519 |
| Gamma 0,4 | 18,75 | 0,658 | 0,319 |
| CLAHE | 11,54 | 0,423 | 0,424 |
| A / B / C | 16,26 / 16,86 / 16,03 | 0,768 / 0,534 / 0,781 | 0,247 / 0,329 / 0,247 |
| **C + exposition (retenu)** | 17,01 | 0,784 | **0,236** |
| C + exposition, moyenne de 4 tirages | 17,54 | **0,815** | 0,258 |

Le modèle retenu est significativement meilleur que gamma en SSIM et en LPIPS (bootstrap sur les 43
scènes) ; l'avance de gamma en PSNR n'est pas significative.

**ExDark** (1 000 images stratifiées, Faster R-CNN COCO gelé) :

| Méthode | Image sombre | Gamma | CLAHE | A | B | C | C + exposition |
|---|---|---|---|---|---|---|---|
| mAP@0,5 | 0,627 | 0,570 | **0,628** | 0,382 | 0,391 | 0,432 | 0,408 |

La restauration ne rend pas le détecteur meilleur : il est déjà robuste à l'obscurité, et le modèle,
appris sur des intérieurs, déforme les couleurs des scènes de rue (décalage de domaine). Le guide
Retinex et la perte de contours aident pourtant aussi sur ExDark (A < B < C).

## Variantes

| Modèle | Condition du DDPM | Perte | Configuration |
|--------|-------------------|-------|---------------|
| **A** référence | image sombre | MSE sur ε | [configs/model_a.yaml](configs/model_a.yaml) |
| **B** + illumination | image sombre ⊕ L = G_σ * max(R, G, B) | MSE sur ε | [configs/model_b.yaml](configs/model_b.yaml) |
| **C** + contours | comme B | MSE sur ε + λ·ᾱ_t·‖Sobel(x̂₀) − Sobel(x₀)‖₁ | [configs/model_c.yaml](configs/model_c.yaml) |
| Gamma, CLAHE | méthodes classiques | – | `--method gamma` / `--method clahe` |

L'entrée du modèle est l'image sombre (et la carte d'illumination pour B et C), avec le pas de diffusion
et le bruit. La sortie est l'image éclaircie. L'inférence se fait avec DDIM (50 pas par défaut).

## Organisation

```
configs/            expériences A/B/C (YAML)
data/raw/           LOL-v2, ExDark (non versionnés)
docs/REGLES.md      règles du projet et façon de les vérifier
models/             checkpoints (non versionnés)
notebooks/          exploration seulement
reports/            figures et résultats d'évaluation
scripts/            check_rules.py
src/nightvision/
  config.py         configuration typée et validée
  data/             LOL (paires, patchs 128 px), ExDark (COCO, stratification), contrôle des fuites
  illumination/     estimateur Retinex sans apprentissage (max RGB lissé)
  models/           U-Net conditionnel, DDPM/DDIM, conditionnement, fabrique et checkpoints
  losses/           MSE sur ε et perte de conservation des contours
  enhancers/        interface Enhancer : sombre, gamma, CLAHE, diffusion
  evaluation/       PSNR/SSIM/LPIPS/NIQE, saturation, artefacts, mAP/rappel, temps, figures
  training/         Trainer, EMA
  cli/              nv-train, nv-evaluate, nv-enhance
tests/              pytest
```

## Installation

```bash
python -m venv .venv && .venv\Scripts\activate          # Windows
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements-dev.txt
pip install -e .
```

## Données

1. **LOL-v2 Real_captured** (689 paires d'entraînement, 100 de test) → `data/raw/LOL-v2/Real_captured/{Train,Test}/{Low,Normal}`.
   LOL-v1 seul (15 paires de test) ne suffit pas pour conclure. Pour combiner les deux, indiquer
   `lol_version: v1+v2` et le déclarer dans le rapport.
2. **ExDark** (évaluation de la détection uniquement) : https://github.com/cs-chan/Exclusively-Dark-Image-Dataset
   → `data/raw/ExDark/ExDark/<Classe>/*` et `data/raw/ExDark/ExDark_Annno/<Classe>/*.txt`.

## Utilisation

```bash
# Entraînement (sur le train LOL seulement ; les fuites sont contrôlées avant de commencer)
python -m nightvision.cli.train --config configs/model_a.yaml
python -m nightvision.cli.train --config configs/model_b.yaml
python -m nightvision.cli.train --config configs/model_c.yaml

# Qualité d'image sur LOL-test : PSNR, SSIM, LPIPS, saturation, artefacts, temps
python -m nightvision.cli.evaluate --method sombre --dataset lol   # --config configs/model_a.yaml pour d'autres chemins
python -m nightvision.cli.evaluate --method gamma  --dataset lol
python -m nightvision.cli.evaluate --method clahe  --dataset lol
python -m nightvision.cli.evaluate --checkpoint models/model_c/last.pt --dataset lol

# Utilité sur ExDark : détecteur COCO gelé, mAP@0,5, rappel, NIQE. Comparer avec --method sombre
python -m nightvision.cli.evaluate --method sombre --dataset exdark
python -m nightvision.cli.evaluate --checkpoint models/model_c/last.pt --dataset exdark

# Ablation sur le nombre de pas DDIM (temps et qualité)
python -m nightvision.cli.evaluate --checkpoint models/model_c/last.pt --dataset lol --ddim-steps 10
```

### Entraînement la nuit, avec reprise automatique

L'entraînement complet dure plusieurs heures par variante. Il peut être découpé sur plusieurs nuits :

```powershell
# Crée une tâche Windows qui lance A, puis B, puis C chaque soir de 23:00 à 07:00
powershell -ExecutionPolicy Bypass -File scripts\planifier_entrainement.ps1 -MaxSteps 30000
# Supprimer la tâche
powershell -ExecutionPolicy Bypass -File scripts\planifier_entrainement.ps1 -Supprimer
# Équivalent manuel (n'importe quand)
python -m nightvision.cli.train_all --max-steps 30000 --stop-at 07:00
```

Protocole de sauvegarde :

| Événement | Ce qui se passe | Perte maximale |
|---|---|---|
| Heure de fin (07:00), Ctrl+C, fermeture de la fenêtre | `last.pt` est écrit, puis arrêt (code 3) | aucune |
| Mise en veille, extinction, coupure de courant | rien n'est prévenu : on repart du dernier `last.pt` | 10 min (`checkpoint_minutes`) |
| Plantage (par ex. GPU au réveil) | `train_all` relance depuis `last.pt` (3 tentatives) | 10 min |

- `last.pt` est écrit de façon atomique (fichier `.tmp` puis renommage) : une coupure pendant
  l'écriture ne le corrompt pas. Il contient le modèle, l'EMA, l'optimiseur et l'état de la
  précision mixte, et les graines sont recalées sur le pas atteint à la reprise.
- Une variante terminée est sautée. Relancer la même commande suffit toujours.
- Pendant l'entraînement, Windows ne se met pas en veille **par inactivité**. En revanche, fermer le
  capot met le PC en veille, sauf si l'on choisit « Ne rien faire » pour la fermeture du capot
  sur secteur.
- La tâche réveille le PC s'il est en veille (minuteurs de réveil autorisés dans les options
  d'alimentation) et ne démarre pas sur batterie. Les journaux sont dans `reports/logs/`.

Les rapports JSON sont écrits dans `reports/runs/`, et les figures avant/après avec les détections
dans `reports/runs/exdark_<méthode>/figures/`.

## Qualité : vérifier les règles à chaque avancée

```bash
python scripts/check_rules.py          # toutes les règles automatiques (ruff, tests, couverture, règles métier)
python scripts/check_rules.py --fast   # sans pytest
python scripts/check_rules.py --fix    # applique d'abord les corrections de style
```

La liste complète des règles est dans [docs/REGLES.md](docs/REGLES.md).

## Points de vigilance à traiter dans le rapport

- **Décalage de domaine** : LOL contient des scènes d'intérieur, ExDark des scènes variées.
  Une **baisse de mAP** après restauration est possible et doit être analysée.
- **Grandes images** : ExDark est réduit à `max_side = 768` px avant la diffusion, puis remis à sa taille.
- **Éclairage coloré** : le max RGB surestime L sous les lampadaires au sodium.
- **Livrables** : exemples avant/après avec détections, modèles A/B/C, tableaux comparatifs, ablation,
  contrôle des fuites, analyse des échecs, discussion de l'utilité applicative.
