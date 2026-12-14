<div align="center">

# NightVision Gen

**Amélioration d'images nocturnes par diffusion conditionnelle guidée par Retinex, entraînée depuis zéro**

Mouad AMALIK · Steven Hassane KABRE · Soufiane SADDOUN · Hamza ATMANI

[Article](reports/latex/main.tex) · [Notebook](notebooks/NightVisionGen.ipynb) · [Poids et sorties](https://github.com/PALIGWENDE/NightVision-Gen/releases/tag/v1.0) · [English version](README.md)

</div>

## En bref

Une photo de nuit est sombre, bruitée et a des couleurs faussées. NightVision Gen la restaure avec un
**DDPM conditionnel** guidé par une **carte d'illumination Retinex**, et pose deux questions distinctes :

1. **Fidélité** : l'image restaurée ressemble-t-elle à la vraie photo ? (LOL-v2 Real : PSNR, SSIM, LPIPS)
2. **Utilité** : un détecteur d'objets gelé fonctionne-t-il mieux ? (ExDark : mAP@0,5, rappel)

- Le modèle de diffusion est le générateur, **entraîné depuis zéro** (13,6 M de paramètres).
- La carte d'illumination `L = Gσ * max(R, V, B)` est **sans apprentissage** : c'est un **guide**.
- Tous les choix sont faits sur une **validation tirée par scène** dans le train LOL ; le test n'est mesuré qu'une fois.
- ExDark sert **uniquement à l'évaluation**.

## Résultats

| Méthode (test LOL-v2, 100 paires) | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|
| Image sombre | 9,72 | 0,199 | 0,519 |
| Gamma 0,4 | **18,75** | 0,658 | 0,319 |
| CLAHE | 11,54 | 0,423 | 0,424 |
| A / B / C | 16,26 / 16,86 / 16,03 | 0,768 / 0,534 / 0,781 | 0,247 / 0,329 / 0,247 |
| **C + exposition (retenu)** | 17,01 | 0,784 | **0,236** |

Face à gamma, le modèle retenu est significativement meilleur en SSIM et en LPIPS (bootstrap sur les
43 scènes) ; l'avance de gamma en PSNR n'est pas significative.

| ExDark (1 000 images) | Sombre | Gamma | CLAHE | A | B | C | C + expo |
|---|---|---|---|---|---|---|---|
| mAP@0,5 ↑ | 0,627 | 0,570 | **0,628** | 0,382 | 0,391 | 0,432 | 0,408 |

La restauration ne rend pas le détecteur meilleur (décalage de domaine LOL intérieur → ExDark
extérieur), mais l'ablation reste lisible : A < B < C. Détails : [reports/RESULTATS.md](reports/RESULTATS.md)
et [reports/INTERVALLES.md](reports/INTERVALLES.md).

## Livrables

| Livrable demandé | Où |
|---|---|
| Code (Git) | [src/nightvision/](src/nightvision/), [configs/](configs/), [tests/](tests/) |
| Dataset avant / après | [release v1.0](https://github.com/PALIGWENDE/NightVision-Gen/releases/tag/v1.0) et [reports/figures/](reports/figures/) |
| Notebook | [notebooks/NightVisionGen.ipynb](notebooks/NightVisionGen.ipynb) ([Colab](https://colab.research.google.com/github/PALIGWENDE/NightVision-Gen/blob/main/notebooks/NightVisionGen.ipynb)) |
| Article IEEE (anglais) | [reports/latex/main.tex](reports/latex/main.tex) |
| Modèles A / B / C | [release v1.0](https://github.com/PALIGWENDE/NightVision-Gen/releases/tag/v1.0) |
| Avant / après avec détections | [reports/latex/figures/](reports/latex/figures/) |
| Tableaux comparatifs, ablation | [reports/RESULTATS.md](reports/RESULTATS.md) |
| Contrôle des fuites | [docs/DONNEES.md](docs/DONNEES.md) |
| Analyse des échecs, utilité applicative | Article (Results, Discussion) et [reports/RESULTATS.md](reports/RESULTATS.md) |

## Installation et utilisation

Installation, données, entraînement et évaluation : voir la [version anglaise](README.md#quick-start)
(les commandes sont identiques). Entraînement sur plusieurs nuits : [docs/ENTRAINEMENT.md](docs/ENTRAINEMENT.md).
Règles du projet et vérification automatique : [docs/REGLES.md](docs/REGLES.md).

## Licence

Code sous [licence MIT](LICENSE). ExDark est réservé à un usage académique non commercial.
