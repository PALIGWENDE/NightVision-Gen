# Règles du projet NightVision Gen

Ces règles viennent de trois sources :

- **[F]** la fiche projet ([FICHE_PROJET.txt](FICHE_PROJET.txt), Fiche 10) ;
- **[C1]** le Chapitre 1, *Introduction au déploiement des systèmes intelligents* ;
- **[C2]** le Chapitre 2, *Qualité et organisation d'un projet IA*.

Pour vérifier les règles automatiques, lancer :

```bash
python scripts/check_rules.py
```

Colonne « Vérif. » : **auto** veut dire que `check_rules.py` contrôle la règle ; **test** veut dire qu'un test
unitaire la contrôle ; **revue** veut dire qu'un humain doit la contrôler (SonarQube ne remplace pas la
revue de code [C2]).

## 1. Règles scientifiques (fiche projet)

| ID | Règle | Source | Où | Vérif. |
|----|-------|--------|----|--------|
| F1 | Le générateur est un **DDPM conditionnel entraîné depuis zéro** : pas de poids préentraînés pour la diffusion | F | `models/` | auto |
| F2 | **Retinex est un guide, pas un générateur indépendant** : la carte d'illumination conditionne le DDPM, elle ne produit pas l'image | F | `models/conditioning.py` | test + revue |
| F3 | Carte d'illumination **sans apprentissage** (max RGB lissé), donc aucune fuite possible depuis le test | F | `illumination/max_rgb.py` | test |
| F4 | Patchs de **128 px** pour l'entraînement | F | `configs/*.yaml` | auto |
| F5 | Trois variantes : **A** = sombre → référence, **B** = A + illumination, **C** = B + perte de contours | F | `config.py` | test |
| F6 | Données : **LOL-v2 Real** (100 paires de test), pas LOL-v1 seul (15 paires). Toute combinaison doit être déclarée | F | `data/datasets.py` | revue |
| F7 | **ExDark sert uniquement à l'évaluation** : jamais en entraînement | F | `training/`, `cli/train.py` | auto |
| F8 | ExDark : sous-ensemble **stratifié par classe** (par ex. 1000 images) ; les 12 classes sont mises en correspondance avec COCO | F | `data/exdark.py` | test |
| F9 | Détecteur préentraîné sur COCO **gelé**, appliqué aux mêmes images avant et après restauration | F | `evaluation/detection.py` | test |
| F10 | Références classiques : **correction gamma, CLAHE** | F | `baselines/classical.py` | test |
| F11 | Métriques : PSNR, SSIM, LPIPS (LOL) ; NIQE (ExDark) ; mAP et rappel (ExDark) ; saturation et artefacts ; temps d'inférence DDIM | F | `evaluation/` | test |
| F12 | **Contrôle des fuites** entre train et test | F | `data/splits.py` | test + auto |
| F13 | Livrables : avant/après avec détections, modèles A/B/C, tableaux comparatifs, ablation, analyse des échecs, discussion du décalage de domaine LOL → ExDark | F | `reports/` | revue |

## 2. Règles de qualité et d'organisation (Chapitre 2)

| ID | Règle | Vérif. |
|----|-------|--------|
| Q1 | Structure de type cookiecutter-data-science : `src/`, `data/`, `models/`, `notebooks/`, `configs/`, `tests/`, `docs/`, `reports/` | auto |
| Q2 | Style **PEP 8** (ruff `E`, `W`, `N`) et formatage homogène (`ruff format`) | auto |
| Q3 | **Complexité cyclomatique ≤ 10** par fonction (McCabe) | auto |
| Q4 | Documentation : une docstring par module, classe et fonction publique (ruff `D`) | auto |
| Q5 | **SOLID** : une responsabilité par module ou classe ; les variantes s'ajoutent sans modifier l'orchestration ; on dépend d'interfaces (`Protocol`) | revue |
| Q6 | **Testabilité** : tests unitaires avec pytest, **couverture ≥ 70 %** | auto |
| Q7 | Pas de code de production dans les notebooks (`src/` ne contient aucun `.ipynb`) | auto |
| Q8 | Dépendances déclarées et versionnées (`pyproject.toml`, `requirements*.txt`) | auto |
| Q9 | Configuration hors du code (YAML dans `configs/`), pas de chemins en dur | revue |
| Q10 | Versionnement Git ; les données, modèles et secrets ne sont pas versionnés (`.gitignore`) | auto |
| Q11 | Pas de secret en clair dans le code | auto |
| Q12 | Analyse statique continue (`sonar-project.properties`, CI) | auto |

## 3. Règles de déploiement (Chapitre 1)

| ID | Règle | Vérif. |
|----|-------|--------|
| D1 | Performance du modèle ≠ performance du système : mesurer le **temps d'inférence** et la mémoire | test |
| D2 | Reproductibilité : graines fixées, configuration sauvegardée dans chaque checkpoint | test |
| D3 | Suivi des expériences (MLflow en option, logger console par défaut) | revue |
| D4 | Conteneurisation (`Dockerfile`) et intégration continue (`.github/workflows/ci.yml`) | auto |

## Justification du choix de la carte d'illumination (F3)

On utilise une estimation **sans apprentissage** : `L = G_σ * max(R, G, B)`, bornée dans `[ε, 1]`.

- **Aucune fuite** : rien n'est appris, donc rien ne peut venir du test LOL ni d'ExDark.
- **Le même guide partout** : ce calcul s'applique de la même façon sur LOL (scènes d'intérieur) et sur
  ExDark (scènes variées). Une décomposition RetinexNet apprise sur LOL ajouterait son propre décalage de domaine.
- **Faible coût** : quelques millisecondes par image, ce qui reste négligeable devant les pas DDIM.
- **Limite** : sous un éclairage coloré (lampadaires au sodium), le max RGB surestime l'illumination.
  Il faut le discuter dans l'analyse des échecs.
