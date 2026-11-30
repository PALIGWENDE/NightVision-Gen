# Fiche de données

Pour reproduire les données : `python scripts/download_data.py` (il faut `pip install huggingface_hub gdown`).

## LOL-v2 Real : entraînement et qualité d'image

| | Valeur |
|---|---|
| Source | Miroir Hugging Face [`okhater/lolv2-real`](https://huggingface.co/datasets/okhater/lolv2-real), licence Apache-2.0 |
| Emplacement | `data/raw/LOL-v2/Real_captured/{Train,Test}/{Input,GT}` |
| Paires | 689 en train, 100 en test (vérifié au téléchargement) |
| Résolution | 600 × 400 |
| Scènes distinctes | **253 en train, 43 en test** (regroupement par corrélation ≥ 0,95) |

### Contrôle des fuites (règle F12)

Mesures faites sur les données réelles le 2026-11-08 :

| Couple | Fichiers communs | Scènes communes (≥ 0,95) | Similarité max |
|---|---|---|---|
| train / test officiel | 0 | 0 | 0,696 |
| train / val, **tirage image par image** (ancienne version) | 0 | **26 doublons** | ≥ 0,95 |
| train / val, **tirage par scène** (version actuelle) | 0 | 0 | 0,900 |

- Dans LOL-v2 Real, chaque scène est photographiée jusqu'à 12 fois, avec des expositions et des cadrages
  voisins. Une validation tirée image par image partageait donc des scènes avec le train : c'est une fuite.
  La correction est dans `split_train_val`, qui tire des **scènes entières** (`data/splits.py`).
- Le test officiel ne partage aucune scène avec le train. J'ai vérifié visuellement la paire la plus
  proche (`00254` en train, `00692` en test) : ce sont deux scènes différentes.
- **Conséquence pour le rapport** : les 100 images de test ne couvrent que 43 scènes. Les intervalles
  de confiance doivent donc être calculés **par scène** et non par image. C'est le même problème, en moins
  grave, que les 15 images de test de LOL-v1 jugées insuffisantes par la fiche.
- L'entraînement (`nv-train`) refait ces contrôles à chaque lancement et s'arrête si une fuite apparaît.

## ExDark : évaluation de la détection uniquement

| | Valeur |
|---|---|
| Source | [github.com/cs-chan/Exclusively-Dark-Image-Dataset](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) (liens Google Drive officiels) |
| Conditions | Usage **académique non commercial** (DATASET_TERMS.md). Les images peuvent être soumises à des droits de tiers : ne pas les redistribuer |
| Emplacement | `data/raw/ExDark/ExDark/<Classe>/`, `data/raw/ExDark/ExDark_Annno/<Classe>/`, `data/raw/ExDark/imageclasslist.txt` |
| Volume | 7 363 images, 12 classes associées à COCO |
| Sous-ensemble évalué | 1 000 images stratifiées par classe (graine 42) |
| Métadonnées | type d'éclairage (10 types) et scène intérieure/extérieure, utilisés pour ventiler la mAP |
