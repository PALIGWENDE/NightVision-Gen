# CLAUDE.md : NightVision Gen

Projet de cours (Déploiement des systèmes intelligents, ESSABBAR Driss). Le sujet est la Fiche 10
([Context.txt](Context.txt)) et les règles viennent des chapitres dans [Regle/cours/](Regle/cours/).
Les règles consolidées sont dans [docs/REGLES.md](docs/REGLES.md).

## Règle de travail obligatoire

**Après chaque modification de code, lancer `python scripts/check_rules.py` et rendre compte du résultat
à l'utilisateur**, avec le tableau OK/ÉCHEC et les règles de revue humaine concernées par le changement
(F2, F6, F13, Q5, Q9, D3). Une avancée n'est terminée que si toutes les règles automatiques passent.

## Contraintes à ne jamais enfreindre

- Le DDPM est entraîné **depuis zéro** : aucun poids préentraîné dans `models/` ni dans `training/`.
- **ExDark ne sert qu'à l'évaluation** : jamais dans `training/` ni dans `cli/train.py`.
- La validation est prise dans le **train** LOL ; le test LOL n'est jamais utilisé pour faire des choix.
- Retinex (la carte d'illumination) est un **guide** concaténé à la condition, pas un générateur.
- Patchs de 128 px ; LOL-v2 Real par défaut.
- Style : PEP 8 (ruff), complexité ≤ 10, docstrings en français (convention Google), SOLID.
  Les nouvelles méthodes passent par les interfaces `Enhancer`, `IlluminationEstimator`, `Detector`
  et `MetricLogger`.
- Couverture des tests ≥ 70 %. Tout nouveau module a ses tests dans `tests/`.

## Environnement

Windows, RTX 3070 Laptop (8 Go). Le torch installé globalement est la version CPU. Pour entraîner,
installer torch CUDA dans un venv.
