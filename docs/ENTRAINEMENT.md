# Entraînement long, avec reprise automatique

L'entraînement complet dure environ 2 h 30 par variante sur une RTX 3070 Laptop. Il peut être découpé
sur plusieurs nuits.

```powershell
# Crée une tâche Windows qui lance A, puis B, puis C chaque soir de 23:00 à 07:00
powershell -ExecutionPolicy Bypass -File scripts\planifier_entrainement.ps1 -MaxSteps 30000
# Supprimer la tâche
powershell -ExecutionPolicy Bypass -File scripts\planifier_entrainement.ps1 -Supprimer
# Équivalent manuel (n'importe quand, n'importe quel système)
python -m nightvision.cli.train_all --max-steps 30000 --stop-at 07:00
```

## Protocole de sauvegarde

| Événement | Ce qui se passe | Perte maximale |
|---|---|---|
| Heure de fin, Ctrl+C, fermeture de la fenêtre | `last.pt` est écrit, puis arrêt (code 3) | aucune |
| Mise en veille, extinction, coupure de courant | on repart du dernier `last.pt` | 10 min (`checkpoint_minutes`) |
| Plantage (par ex. GPU au réveil) | `train_all` relance depuis `last.pt` (3 tentatives) | 10 min |

- `last.pt` est écrit de façon atomique (fichier `.tmp` puis renommage) : une coupure pendant
  l'écriture ne le corrompt pas. Il contient le modèle, l'EMA, l'optimiseur et l'état de la
  précision mixte ; les graines sont recalées sur le pas atteint à la reprise.
- Une variante terminée est sautée. Relancer la même commande suffit toujours.
- Pendant l'entraînement, Windows ne se met pas en veille par inactivité. Fermer le capot met en
  revanche le PC en veille, sauf si l'on choisit « Ne rien faire » pour la fermeture du capot sur secteur.
- La tâche planifiée réveille le PC (minuteurs de réveil autorisés) et ne démarre pas sur batterie.
  Les journaux sont écrits dans `reports/logs/`.

## Évaluation complète

```bash
python -m nightvision.cli.evaluate_all          # toutes les méthodes, reprise automatique
python -m nightvision.cli.evaluate --checkpoint models/model_c/last.pt --dataset lol --ddim-steps 10   # ablation DDIM
```

Les rapports JSON sont écrits dans `reports/runs/`, et les figures avant/après avec détections dans
`reports/runs/exdark_<méthode>/figures/`.
