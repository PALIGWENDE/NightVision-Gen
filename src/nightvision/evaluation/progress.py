"""Journal de progression image par image, pour reprendre une évaluation interrompue.

Chaque image terminée est ajoutée sur une ligne JSON (format JSONL) et écrite sur le disque
aussitôt. Après une coupure, l'évaluation relit le journal et ne recalcule que les images
manquantes : une coupure ne coûte plus qu'une image au lieu de plusieurs heures.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class ProgressLog:
    """Résultats déjà calculés, indexés par identifiant d'image.

    Args:
        path: Fichier JSONL du journal (créé au premier ajout).
    """

    def __init__(self, path: Path) -> None:
        """Charge les entrées existantes ; une dernière ligne tronquée (coupure) est ignorée."""
        self.path = path
        self.records: dict[str, dict[str, Any]] = {}
        if path.is_file():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                self.records[record["image"]] = record

    def __contains__(self, image_id: str) -> bool:
        """Vrai si l'image a déjà été traitée."""
        return image_id in self.records

    def get(self, image_id: str) -> dict[str, Any]:
        """Renvoie l'entrée enregistrée pour cette image."""
        return self.records[image_id]

    def __len__(self) -> int:
        """Nombre d'images déjà traitées."""
        return len(self.records)

    def add(self, record: dict[str, Any]) -> None:
        """Ajoute une entrée (clé ``image`` obligatoire) et la force sur le disque."""
        self.records[record["image"]] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def clear(self) -> None:
        """Supprime le journal (évaluation terminée et rapport enregistré)."""
        self.records.clear()
        self.path.unlink(missing_ok=True)
