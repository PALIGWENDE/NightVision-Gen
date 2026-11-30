"""ExDark : chargement des annotations, correspondance avec COCO, sous-ensemble stratifié.

ExDark sert **uniquement à l'évaluation** (règle F7).
Format d'annotation (bbGt v3), une ligne par objet :
``Classe gauche haut largeur hauteur 0 0 0 0 0 0 0``.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from nightvision.data.lol import IMAGE_EXTENSIONS

EXDARK_TO_COCO: dict[str, str] = {
    "Bicycle": "bicycle",
    "Boat": "boat",
    "Bottle": "bottle",
    "Bus": "bus",
    "Car": "car",
    "Cat": "cat",
    "Chair": "chair",
    "Cup": "cup",
    "Dog": "dog",
    "Motorbike": "motorcycle",
    "People": "person",
    "Table": "dining table",
}
"""Les 12 classes ExDark ont toutes un équivalent COCO (fiche projet)."""

EXDARK_CLASSES = tuple(EXDARK_TO_COCO)

LIGHTING_TYPES = {
    1: "Low",
    2: "Ambient",
    3: "Object",
    4: "Single",
    5: "Weak",
    6: "Strong",
    7: "Screen",
    8: "Window",
    9: "Shadow",
    10: "Twilight",
}
"""Types d'éclairage d'ExDark (colonne 3 de imageclasslist.txt)."""


@dataclass(frozen=True)
class Box:
    """Boîte englobante (x1, y1, x2, y2) en pixels, étiquetée avec le nom de classe COCO."""

    label: str
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class ExDarkSample:
    """Une image ExDark, son annotation et son dossier de classe (pour la stratification)."""

    image: Path
    annotation: Path
    folder_class: str


@dataclass(frozen=True)
class ImageMetadata:
    """Métadonnées d'une image ExDark : type d'éclairage, scène extérieure, partition d'origine."""

    lighting: str
    outdoor: bool
    split: int


def load_image_metadata(path: str | Path) -> dict[str, ImageMetadata]:
    """Lit ``imageclasslist.txt`` : nom, classe, éclairage, intérieur(1)/extérieur(2), partition."""
    metadata = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5 or not parts[1].isdigit():
            continue
        name, _, light, place, split = parts
        metadata[name] = ImageMetadata(
            lighting=LIGHTING_TYPES.get(int(light), f"type{light}"),
            outdoor=int(place) == 2,
            split=int(split),
        )
    return metadata


def parse_annotation(path: str | Path) -> list[Box]:
    """Lit une annotation ExDark et convertit les classes en noms COCO."""
    boxes = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts or parts[0].startswith("%"):
            continue
        name = parts[0]
        if name not in EXDARK_TO_COCO:
            raise ValueError(f"classe ExDark inconnue : {name} ({path})")
        left, top, width, height = (float(v) for v in parts[1:5])
        boxes.append(Box(EXDARK_TO_COCO[name], left, top, left + width, top + height))
    return boxes


def _annotation_for(image: Path, annotation_dir: Path) -> Path | None:
    """Trouve l'annotation d'une image (``img.jpg.txt`` ou ``img.txt``)."""
    for candidate in (annotation_dir / f"{image.name}.txt", annotation_dir / f"{image.stem}.txt"):
        if candidate.is_file():
            return candidate
    return None


def discover_exdark(images_root: str | Path, annotations_root: str | Path) -> list[ExDarkSample]:
    """Liste les images annotées, organisées en ``<racine>/<Classe>/<image>``."""
    images_root, annotations_root = Path(images_root), Path(annotations_root)
    samples = []
    for class_name in EXDARK_CLASSES:
        image_dir = images_root / class_name
        if not image_dir.is_dir():
            continue
        for image in sorted(image_dir.iterdir()):
            if image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            annotation = _annotation_for(image, annotations_root / class_name)
            if annotation is not None:
                samples.append(ExDarkSample(image, annotation, class_name))
    if not samples:
        raise FileNotFoundError(f"aucune image ExDark annotée sous {images_root}")
    return samples


def stratified_subset(samples: list[ExDarkSample], size: int, seed: int) -> list[ExDarkSample]:
    """Tire un sous-ensemble équilibré par classe, pour maîtriser le coût d'inférence.

    Chaque classe reçoit size // n_classes images (moins si elle n'en a pas assez) ;
    le reliquat est réparti aléatoirement entre les images restantes.
    """
    rng = random.Random(seed)
    by_class: dict[str, list[ExDarkSample]] = defaultdict(list)
    for sample in samples:
        by_class[sample.folder_class].append(sample)
    quota = size // len(by_class)
    chosen, remaining = [], []
    for class_name in sorted(by_class):
        pool = sorted(by_class[class_name], key=lambda s: s.image.name)
        rng.shuffle(pool)
        chosen.extend(pool[:quota])
        remaining.extend(pool[quota:])
    rng.shuffle(remaining)
    chosen.extend(remaining[: max(0, size - len(chosen))])
    return sorted(chosen, key=lambda s: (s.folder_class, s.image.name))
