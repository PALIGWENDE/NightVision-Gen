from pathlib import Path

import numpy as np
import pytest

from conftest import write_image
from nightvision.data.exdark import (
    EXDARK_CLASSES,
    EXDARK_TO_COCO,
    discover_exdark,
    parse_annotation,
    stratified_subset,
)


def test_twelve_classes_mapped_to_coco():
    assert len(EXDARK_CLASSES) == 12
    assert EXDARK_TO_COCO["People"] == "person"
    assert EXDARK_TO_COCO["Motorbike"] == "motorcycle"
    assert EXDARK_TO_COCO["Table"] == "dining table"


def test_parse_annotation(tmp_path: Path):
    path = tmp_path / "a.txt"
    path.write_text(
        "% bbGt version=3\nPeople 10 20 30 40 0 0 0 0 0 0 0\nCar 0 0 5 5 0 0 0 0 0 0 0\n"
    )
    boxes = parse_annotation(path)
    assert [b.label for b in boxes] == ["person", "car"]
    assert (boxes[0].x1, boxes[0].y1, boxes[0].x2, boxes[0].y2) == (10, 20, 40, 60)


def test_parse_unknown_class(tmp_path: Path):
    path = tmp_path / "a.txt"
    path.write_text("Unicorn 0 0 1 1\n")
    with pytest.raises(ValueError):
        parse_annotation(path)


def _fake_exdark(root: Path, per_class: dict[str, int]) -> tuple[Path, Path]:
    images, annotations = root / "ExDark", root / "ExDark_Annno"
    pixel = np.zeros((8, 8, 3), dtype=np.uint8)
    for cls, count in per_class.items():
        for i in range(count):
            write_image(images / cls / f"{cls}_{i}.jpg", pixel)
            ann = annotations / cls / f"{cls}_{i}.jpg.txt"
            ann.parent.mkdir(parents=True, exist_ok=True)
            ann.write_text(f"{cls} 0 0 4 4 0 0 0 0 0 0 0\n")
    return images, annotations


def test_discover_and_stratify(tmp_path: Path):
    images, annotations = _fake_exdark(tmp_path, {"Car": 10, "Dog": 10, "Cup": 2})
    samples = discover_exdark(images, annotations)
    assert len(samples) == 22
    subset = stratified_subset(samples, 9, seed=0)
    counts = {c: sum(s.folder_class == c for s in subset) for c in ("Car", "Dog", "Cup")}
    assert len(subset) == 9
    assert counts["Cup"] == 2
    assert counts["Car"] >= 3 and counts["Dog"] >= 3
    assert subset == stratified_subset(samples, 9, seed=0)


def test_discover_empty(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        discover_exdark(tmp_path / "none", tmp_path / "none")
