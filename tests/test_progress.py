from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import write_image
from nightvision.data.exdark import discover_exdark
from nightvision.enhancers import IdentityEnhancer
from nightvision.evaluation.detection import Detection
from nightvision.evaluation.progress import ProgressLog
from nightvision.evaluation.runner import evaluate_exdark


def test_progress_log_roundtrip(tmp_path):
    path = tmp_path / "p.jsonl"
    log = ProgressLog(path)
    log.add({"image": "a", "row": {"x": 1}})
    log.add({"image": "b", "row": {"x": 2}})
    reloaded = ProgressLog(path)
    assert len(reloaded) == 2
    assert "a" in reloaded and reloaded.get("b")["row"] == {"x": 2}


def test_progress_log_ignores_truncated_last_line(tmp_path):
    path = tmp_path / "p.jsonl"
    ProgressLog(path).add({"image": "a"})
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"image": "b", "ro')  # coupure pendant l'écriture
    assert len(ProgressLog(path)) == 1


def test_progress_log_clear(tmp_path):
    path = tmp_path / "p.jsonl"
    log = ProgressLog(path)
    log.add({"image": "a"})
    log.clear()
    assert not path.exists() and len(log) == 0
    log.clear()  # sans erreur si le fichier n'existe plus


def _exdark_tree(tmp_path: Path):
    images, annotations = tmp_path / "img", tmp_path / "ann"
    (annotations / "Car").mkdir(parents=True)
    for name in ("a.jpg", "b.jpg", "c.jpg"):
        write_image(images / "Car" / name, np.zeros((20, 20, 3), dtype=np.uint8))
        (annotations / "Car" / f"{name}.txt").write_text("Car 0 0 10 10 0 0 0 0 0 0 0\n")
    return discover_exdark(images, annotations)


def test_exdark_resume_skips_finished_images(tmp_path):
    samples = _exdark_tree(tmp_path)
    log = ProgressLog(tmp_path / "progression.jsonl")
    calls = []

    def detector(image):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("coupure simulée")
        return [Detection("car", 0.9, 0, 0, 10, 10)]

    with pytest.raises(RuntimeError):
        evaluate_exdark(IdentityEnhancer(), samples, detector, torch.device("cpu"), progress=log)
    assert len(ProgressLog(log.path)) == 1  # la première image est sauvegardée

    calls.clear()
    resumed = ProgressLog(log.path)
    report = evaluate_exdark(
        IdentityEnhancer(),
        samples,
        lambda image: calls.append(1) or [Detection("car", 0.9, 0, 0, 10, 10)],
        torch.device("cpu"),
        progress=resumed,
    )
    assert len(calls) == 2  # seules les deux images manquantes sont recalculées
    assert report["n_images"] == 3
    assert report["summary"]["mAP@0.5"] == 1.0
