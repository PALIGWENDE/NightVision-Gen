from pathlib import Path

import numpy as np
import torch

from conftest import write_image
from nightvision.data.exdark import ImageMetadata, discover_exdark
from nightvision.data.lol import discover_lol
from nightvision.enhancers import ColorCorrectedEnhancer, GammaEnhancer, IdentityEnhancer
from nightvision.evaluation.detection import Detection
from nightvision.evaluation.runner import evaluate_exdark, evaluate_lol
from nightvision.tracking import _flatten


def test_evaluate_lol(lol_v2_tree, tmp_path):
    pairs = discover_lol(lol_v2_tree, "v2", "test")
    report = evaluate_lol(
        GammaEnhancer(), pairs, torch.device("cpu"), lpips=lambda a, b: 0.5, output_dir=tmp_path
    )
    assert report["n_images"] == 2
    assert {"psnr", "ssim", "lpips", "seconds", "clipped_fraction"} <= set(report["summary"])
    assert len(list(tmp_path.glob("*.png"))) == 2


def test_evaluate_exdark_with_fake_detector(tmp_path: Path):
    images, annotations = tmp_path / "img", tmp_path / "ann"
    write_image(images / "Car" / "c.jpg", np.zeros((20, 20, 3), dtype=np.uint8))
    (annotations / "Car").mkdir(parents=True)
    (annotations / "Car" / "c.jpg.txt").write_text("Car 0 0 10 10 0 0 0 0 0 0 0\n")

    calls = []

    def detector(image):
        calls.append(image.shape)
        return [Detection("car", 0.9, 0, 0, 10, 10)]

    report = evaluate_exdark(
        IdentityEnhancer(),
        discover_exdark(images, annotations),
        detector,
        torch.device("cpu"),
        niqe=lambda image: 3.0,
        figures_dir=tmp_path / "fig",
        metadata={"c.jpg": ImageMetadata(lighting="Low", outdoor=True, split=3)},
    )
    assert report["summary"]["mAP@0.5"] == 1.0
    assert report["summary"]["niqe"] == 3.0
    assert calls == [(3, 20, 20), (3, 20, 20)]  # après, puis avant (figure)
    assert report["per_lighting"]["Low"]["mAP@0.5"] == 1.0
    assert set(report["per_scene"]) == {"extérieur"}
    assert list((tmp_path / "fig").glob("*.jpg"))


def test_flatten():
    assert _flatten({"a": {"b": 1}, "c": 2}) == {"a.b": 1, "c": 2}


def test_evaluate_lol_validation_label(lol_v2_tree):
    pairs = discover_lol(lol_v2_tree, "v2", "train")
    report = evaluate_lol(
        ColorCorrectedEnhancer(GammaEnhancer()), pairs, torch.device("cpu"), dataset_name="LOL-val"
    )
    assert report["dataset"] == "LOL-val"
    assert report["method"] == "gamma_0.4+teinte"


def test_lol_pairs_val_comes_from_train(lol_v2_tree):
    from nightvision.cli.evaluate import lol_pairs
    from nightvision.config import DataConfig

    cfg = DataConfig(lol_root=str(lol_v2_tree), val_fraction=0.5)
    val = lol_pairs(cfg, "val")
    test = lol_pairs(cfg, "test")
    assert val and all("Train" in str(p.low) for p in val)
    assert len(test) == 2
