import shutil

import cv2
import numpy as np
import pytest
import torch

from nightvision.config import DataConfig
from nightvision.data.lol import PairedPatchDataset, discover_lol, load_lol_pairs
from nightvision.data.splits import check_leakage, scene_groups, split_train_val


def test_discover_lol_v2(lol_v2_tree):
    train = discover_lol(lol_v2_tree, "v2", "train")
    test = discover_lol(lol_v2_tree, "v2", "test")
    assert len(train) == 4 and len(test) == 2
    for pair in train:
        assert pair.low.stem.replace("low", "") == pair.high.stem.replace("normal", "")


def test_load_lol_pairs_uses_config(lol_v2_tree):
    pairs = load_lol_pairs(DataConfig(lol_root=str(lol_v2_tree)), "test")
    assert len(pairs) == 2


def test_discover_rejects_bad_split(lol_v2_tree):
    with pytest.raises(ValueError):
        discover_lol(lol_v2_tree, "v2", "val")


def test_patch_dataset_aligned_crops(lol_v2_tree):
    dataset = PairedPatchDataset(discover_lol(lol_v2_tree, "v2", "train"), patch_size=16)
    item = dataset[0]
    assert item["low"].shape == (3, 16, 16) == item["high"].shape
    # the low image is 0.1 × high: an aligned crop keeps that ratio
    ratio = item["low"].sum() / item["high"].sum().clamp(min=1e-6)
    assert torch.isclose(ratio, torch.tensor(0.1), atol=0.02)


def test_patch_dataset_full_images(lol_v2_tree):
    dataset = PairedPatchDataset(discover_lol(lol_v2_tree, "v2", "test"), None, augment=False)
    assert dataset[0]["low"].shape == (3, 40, 48)


def test_patch_larger_than_image(lol_v2_tree):
    dataset = PairedPatchDataset(discover_lol(lol_v2_tree, "v2", "train"), patch_size=128)
    with pytest.raises(ValueError, match="plus petite"):
        dataset[0]


def test_split_is_deterministic_and_disjoint(lol_v2_tree):
    pairs = discover_lol(lol_v2_tree, "v2", "train")
    train_a, val_a = split_train_val(pairs, 0.25, seed=3)
    train_b, val_b = split_train_val(pairs, 0.25, seed=3)
    assert train_a == train_b and val_a == val_b
    assert len(val_a) == 1  # 4 distinct scenes, 25 %
    assert not set(train_a) & set(val_a)


def test_leakage_clean(lol_v2_tree):
    report = check_leakage(
        discover_lol(lol_v2_tree, "v2", "train"), discover_lol(lol_v2_tree, "v2", "test")
    )
    assert report.is_clean


def test_leakage_detects_duplicate_content(lol_v2_tree):
    train_high = lol_v2_tree / "Train" / "Normal" / "normal00001.png"
    shutil.copy(train_high, lol_v2_tree / "Test" / "Normal" / "normal00005.png")
    report = check_leakage(
        discover_lol(lol_v2_tree, "v2", "train"), discover_lol(lol_v2_tree, "v2", "test")
    )
    assert not report.is_clean
    assert report.shared_content


def test_discover_lol_v2_huggingface_layout(lol_v2_tree):
    for split in ("Train", "Test"):
        (lol_v2_tree / split / "Low").rename(lol_v2_tree / split / "Input")
        (lol_v2_tree / split / "Normal").rename(lol_v2_tree / split / "GT")
    assert len(discover_lol(lol_v2_tree, "v2", "train")) == 4
    assert len(discover_lol(lol_v2_tree, "v2", "test")) == 2


def test_discover_lol_missing_root(tmp_path):
    with pytest.raises(FileNotFoundError):
        discover_lol(tmp_path, "v2", "train")


def _add_view_of_scene(tree, source_index, new_index, gain):
    """Copies a train scene as a new pair with a different exposure (same scene)."""
    high = cv2.imread(str(tree / "Train" / "Normal" / f"normal{source_index:05d}.png"))
    view = np.clip(high.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    cv2.imwrite(str(tree / "Train" / "Normal" / f"normal{new_index:05d}.png"), view)
    cv2.imwrite(
        str(tree / "Train" / "Low" / f"low{new_index:05d}.png"), (view * 0.1).astype(np.uint8)
    )


def test_scene_groups_merge_views_of_same_scene(lol_v2_tree):
    _add_view_of_scene(lol_v2_tree, 1, 50, 0.8)
    pairs = discover_lol(lol_v2_tree, "v2", "train")
    groups = scene_groups(pairs)
    by_name = dict(zip((p.high.name for p in pairs), groups, strict=True))
    assert by_name["normal00001.png"] == by_name["normal00050.png"]
    assert len(set(groups)) == 4


def test_split_keeps_scenes_whole(lol_v2_tree):
    _add_view_of_scene(lol_v2_tree, 1, 50, 0.8)
    _add_view_of_scene(lol_v2_tree, 1, 51, 1.1)
    pairs = discover_lol(lol_v2_tree, "v2", "train")
    for seed in range(6):
        train, val = split_train_val(pairs, 0.3, seed)
        report = check_leakage(train, val)
        assert report.is_clean, seed
        assert len(train) + len(val) == len(pairs)


def test_split_zero_fraction(lol_v2_tree):
    pairs = discover_lol(lol_v2_tree, "v2", "train")
    train, val = split_train_val(pairs, 0.0, 0)
    assert len(train) == 4 and val == []
