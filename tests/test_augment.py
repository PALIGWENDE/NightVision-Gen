import random

import pytest
import torch

from nightvision.config import DataConfig, load_config
from nightvision.data.augment import (
    PairAugmenter,
    add_noise,
    random_factor,
    rotate_pair,
    scale_exposure,
)
from nightvision.data.lol import PairedPatchDataset, discover_lol


def _pair(size: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    low = torch.rand(3, size, size) * 0.2
    return low, (low * 4).clamp(0, 1)


def test_default_is_identity():
    low, high = _pair()
    augmenter = PairAugmenter()
    assert not augmenter.active
    out_low, out_high = augmenter(low, high)
    assert torch.equal(out_low, low) and torch.equal(out_high, high)


def test_rotation_is_applied_to_both_images():
    low, high = _pair()
    rot_low, rot_high = rotate_pair(low, high, 1)
    assert torch.equal(rot_low, torch.rot90(low, 1, dims=(-2, -1)))
    assert torch.equal(rot_high, torch.rot90(high, 1, dims=(-2, -1)))


def test_rotation_refuses_non_square():
    low = torch.rand(3, 4, 6)
    with pytest.raises(ValueError, match="carrés"):
        rotate_pair(low, low, 1)
    assert rotate_pair(low, low, 0)[0].shape == low.shape


def test_random_factor_bounds():
    random.seed(0)
    factors = [random_factor(0.5) for _ in range(500)]
    assert min(factors) >= 1 / 1.5 - 1e-9 and max(factors) <= 1.5 + 1e-9
    assert min(factors) < 0.8 and max(factors) > 1.25


def test_exposure_and_noise_stay_in_range():
    image = torch.rand(3, 8, 8)
    assert scale_exposure(image, 3.0).max() <= 1
    noisy = add_noise(image, 0.5)
    assert noisy.min() >= 0 and noisy.max() <= 1
    assert torch.equal(add_noise(image, 0.0), image)


def test_photometric_changes_only_dark_image():
    random.seed(1)
    torch.manual_seed(1)
    low, high = _pair()
    out_low, out_high = PairAugmenter(exposure=0.5, noise=0.05)(low, high)
    assert torch.equal(out_high, high)
    assert not torch.equal(out_low, low)


def test_channel_shuffle_is_consistent():
    torch.manual_seed(3)
    low = torch.stack([torch.full((4, 4), v) for v in (0.1, 0.2, 0.3)])
    high = low * 2
    out_low, out_high = PairAugmenter(channel_shuffle=True)(low, high)
    assert torch.allclose(out_high, out_low * 2)


def test_invalid_amplitudes():
    with pytest.raises(ValueError):
        PairAugmenter(exposure=-0.1)


def test_from_config_and_yaml():
    augmenter = PairAugmenter.from_config(load_config("configs/model_c_expo_aug.yaml").data)
    assert augmenter.rot90 and augmenter.exposure == 0.5 and augmenter.noise == 0.02
    assert not PairAugmenter.from_config(DataConfig()).active


def test_dataset_applies_augmenter(lol_v2_tree):
    calls = []

    def spy(low, high):
        calls.append(low.shape)
        return low, high

    pairs = discover_lol(lol_v2_tree, "v2", "train")
    PairedPatchDataset(pairs, patch_size=16, augmenter=spy)[0]
    PairedPatchDataset(pairs, patch_size=16, augment=False, augmenter=spy)[0]
    assert calls == [torch.Size([3, 16, 16])]
