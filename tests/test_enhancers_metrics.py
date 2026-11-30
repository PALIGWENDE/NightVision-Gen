import math

import pytest
import torch

from conftest import tiny_model_config
from nightvision.config import SamplingConfig
from nightvision.enhancers import ClaheEnhancer, GammaEnhancer, IdentityEnhancer
from nightvision.enhancers.diffusion_enhancer import DiffusionEnhancer
from nightvision.evaluation.metrics import clipped_fraction, high_frequency_energy, psnr, ssim
from nightvision.models.factory import build_system


def test_gamma_brightens_dark_image():
    dark = torch.full((3, 8, 8), 0.1)
    assert GammaEnhancer(0.4).enhance(dark).mean() > dark.mean()


def test_gamma_invalid():
    with pytest.raises(ValueError):
        GammaEnhancer(0)


def test_clahe_keeps_shape_and_range():
    image = torch.rand(3, 32, 32) * 0.2
    out = ClaheEnhancer().enhance(image)
    assert out.shape == image.shape
    assert out.min() >= 0 and out.max() <= 1


def test_identity():
    image = torch.rand(3, 4, 4)
    assert IdentityEnhancer().enhance(image) is image


def test_psnr_ssim_identical():
    image = torch.rand(3, 32, 32)
    assert psnr(image, image) == math.inf
    assert ssim(image, image) == pytest.approx(1.0, abs=1e-4)


def test_psnr_known_value():
    a = torch.zeros(3, 8, 8)
    b = torch.full((3, 8, 8), 0.1)
    assert psnr(a, b) == pytest.approx(20.0, abs=1e-3)


def test_ssim_drops_with_noise():
    image = torch.rand(3, 32, 32)
    noisy = (image + 0.3 * torch.randn_like(image)).clamp(0, 1)
    assert ssim(noisy, image) < 0.9


def test_saturation_and_artifacts():
    assert clipped_fraction(torch.ones(3, 4, 4)) == 1.0
    assert clipped_fraction(torch.full((3, 4, 4), 0.5)) == 0.0
    flat, noisy = torch.full((3, 16, 16), 0.5), torch.rand(3, 16, 16)
    assert high_frequency_energy(noisy) > high_frequency_energy(flat)


def test_diffusion_enhancer_restores_size_and_resizes():
    system = build_system(tiny_model_config("B"))
    sampling = SamplingConfig(ddim_steps=2, max_side=24)
    enhancer = DiffusionEnhancer(system, sampling, torch.device("cpu"), "tiny")
    image = torch.rand(3, 30, 37)
    out = enhancer.enhance(image)
    assert out.shape == image.shape
    assert out.min() >= 0 and out.max() <= 1


def test_diffusion_enhancer_single_sample_unchanged():
    system = build_system(tiny_model_config("A"))
    sampling = SamplingConfig(ddim_steps=2)
    image = torch.rand(3, 16, 16)
    default = DiffusionEnhancer(system, sampling, torch.device("cpu"), "a").enhance(image)
    single = DiffusionEnhancer(system, sampling, torch.device("cpu"), "a", 1).enhance(image)
    assert torch.equal(default, single)


def test_diffusion_enhancer_averages_samples():
    system = build_system(tiny_model_config("B"))
    sampling = SamplingConfig(ddim_steps=2)
    image = torch.rand(3, 20, 24)
    out = DiffusionEnhancer(system, sampling, torch.device("cpu"), "m", samples=3).enhance(image)
    assert out.shape == image.shape
    assert out.min() >= 0 and out.max() <= 1


def test_diffusion_enhancer_rejects_zero_samples():
    system = build_system(tiny_model_config("A"))
    with pytest.raises(ValueError):
        DiffusionEnhancer(system, SamplingConfig(), torch.device("cpu"), "z", samples=0)
