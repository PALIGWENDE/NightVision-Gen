import pytest
import torch

from nightvision.illumination import MaxRGBIlluminationEstimator
from nightvision.models.conditioning import Conditioner


def test_shape_and_range():
    estimator = MaxRGBIlluminationEstimator(sigma=2.0)
    out = estimator(torch.rand(2, 3, 32, 32))
    assert out.shape == (2, 1, 32, 32)
    assert out.min() >= estimator.eps
    assert out.max() <= 1.0


def test_uniform_image_gives_its_max_channel():
    image = torch.zeros(1, 3, 16, 16)
    image[:, 1] = 0.3
    out = MaxRGBIlluminationEstimator(sigma=1.0)(image)
    assert torch.allclose(out, torch.full_like(out, 0.3), atol=1e-5)


def test_no_learnable_parameters():
    estimator = MaxRGBIlluminationEstimator()
    assert not hasattr(estimator, "parameters")


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        MaxRGBIlluminationEstimator()(torch.rand(3, 8, 8))


def test_conditioner_channels():
    dark = torch.rand(2, 3, 16, 16)
    assert Conditioner(None)(dark).shape[1] == 3
    cond = Conditioner(MaxRGBIlluminationEstimator())(dark)
    assert cond.shape == (2, 4, 16, 16)
    assert cond.min() >= -1 and cond.max() <= 1
