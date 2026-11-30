import pytest
import torch

from nightvision.config import ModelConfig, load_config
from nightvision.losses import DiffusionObjective, ExposureLoss, block_means
from nightvision.models.diffusion import DiffusionOutput


def _output(x0_pred: torch.Tensor) -> DiffusionOutput:
    noise = torch.randn_like(x0_pred)
    return DiffusionOutput(
        noise=noise,
        predicted_noise=noise.clone(),
        predicted_x0=x0_pred,
        timesteps=torch.zeros(x0_pred.shape[0], dtype=torch.long),
        signal_weight=torch.ones(x0_pred.shape[0]),
    )


def test_block_means_shape_and_values():
    image = torch.rand(2, 3, 32, 48)
    means = block_means(image, 16)
    assert means.shape == (2, 3, 2, 3)
    assert torch.isclose(means[0, 0, 0, 0], image[0, 0, :16, :16].mean())


def test_block_means_small_image():
    assert block_means(torch.rand(1, 3, 8, 8), 16).shape == (1, 3, 1, 1)


def test_exposure_loss_ignores_detail_but_sees_brightness():
    target = torch.zeros(1, 3, 32, 32)
    checker = target.clone()
    checker[..., ::2, ::2] = 0.5
    checker[..., 1::2, 1::2] = -0.5  # mêmes moyennes, détails différents
    brighter = target + 0.4
    loss = ExposureLoss(16)
    assert loss(checker, target).item() < 1e-6
    assert loss(brighter, target).item() == pytest.approx(0.2, abs=1e-5)


def test_exposure_loss_weights():
    target = torch.zeros(2, 3, 16, 16)
    pred = target.clone()
    pred[1] = 0.5
    loss = ExposureLoss()
    assert loss(pred, target, torch.tensor([1.0, 0.0])) < loss(
        pred, target, torch.tensor([0.0, 1.0])
    )


def test_exposure_loss_invalid_block():
    with pytest.raises(ValueError):
        ExposureLoss(0)


def test_objective_combines_exposure_and_edges():
    target = torch.zeros(1, 3, 16, 16)
    pred = target + 0.2
    out = DiffusionObjective(0.1, 2.0)(_output(pred), target)
    assert {"edge_loss", "exposure_loss"} <= set(out)
    expected = out["noise_loss"] + 0.1 * out["edge_loss"] + 2.0 * out["exposure_loss"]
    assert torch.isclose(out["loss"], expected)


def test_objective_rejects_negative_weight():
    with pytest.raises(ValueError):
        DiffusionObjective(0.0, -1.0)


def test_model_config_exposure_weight():
    assert ModelConfig(variant="A", exposure_loss_weight=1.0).exposure_loss_weight == 1.0
    with pytest.raises(ValueError, match="exposure_loss_weight"):
        ModelConfig(variant="A", exposure_loss_weight=-0.5)


@pytest.mark.parametrize("variant", ["a", "b", "c", "c3"])
def test_expo_configs_load(variant):
    cfg = load_config(f"configs/model_{variant[0]}_expo{variant[1:]}.yaml")
    assert cfg.name == f"model_{variant[0]}_expo{variant[1:]}"
    assert cfg.model.exposure_loss_weight > 0
    assert cfg.model.variant == variant[0].upper()
    assert cfg.data.patch_size == 128
