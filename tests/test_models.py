import pytest
import torch

from conftest import tiny_model_config
from nightvision.models.diffusion import GaussianDiffusion, cosine_beta_schedule
from nightvision.models.factory import build_system
from nightvision.models.unet import ConditionalUNet


def test_unet_output_shape():
    net = ConditionalUNet(
        cond_channels=4, base_channels=8, channel_mults=(1, 2), attention_levels=(1,)
    )
    out = net(torch.randn(2, 3, 16, 16), torch.tensor([0, 5]), torch.randn(2, 4, 16, 16))
    assert out.shape == (2, 3, 16, 16)


def test_unet_rejects_bad_condition():
    net = ConditionalUNet(cond_channels=3, base_channels=8, channel_mults=(1, 2))
    with pytest.raises(ValueError, match="canaux"):
        net(torch.randn(1, 3, 16, 16), torch.tensor([0]), torch.randn(1, 4, 16, 16))
    with pytest.raises(ValueError, match="multiples"):
        net(torch.randn(1, 3, 15, 16), torch.tensor([0]), torch.randn(1, 3, 15, 16))


@pytest.mark.parametrize("variant", ["A", "B", "C"])
def test_build_system_condition_channels(variant):
    system = build_system(tiny_model_config(variant))
    expected = 3 if variant == "A" else 4
    assert system.conditioner.channels == expected
    assert system.diffusion.denoiser.cond_channels == expected


def test_cosine_schedule_valid():
    betas = cosine_beta_schedule(100)
    assert betas.shape == (100,)
    assert (betas > 0).all() and (betas < 1).all()


def test_predict_x0_inverts_q_sample():
    diffusion = GaussianDiffusion(torch.nn.Identity(), timesteps=50)
    x0 = torch.rand(3, 3, 8, 8) * 2 - 1
    noise = torch.randn_like(x0)
    t = torch.tensor([0, 20, 49])
    x_t = diffusion.q_sample(x0, t, noise)
    assert torch.allclose(diffusion.predict_x0(x_t, t, noise), x0, atol=1e-3)


def test_training_outputs_and_ddim():
    system = build_system(tiny_model_config("B"))
    dark = torch.rand(2, 3, 16, 16)
    cond = system.conditioner(dark)
    out = system.diffusion.training_outputs(dark * 2 - 1, cond)
    assert out.predicted_noise.shape == (2, 3, 16, 16)
    assert out.signal_weight.shape == (2,)
    sample = system.diffusion.ddim_sample(cond, steps=4)
    assert sample.shape == (2, 3, 16, 16)
    assert sample.min() >= -1 and sample.max() <= 1


def test_ddim_is_deterministic_with_seed():
    system = build_system(tiny_model_config("A"))
    cond = system.conditioner(torch.rand(1, 3, 16, 16))
    a = system.diffusion.ddim_sample(cond, 3, generator=torch.Generator().manual_seed(1))
    b = system.diffusion.ddim_sample(cond, 3, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a, b)


def test_ddim_rejects_bad_steps():
    system = build_system(tiny_model_config("A"))
    with pytest.raises(ValueError):
        system.diffusion.ddim_sample(torch.zeros(1, 3, 16, 16), steps=0)
