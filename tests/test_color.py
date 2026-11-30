import pytest
import torch

from nightvision.enhancers import ColorCorrectedEnhancer, GammaEnhancer, IdentityEnhancer
from nightvision.enhancers.color import channel_proportions, match_chromaticity


def _tinted(r: float, g: float, b: float, size: int = 8) -> torch.Tensor:
    return torch.tensor([r, g, b]).view(3, 1, 1).expand(3, size, size).clone()


class _BlueShift:
    """Faux enhancer : éclaircit et ajoute une dominante bleue."""

    name = "bleu"

    def enhance(self, image: torch.Tensor) -> torch.Tensor:
        return (image * 4 + torch.tensor([0.0, 0.0, 0.2]).view(3, 1, 1)).clamp(0, 1)


def test_proportions_grey_image():
    props = channel_proportions(_tinted(0.3, 0.3, 0.3))
    assert torch.allclose(props, torch.ones(3), atol=1e-3)
    assert props.mean().item() == pytest.approx(1.0)


def test_match_removes_blue_cast_and_keeps_brightness():
    source = _tinted(0.10, 0.08, 0.06)
    output = _tinted(0.40, 0.45, 0.70)
    corrected = match_chromaticity(output, source)
    assert torch.allclose(channel_proportions(corrected), channel_proportions(source), atol=1e-3)
    assert corrected.mean().item() == pytest.approx(output.mean().item(), rel=1e-3)


def test_match_strength_zero_is_identity():
    output = torch.rand(3, 8, 8)
    assert torch.allclose(match_chromaticity(output, torch.rand(3, 4, 4), 0.0), output)


def test_match_handles_black_source_and_stays_in_range():
    corrected = match_chromaticity(torch.rand(3, 8, 8), torch.zeros(3, 8, 8))
    assert corrected.min() >= 0 and corrected.max() <= 1


@pytest.mark.parametrize("strength", [-0.1, 1.5])
def test_invalid_strength(strength):
    with pytest.raises(ValueError):
        match_chromaticity(torch.rand(3, 4, 4), torch.rand(3, 4, 4), strength)
    with pytest.raises(ValueError):
        ColorCorrectedEnhancer(IdentityEnhancer(), strength)


def test_wrapper_names():
    assert ColorCorrectedEnhancer(GammaEnhancer(0.4)).name == "gamma_0.4+teinte"
    assert ColorCorrectedEnhancer(IdentityEnhancer(), 0.5).name == "sombre+teinte0.5"


def test_wrapper_corrects_base_output():
    dark = _tinted(0.06, 0.05, 0.04)
    raw = _BlueShift().enhance(dark)
    fixed = ColorCorrectedEnhancer(_BlueShift()).enhance(dark)
    assert fixed.shape == dark.shape
    target = channel_proportions(dark)
    error_raw = (channel_proportions(raw) - target).abs().sum()
    error_fixed = (channel_proportions(fixed) - target).abs().sum()
    assert error_fixed < error_raw
