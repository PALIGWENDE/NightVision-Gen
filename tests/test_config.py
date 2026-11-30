from pathlib import Path

import pytest

from nightvision.config import ExperimentConfig, ModelConfig, load_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.parametrize(("name", "variant"), [("a", "A"), ("b", "B"), ("c", "C")])
def test_project_configs_load(name, variant):
    cfg = load_config(CONFIGS / f"model_{name}.yaml")
    assert cfg.model.variant == variant
    assert cfg.data.patch_size == 128
    assert cfg.data.lol_version == "v2"


def test_variant_flags():
    assert not ModelConfig(variant="A").uses_illumination
    assert ModelConfig(variant="B").uses_illumination
    assert ModelConfig(variant="C", edge_loss_weight=0.1).uses_illumination


def test_variant_c_requires_edge_loss():
    with pytest.raises(ValueError, match="edge_loss_weight"):
        ModelConfig(variant="C", edge_loss_weight=0.0)


def test_edge_loss_only_for_c():
    with pytest.raises(ValueError, match="variante C"):
        ModelConfig(variant="B", edge_loss_weight=0.1)


def test_unknown_variant():
    with pytest.raises(ValueError):
        ModelConfig(variant="Z")


def test_roundtrip_dict():
    cfg = ExperimentConfig(name="x", model=ModelConfig(variant="B"))
    again = ExperimentConfig.from_dict(cfg.to_dict())
    assert again == cfg
