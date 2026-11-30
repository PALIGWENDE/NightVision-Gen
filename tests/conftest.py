from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from nightvision.config import ExperimentConfig, ModelConfig, TrainConfig


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)
    np.random.seed(0)


def tiny_model_config(variant: str = "A") -> ModelConfig:
    return ModelConfig(
        variant=variant,
        base_channels=8,
        channel_mults=(1, 2),
        attention_levels=(1,),
        dropout=0.0,
        timesteps=20,
        edge_loss_weight=0.1 if variant == "C" else 0.0,
    )


def tiny_experiment(tmp_path: Path, variant: str = "A") -> ExperimentConfig:
    return ExperimentConfig(
        name=f"tiny_{variant.lower()}",
        model=tiny_model_config(variant),
        train=TrainConfig(
            batch_size=2,
            max_steps=2,
            log_every=1,
            checkpoint_every=100,
            validate_every=1,
            mixed_precision=False,
            num_workers=0,
            output_dir=str(tmp_path / "models"),
        ),
    )


def write_image(path: Path, array: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(array, cv2.COLOR_RGB2BGR))
    return path


@pytest.fixture
def lol_v2_tree(tmp_path: Path) -> Path:
    """Fake LOL-v2 Real_captured: 4 train pairs, 2 test pairs (distinct content)."""
    root = tmp_path / "LOL-v2"
    rng = np.random.default_rng(1)
    index = 1
    for split, count in (("Train", 4), ("Test", 2)):
        for _ in range(count):
            high = rng.integers(0, 256, size=(40, 48, 3), dtype=np.uint8)
            low = (high * 0.1).astype(np.uint8)
            write_image(root / split / "Normal" / f"normal{index:05d}.png", high)
            write_image(root / split / "Low" / f"low{index:05d}.png", low)
            index += 1
    return root
