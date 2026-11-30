"""Chargement et validation de la configuration des expériences (règle Q9)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

VARIANTS = ("A", "B", "C")
"""A : sombre → référence ; B : A + illumination ; C : B + perte de contours."""


@dataclass(frozen=True)
class DataConfig:
    """Emplacement des données et paramètres d'échantillonnage."""

    lol_root: str = "data/raw/LOL-v2/Real_captured"
    lol_v1_root: str = "data/raw/LOL-v1"
    lol_version: str = "v2"
    exdark_images: str = "data/raw/ExDark/ExDark"
    exdark_annotations: str = "data/raw/ExDark/ExDark_Annno"
    exdark_metadata: str = "data/raw/ExDark/imageclasslist.txt"
    patch_size: int = 128
    val_fraction: float = 0.1
    exdark_subset_size: int = 1000
    seed: int = 42
    aug_rot90: bool = False
    aug_exposure: float = 0.0
    aug_noise: float = 0.0
    aug_channel_shuffle: bool = False

    def __post_init__(self) -> None:
        """Valide les paramètres de données."""
        if self.lol_version not in ("v1", "v2", "v1+v2"):
            raise ValueError(f"lol_version inconnue : {self.lol_version}")
        if not 0.0 <= self.val_fraction < 1.0:
            raise ValueError("val_fraction doit être dans [0, 1)")


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparamètres du DDPM conditionnel et de sa variante."""

    variant: str = "A"
    base_channels: int = 64
    channel_mults: tuple[int, ...] = (1, 2, 2, 4)
    attention_levels: tuple[int, ...] = (3,)
    dropout: float = 0.1
    timesteps: int = 1000
    schedule: str = "cosine"
    illumination_sigma: float = 3.0
    edge_loss_weight: float = 0.0
    exposure_loss_weight: float = 0.0

    def __post_init__(self) -> None:
        """Vérifie la cohérence entre la variante et ses composants."""
        if self.variant not in VARIANTS:
            raise ValueError(f"variante inconnue : {self.variant} (attendu {VARIANTS})")
        if self.variant == "C" and self.edge_loss_weight <= 0:
            raise ValueError("la variante C requiert edge_loss_weight > 0")
        if self.variant != "C" and self.edge_loss_weight != 0:
            raise ValueError("seule la variante C utilise la perte de contours")
        if self.exposure_loss_weight < 0:
            raise ValueError("exposure_loss_weight doit être positif ou nul")

    @property
    def uses_illumination(self) -> bool:
        """Indique si la carte d'illumination Retinex conditionne le modèle."""
        return self.variant in ("B", "C")


@dataclass(frozen=True)
class TrainConfig:
    """Paramètres d'optimisation."""

    batch_size: int = 16
    learning_rate: float = 2e-4
    max_steps: int = 100_000
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    mixed_precision: bool = True
    num_workers: int = 4
    log_every: int = 100
    checkpoint_every: int = 5_000
    checkpoint_minutes: float = 10.0  # last.pt aussi toutes les N minutes (veille, coupure)
    validate_every: int = 5_000
    val_ddim_steps: int = 10
    val_max_images: int = 70
    output_dir: str = "models"


@dataclass(frozen=True)
class SamplingConfig:
    """Paramètres de l'échantillonneur DDIM utilisé en inférence."""

    ddim_steps: int = 50
    eta: float = 0.0
    max_side: int = 768
    seed: int = 0


@dataclass(frozen=True)
class ExperimentConfig:
    """Configuration complète d'une expérience."""

    name: str
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)

    def to_dict(self) -> dict[str, Any]:
        """Sérialise la configuration (sauvegardée dans chaque checkpoint, règle D2)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ExperimentConfig:
        """Construit une configuration à partir d'un dictionnaire."""
        model_raw = dict(raw.get("model", {}))
        for key in ("channel_mults", "attention_levels"):
            if key in model_raw:
                model_raw[key] = tuple(model_raw[key])
        return cls(
            name=raw["name"],
            data=DataConfig(**raw.get("data", {})),
            model=ModelConfig(**model_raw),
            train=TrainConfig(**raw.get("train", {})),
            sampling=SamplingConfig(**raw.get("sampling", {})),
        )


def load_config(path: str | Path) -> ExperimentConfig:
    """Charge une configuration YAML."""
    with Path(path).open(encoding="utf-8") as handle:
        return ExperimentConfig.from_dict(yaml.safe_load(handle))
