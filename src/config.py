"""Centralized configuration, paths, hyperparameters, and seed utilities."""

from __future__ import annotations

import logging
import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ImageNet channel statistics used by torchvision pretrained backbones.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

VALID_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass(frozen=True)
class PathConfig:
    """Filesystem locations for data, checkpoints, and evaluation reports."""

    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    splits_manifest_path: Path = PROJECT_ROOT / "data" / "processed" / "splits_manifest.csv"
    artifacts_dir: Path = PROJECT_ROOT / "artifacts"
    baseline_dir: Path = PROJECT_ROOT / "artifacts" / "baseline"
    cv_dir: Path = PROJECT_ROOT / "artifacts" / "cv"
    evaluation_dir: Path = PROJECT_ROOT / "artifacts" / "evaluation"

    def ensure_output_dirs(self) -> None:
        """Create processed data and artifact output directories if missing."""
        for directory in (
            self.processed_data_dir,
            self.artifacts_dir,
            self.baseline_dir,
            self.cv_dir,
            self.evaluation_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class DataConfig:
    """Dataset preprocessing and splitting configuration.

    Set ``expected_classes`` to an explicit ordered sequence once the team
    finalizes the target disease taxonomy, or leave ``None`` to infer sorted
    class names dynamically from ``data/raw/`` subdirectories.
    """

    image_size: tuple[int, int] = (224, 224)
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_seed: int = 42
    valid_extensions: tuple[str, ...] = VALID_IMAGE_EXTENSIONS
    expected_classes: tuple[str, ...] | None = None


@dataclass(frozen=True)
class BaselineConfig:
    """Feature extraction and classical ML baseline hyperparameters."""

    image_size: tuple[int, int] = (128, 128)
    color_bins: int = 16
    spatial_grid: int = 4
    edge_bins: int = 8
    classifier_type: str = "random_forest"
    n_estimators: int = 200
    max_depth: int | None = None
    random_seed: int = 42


@dataclass(frozen=True)
class CVTrainConfig:
    """Transfer learning CNN training hyperparameters."""

    backbone: str = "resnet18"
    pretrained: bool = True
    freeze_backbone: bool = False
    dropout: float = 0.2
    batch_size: int = 32
    epochs: int = 15
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    early_stopping_patience: int = 5
    num_workers: int = 0
    random_seed: int = 42
    device: str = "auto"


@dataclass(frozen=True)
class ProjectConfig:
    """Aggregate configuration object shared across pipeline modules."""

    paths: PathConfig = field(default_factory=PathConfig)
    data: DataConfig = field(default_factory=DataConfig)
    baseline: BaselineConfig = field(default_factory=BaselineConfig)
    cv: CVTrainConfig = field(default_factory=CVTrainConfig)


def configure_logging(level: int = logging.INFO) -> None:
    """Configure consistent console logging across CLI scripts."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass
