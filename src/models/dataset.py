"""Image validation, preprocessing, splitting, and PyTorch dataset utilities."""

from __future__ import annotations

import csv
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PROJECT_ROOT,
    VALID_IMAGE_EXTENSIONS,
    DataConfig,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ImageRecord:
    """Metadata for a validated image sample."""

    filepath: Path
    label: int
    class_name: str


@dataclass(frozen=True)
class SplitBundle:
    """Container holding train, validation, and test image records."""

    train: list[ImageRecord]
    val: list[ImageRecord]
    test: list[ImageRecord]
    class_names: list[str]


def validate_image_file(image_path: Path) -> bool:
    """Return True if ``image_path`` exists and decodes cleanly as an RGB image."""
    if not image_path.is_file():
        logger.warning("Missing image file: %s", image_path)
        return False

    try:
        with Image.open(image_path) as img:
            img.verify()
        # Re-open after verify() because Pillow requires a fresh handle to decode pixels.
        with Image.open(image_path) as img:
            img.convert("RGB").load()
        return True
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        logger.warning("Skipping corrupted or unreadable image %s (%s)", image_path, exc)
        return False


def preprocess_pil_image(
    image: Image.Image,
    image_size: tuple[int, int] = (224, 224),
) -> Image.Image:
    """Convert a PIL image to RGB and resize it to ``image_size``."""
    rgb_image = image.convert("RGB")
    if rgb_image.size != (image_size[1], image_size[0]):
        rgb_image = rgb_image.resize((image_size[1], image_size[0]), Image.Resampling.BILINEAR)
    return rgb_image


def discover_labeled_images(
    data_dir: Path,
    valid_extensions: tuple[str, ...] = VALID_IMAGE_EXTENSIONS,
    expected_classes: Sequence[str] | None = None,
) -> tuple[list[ImageRecord], list[str], list[Path]]:
    """Scan ``data_dir/<class_name>/`` folders and validate readable image files.

    Args:
        data_dir: Root directory containing one subdirectory per class.
        valid_extensions: Allowed lowercase image filename suffixes.
        expected_classes: Optional explicit ordered list of class folder names.
            When omitted, class names are discovered from sorted subdirectories.

    Returns:
        Tuple of ``(valid_records, class_names, corrupted_paths)``.
    """
    if not data_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: {data_dir}. "
            "Place class subdirectories under data/raw/<class_name>/."
        )

    normalized_exts = {ext.lower() for ext in valid_extensions}
    discovered_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())

    if expected_classes is not None:
        class_names = list(expected_classes)
        missing_dirs = [name for name in class_names if not (data_dir / name).is_dir()]
        if missing_dirs:
            raise FileNotFoundError(
                f"Expected class directories missing in {data_dir}: {missing_dirs}"
            )
    else:
        class_names = [p.name for p in discovered_dirs]

    if not class_names:
        raise ValueError(
            f"No class subdirectories found in {data_dir}. "
            "Expected structure: data/raw/<class_name>/<image_file>."
        )

    records: list[ImageRecord] = []
    corrupted_paths: list[Path] = []

    for label_idx, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        candidate_files = sorted(
            p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in normalized_exts
        )
        for image_path in candidate_files:
            if validate_image_file(image_path):
                records.append(
                    ImageRecord(
                        filepath=image_path.resolve(),
                        label=label_idx,
                        class_name=class_name,
                    )
                )
            else:
                corrupted_paths.append(image_path.resolve())

    if not records:
        raise ValueError(f"No valid readable images were found under {data_dir}.")

    logger.info(
        "Discovered %d valid images across %d classes (%d corrupted/skipped).",
        len(records),
        len(class_names),
        len(corrupted_paths),
    )
    return records, class_names, corrupted_paths


def _can_stratify(labels: Sequence[int], n_splits: int = 2) -> bool:
    """Return True if every label appears at least ``n_splits`` times."""
    if not labels:
        return False
    counts: dict[int, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    return len(counts) > 1 and all(count >= n_splits for count in counts.values())


def create_splits(
    records: Sequence[ImageRecord],
    class_names: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> SplitBundle:
    """Create reproducible train/validation/test splits from image records.

    Uses stratified splitting when class counts allow; otherwise falls back to
    seeded random splitting with a warning.
    """
    if not records:
        raise ValueError("Cannot split an empty list of image records.")

    ratio_sum = train_ratio + val_ratio + test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            f"Split ratios must sum to 1.0 (got {train_ratio} + {val_ratio} + {test_ratio} = {ratio_sum})."
        )
    if train_ratio <= 0 or val_ratio <= 0 or test_ratio <= 0:
        raise ValueError("train_ratio, val_ratio, and test_ratio must all be positive.")

    record_list = list(records)
    labels = [r.label for r in record_list]
    stratify_first = labels if _can_stratify(labels, n_splits=2) else None
    if stratify_first is None:
        logger.warning(
            "Insufficient per-class sample counts for stratified split; using unstratified split."
        )

    temp_ratio = val_ratio + test_ratio
    train_records, temp_records = train_test_split(
        record_list,
        test_size=temp_ratio,
        random_state=random_seed,
        stratify=stratify_first,
    )

    temp_labels = [r.label for r in temp_records]
    stratify_second = temp_labels if _can_stratify(temp_labels, n_splits=2) else None
    if stratify_second is None and stratify_first is not None:
        logger.warning(
            "Insufficient per-class samples in val+test pool for stratified split; "
            "falling back to unstratified val/test split."
        )

    relative_test_ratio = test_ratio / temp_ratio
    val_records, test_records = train_test_split(
        temp_records,
        test_size=relative_test_ratio,
        random_state=random_seed,
        stratify=stratify_second,
    )

    return SplitBundle(
        train=train_records,
        val=val_records,
        test=test_records,
        class_names=list(class_names),
    )


def save_split_manifest(
    splits: SplitBundle,
    manifest_path: Path,
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Persist train/val/test split assignments to a CSV manifest."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    root_resolved = project_root.resolve()

    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["split", "filepath", "label", "class_name"],
        )
        writer.writeheader()
        for split_name, subset in (
            ("train", splits.train),
            ("val", splits.val),
            ("test", splits.test),
        ):
            for rec in subset:
                try:
                    stored_path = rec.filepath.resolve().relative_to(root_resolved).as_posix()
                except ValueError:
                    stored_path = str(rec.filepath.resolve())
                writer.writerow(
                    {
                        "split": split_name,
                        "filepath": stored_path,
                        "label": rec.label,
                        "class_name": rec.class_name,
                    }
                )

    logger.info("Saved split manifest to %s", manifest_path)
    return manifest_path


def load_split_manifest(
    manifest_path: Path,
    project_root: Path = PROJECT_ROOT,
) -> SplitBundle:
    """Load an existing train/val/test CSV manifest into a ``SplitBundle``."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest not found: {manifest_path}")

    buckets: dict[str, list[ImageRecord]] = {"train": [], "val": [], "test": []}
    label_to_class: dict[int, str] = {}

    with manifest_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            split_name = row["split"]
            if split_name not in buckets:
                raise ValueError(f"Invalid split name '{split_name}' in {manifest_path}")
            raw_path = Path(row["filepath"])
            resolved_path = raw_path if raw_path.is_absolute() else (project_root / raw_path).resolve()
            label = int(row["label"])
            class_name = row["class_name"]
            label_to_class[label] = class_name
            buckets[split_name].append(
                ImageRecord(filepath=resolved_path, label=label, class_name=class_name)
            )

    class_names = [label_to_class[idx] for idx in sorted(label_to_class)]
    return SplitBundle(
        train=buckets["train"],
        val=buckets["val"],
        test=buckets["test"],
        class_names=class_names,
    )


def prepare_or_load_splits(
    raw_dir: Path,
    manifest_path: Path,
    data_config: DataConfig,
    project_root: Path = PROJECT_ROOT,
    force_resplit: bool = False,
) -> SplitBundle:
    """Load cached split manifest or discover images and write a fresh split."""
    if manifest_path.is_file() and not force_resplit:
        logger.info("Loading existing split manifest from %s", manifest_path)
        return load_split_manifest(manifest_path, project_root=project_root)

    records, class_names, _ = discover_labeled_images(
        data_dir=raw_dir,
        valid_extensions=data_config.valid_extensions,
        expected_classes=data_config.expected_classes,
    )
    splits = create_splits(
        records=records,
        class_names=class_names,
        train_ratio=data_config.train_ratio,
        val_ratio=data_config.val_ratio,
        test_ratio=data_config.test_ratio,
        random_seed=data_config.random_seed,
    )
    save_split_manifest(splits, manifest_path=manifest_path, project_root=project_root)
    return splits


def build_transforms(
    image_size: tuple[int, int] = (224, 224),
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    is_train: bool = False,
) -> transforms.Compose:
    """Create torchvision preprocessing and augmentation transforms."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize(image_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.2),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )

    return transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class RiceLeafDataset(Dataset[tuple[torch.Tensor, int]]):
    """PyTorch Dataset returning normalized image tensors and integer class labels."""

    def __init__(
        self,
        records: Sequence[ImageRecord],
        transform: Callable[[Image.Image], torch.Tensor] | None = None,
    ) -> None:
        self.records = list(records)
        self.transform = transform or build_transforms(is_train=False)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        record = self.records[idx]
        try:
            with Image.open(record.filepath) as img:
                rgb_image = img.convert("RGB")
                tensor = self.transform(rgb_image)
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise RuntimeError(f"Failed to load image at index {idx}: {record.filepath}") from exc
        return tensor, record.label


def build_dataloaders(
    splits: SplitBundle,
    image_size: tuple[int, int] = (224, 224),
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
    batch_size: int = 32,
    num_workers: int = 0,
    seed: int = 42,
) -> dict[str, DataLoader[tuple[torch.Tensor, int]]]:
    """Build PyTorch DataLoaders for train, validation, and test splits."""
    train_tfms = build_transforms(image_size=image_size, mean=mean, std=std, is_train=True)
    eval_tfms = build_transforms(image_size=image_size, mean=mean, std=std, is_train=False)

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_ds = RiceLeafDataset(splits.train, transform=train_tfms)
    val_ds = RiceLeafDataset(splits.val, transform=eval_tfms)
    test_ds = RiceLeafDataset(splits.test, transform=eval_tfms)

    return {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            generator=generator,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
        "test": DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        ),
    }
