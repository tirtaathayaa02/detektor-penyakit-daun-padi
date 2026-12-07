"""Classical ML baseline training pipeline using color and texture features."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    BaselineConfig,
    DataConfig,
    PathConfig,
    configure_logging,
    set_seed,
)
from src.evaluation.evaluate import compute_classification_metrics, save_predictions_csv
from src.models.dataset import (
    ImageRecord,
    SplitBundle,
    prepare_or_load_splits,
    preprocess_pil_image,
)

logger = logging.getLogger(__name__)


def _normalized_histogram(channel: np.ndarray, bins: int, value_range: tuple[float, float]) -> np.ndarray:
    """Compute a normalized 1D histogram for a single image channel."""
    hist, _ = np.histogram(channel, bins=bins, range=value_range)
    total = float(hist.sum())
    if total > 0:
        return (hist / total).astype(np.float32)
    return hist.astype(np.float32)


def extract_features_from_image(
    image: Image.Image,
    config: BaselineConfig | None = None,
) -> np.ndarray:
    """Extract a fixed-length vector of color, spatial, and edge features.

    Features included:
    - Normalized RGB channel histograms
    - Normalized HSV channel histograms (captures yellowing/chlorosis and lesions)
    - Spatial grid RGB mean and standard deviation
    - Grayscale gradient-magnitude histogram and summary statistics
    """
    cfg = config or BaselineConfig()
    resized = preprocess_pil_image(image, image_size=cfg.image_size)

    rgb = np.asarray(resized, dtype=np.float32) / 255.0
    hsv = np.asarray(resized.convert("HSV"), dtype=np.float32) / 255.0
    gray = np.asarray(resized.convert("L"), dtype=np.float32) / 255.0

    features: list[np.ndarray] = []

    # 1. Color histograms in RGB and HSV spaces.
    for space in (rgb, hsv):
        for ch in range(3):
            features.append(_normalized_histogram(space[:, :, ch], cfg.color_bins, (0.0, 1.0)))

    # 2. Coarse spatial grid color statistics.
    height, width, _ = rgb.shape
    row_splits = np.array_split(np.arange(height), cfg.spatial_grid)
    col_splits = np.array_split(np.arange(width), cfg.spatial_grid)
    grid_stats: list[float] = []
    for r_idx in row_splits:
        for c_idx in col_splits:
            patch = rgb[np.ix_(r_idx, c_idx)]
            grid_stats.extend(patch.mean(axis=(0, 1)).tolist())
            grid_stats.extend(patch.std(axis=(0, 1)).tolist())
    features.append(np.asarray(grid_stats, dtype=np.float32))

    # 3. Edge / lesion texture summary via finite differences.
    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    grad_mag = np.sqrt(gx**2 + gy**2)
    features.append(_normalized_histogram(grad_mag, cfg.edge_bins, (0.0, 1.5)))
    features.append(
        np.asarray([float(grad_mag.mean()), float(grad_mag.std())], dtype=np.float32)
    )

    return np.concatenate(features, axis=0).astype(np.float32)


def build_feature_matrix(
    records: Sequence[ImageRecord],
    config: BaselineConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature matrix X and label vector y for a sequence of ImageRecords."""
    x_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    for rec in records:
        with Image.open(rec.filepath) as img:
            x_rows.append(extract_features_from_image(img, config=config))
        y_rows.append(rec.label)
    return np.vstack(x_rows), np.asarray(y_rows, dtype=np.int64)


def build_baseline_estimator(config: BaselineConfig) -> Pipeline:
    """Create a scikit-learn preprocessing and classification pipeline."""
    estimators = {
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=config.n_estimators,
            max_depth=config.max_depth,
            random_state=config.random_seed,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "logreg": lambda: LogisticRegression(
            max_iter=1000,
            random_state=config.random_seed,
            class_weight="balanced",
        ),
    }
    if config.classifier_type not in estimators:
        raise ValueError(
            f"Unsupported baseline classifier '{config.classifier_type}'. "
            f"Choose from: {sorted(estimators)}"
        )

    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", estimators[config.classifier_type]()),
        ]
    )


def train_and_evaluate_baseline(
    splits: SplitBundle,
    baseline_config: BaselineConfig,
    output_dir: Path,
) -> dict[str, Any]:
    """Train the baseline model, log validation/test metrics, and persist artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Extracting features for %d training images...", len(splits.train))
    x_train, y_train = build_feature_matrix(splits.train, baseline_config)
    x_val, y_val = build_feature_matrix(splits.val, baseline_config)
    x_test, y_test = build_feature_matrix(splits.test, baseline_config)

    estimator = build_baseline_estimator(baseline_config)
    logger.info("Fitting baseline classifier (%s)...", baseline_config.classifier_type)
    estimator.fit(x_train, y_train)

    val_pred = estimator.predict(x_val)
    test_pred = estimator.predict(x_test)
    test_probs = estimator.predict_proba(x_test)

    val_metrics = compute_classification_metrics(y_val, val_pred, class_names=splits.class_names)
    test_metrics = compute_classification_metrics(y_test, test_pred, class_names=splits.class_names)

    logger.info(
        "Baseline Val Accuracy: %.4f | Val Macro F1: %.4f",
        val_metrics["accuracy"],
        val_metrics["f1_macro"],
    )
    logger.info(
        "Baseline Test Accuracy: %.4f | Test Macro F1: %.4f",
        test_metrics["accuracy"],
        test_metrics["f1_macro"],
    )

    model_bundle = {
        "pipeline": estimator,
        "class_names": splits.class_names,
        "baseline_config": baseline_config,
    }
    model_path = output_dir / "baseline_model.joblib"
    joblib.dump(model_bundle, model_path)

    metrics_payload = {
        "model_name": f"baseline_{baseline_config.classifier_type}",
        "class_names": splits.class_names,
        "num_features": int(x_train.shape[1]),
        "split_sizes": {
            "train": len(splits.train),
            "val": len(splits.val),
            "test": len(splits.test),
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
    }
    metrics_path = output_dir / "baseline_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    predictions_path = output_dir / "baseline_predictions.csv"
    save_predictions_csv(
        output_path=predictions_path,
        records=splits.test,
        y_true=y_test,
        y_pred=test_pred,
        probs=test_probs,
        class_names=splits.class_names,
    )

    logger.info("Saved baseline artifacts to %s", output_dir)
    return metrics_payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for baseline training."""
    paths = PathConfig()
    defaults = BaselineConfig()
    parser = argparse.ArgumentParser(description="Train classical ML baseline for rice leaf disease.")
    parser.add_argument("--raw-dir", type=Path, default=paths.raw_data_dir)
    parser.add_argument("--manifest", type=Path, default=paths.splits_manifest_path)
    parser.add_argument("--output-dir", type=Path, default=paths.baseline_dir)
    parser.add_argument(
        "--classifier",
        type=str,
        default=defaults.classifier_type,
        choices=["random_forest", "logreg"],
    )
    parser.add_argument("--n-estimators", type=int, default=defaults.n_estimators)
    parser.add_argument("--seed", type=int, default=defaults.random_seed)
    parser.add_argument("--force-resplit", action="store_true")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for training and evaluating the baseline pipeline."""
    configure_logging()
    args = parse_args()
    set_seed(args.seed)

    paths = PathConfig()
    paths.ensure_output_dirs()
    data_cfg = DataConfig(random_seed=args.seed)
    baseline_cfg = BaselineConfig(
        classifier_type=args.classifier,
        n_estimators=args.n_estimators,
        random_seed=args.seed,
    )

    splits = prepare_or_load_splits(
        raw_dir=args.raw_dir,
        manifest_path=args.manifest,
        data_config=data_cfg,
        project_root=paths.project_root,
        force_resplit=args.force_resplit,
    )
    train_and_evaluate_baseline(splits=splits, baseline_config=baseline_cfg, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
