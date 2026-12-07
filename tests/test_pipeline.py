"""Unit and integration smoke tests for the Rice Leaf Disease Detector pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from src.baseline.train_baseline import (
    extract_features_from_image,
    train_and_evaluate_baseline,
)
from src.config import BaselineConfig, CVTrainConfig, DataConfig, set_seed
from src.evaluation.evaluate import compute_classification_metrics, evaluate_models
from src.models.dataset import (
    create_splits,
    discover_labeled_images,
    load_split_manifest,
    save_split_manifest,
    validate_image_file,
)
from src.models.predict import RiceLeafPredictor
from src.models.train_cv import build_cv_model, train_cv_model


def _create_synthetic_dataset(root_dir: Path, samples_per_class: int = 8) -> Path:
    """Create a tiny two-class synthetic RGB dataset plus one corrupted file."""
    class_colors = {
        "Healthy": (40, 160, 50),
        "Leaf_Blast": (140, 95, 45),
    }
    for class_name, base_rgb in class_colors.items():
        class_dir = root_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(samples_per_class):
            arr = np.zeros((64, 64, 3), dtype=np.uint8)
            arr[:, :, 0] = min(255, base_rgb[0] + idx * 3)
            arr[:, :, 1] = min(255, base_rgb[1] + idx * 2)
            arr[:, :, 2] = base_rgb[2]
            Image.fromarray(arr).save(class_dir / f"sample_{idx}.png")

    corrupted = root_dir / "Healthy" / "corrupted.jpg"
    corrupted.write_bytes(b"not-a-valid-image-stream")
    return root_dir


def test_validate_image_file_handles_valid_and_corrupted(tmp_path: Path) -> None:
    valid_path = tmp_path / "leaf.png"
    Image.new("RGB", (32, 32), color=(30, 140, 40)).save(valid_path)

    bad_path = tmp_path / "bad.jpg"
    bad_path.write_text("corrupted bytes", encoding="utf-8")

    assert validate_image_file(valid_path) is True
    assert validate_image_file(bad_path) is False
    assert validate_image_file(tmp_path / "missing.png") is False


def test_discover_and_reproducible_splits(tmp_path: Path) -> None:
    raw_dir = _create_synthetic_dataset(tmp_path / "raw", samples_per_class=8)
    records, class_names, corrupted = discover_labeled_images(raw_dir)

    assert class_names == ["Healthy", "Leaf_Blast"]
    assert len(records) == 16
    assert len(corrupted) == 1

    split_a = create_splits(records, class_names, random_seed=42)
    split_b = create_splits(records, class_names, random_seed=42)

    assert [r.filepath for r in split_a.train] == [r.filepath for r in split_b.train]
    assert [r.filepath for r in split_a.val] == [r.filepath for r in split_b.val]
    assert [r.filepath for r in split_a.test] == [r.filepath for r in split_b.test]

    train_set = {r.filepath for r in split_a.train}
    val_set = {r.filepath for r in split_a.val}
    test_set = {r.filepath for r in split_a.test}
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    manifest_path = tmp_path / "processed" / "splits_manifest.csv"
    save_split_manifest(split_a, manifest_path=manifest_path, project_root=tmp_path)
    loaded = load_split_manifest(manifest_path=manifest_path, project_root=tmp_path)
    assert loaded.class_names == class_names
    assert len(loaded.train) == len(split_a.train)


def test_extract_features_from_image_shape_and_finiteness() -> None:
    cfg = BaselineConfig(image_size=(64, 64), color_bins=8, spatial_grid=2, edge_bins=4)
    img = Image.new("RGB", (100, 80), color=(50, 150, 60))
    feats = extract_features_from_image(img, config=cfg)

    # 6 channels * 8 bins + (2*2*6 grid stats) + 4 edge bins + 2 edge summary stats = 78
    assert feats.shape == (78,)
    assert np.all(np.isfinite(feats))


def test_compute_classification_metrics_exact_values() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 1, 1])
    metrics = compute_classification_metrics(y_true, y_pred, class_names=["Healthy", "Blast"])

    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["confusion_matrix"] == [[1, 1], [0, 2]]
    assert "per_class_report" in metrics


def test_build_cv_model_forward_pass() -> None:
    model = build_cv_model(
        backbone="resnet18",
        num_classes=4,
        pretrained=False,
        freeze_backbone=True,
        dropout=0.1,
    )
    model.eval()
    batch = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(batch)
    assert logits.shape == (2, 4)


def test_end_to_end_smoke_baseline_cv_predict_and_evaluate(tmp_path: Path) -> None:
    set_seed(42)
    raw_dir = _create_synthetic_dataset(tmp_path / "raw", samples_per_class=8)
    records, class_names, _ = discover_labeled_images(raw_dir)
    splits = create_splits(records, class_names, random_seed=42)

    baseline_dir = tmp_path / "artifacts" / "baseline"
    baseline_cfg = BaselineConfig(image_size=(64, 64), n_estimators=10, random_seed=42)
    baseline_res = train_and_evaluate_baseline(splits, baseline_cfg, output_dir=baseline_dir)
    assert "test_metrics" in baseline_res
    assert (baseline_dir / "baseline_predictions.csv").is_file()

    cv_dir = tmp_path / "artifacts" / "cv"
    data_cfg = DataConfig(image_size=(64, 64), random_seed=42)
    cv_cfg = CVTrainConfig(
        backbone="resnet18",
        pretrained=False,
        batch_size=4,
        epochs=1,
        num_workers=0,
        device="cpu",
        random_seed=42,
    )
    cv_res = train_cv_model(splits, data_cfg, cv_cfg, output_dir=cv_dir)
    assert "test_metrics" in cv_res
    ckpt_path = cv_dir / "best_model.pt"
    assert ckpt_path.is_file()

    predictor = RiceLeafPredictor(checkpoint_path=ckpt_path, device="cpu")
    sample_result = predictor.predict_file(splits.test[0].filepath, top_k=2)
    assert sample_result.predicted_class in class_names
    assert 0.0 <= sample_result.confidence <= 1.0
    assert pytest.approx(sum(sample_result.probabilities.values()), rel=1e-4) == 1.0

    eval_dir = tmp_path / "artifacts" / "evaluation"
    comparison = evaluate_models(
        baseline_preds_path=baseline_dir / "baseline_predictions.csv",
        cv_preds_path=cv_dir / "cv_predictions.csv",
        output_dir=eval_dir,
    )
    assert set(comparison.keys()) == {"baseline", "cv"}
    assert (eval_dir / "comparison_table.csv").is_file()
    assert (eval_dir / "baseline_confusion_matrix.png").is_file()
    assert (eval_dir / "cv_confusion_matrix.png").is_file()
