"""Model evaluation, confusion matrix plotting, and baseline-vs-CV comparison."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import PathConfig, configure_logging
from src.models.dataset import ImageRecord

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Compute standard classification metrics and optional per-class breakdown."""
    acc = float(accuracy_score(y_true, y_pred))
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    labels = list(range(len(class_names))) if class_names else None
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    metrics: dict[str, Any] = {
        "accuracy": acc,
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "f1_weighted": float(f1_weighted),
        "num_samples": int(len(y_true)),
        "confusion_matrix": cm.tolist(),
    }

    if class_names:
        metrics["per_class_report"] = classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=list(class_names),
            output_dict=True,
            zero_division=0,
        )

    return metrics


def save_predictions_csv(
    output_path: Path,
    records: Sequence[ImageRecord],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    class_names: Sequence[str],
) -> Path:
    """Save per-sample test predictions using a shared schema across models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prob_columns = [f"prob_{name}" for name in class_names]
    fieldnames = ["filepath", "y_true", "y_pred", "true_class", "pred_class", *prob_columns]

    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec, true_idx, pred_idx, row_probs in zip(records, y_true, y_pred, probs):
            row: dict[str, Any] = {
                "filepath": str(rec.filepath),
                "y_true": int(true_idx),
                "y_pred": int(pred_idx),
                "true_class": class_names[int(true_idx)],
                "pred_class": class_names[int(pred_idx)],
            }
            for col_name, prob_val in zip(prob_columns, row_probs):
                row[col_name] = round(float(prob_val), 6)
            writer.writerow(row)

    return output_path


def load_predictions_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load ground-truth labels, predicted labels, and class names from CSV."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Predictions file not found: {csv_path}")

    y_true: list[int] = []
    y_pred: list[int] = []
    idx_to_class: dict[int, str] = {}

    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames or []
        prob_classes = [col[len("prob_") :] for col in fieldnames if col.startswith("prob_")]

        for row in reader:
            true_idx = int(row["y_true"])
            pred_idx = int(row["y_pred"])
            y_true.append(true_idx)
            y_pred.append(pred_idx)
            if "true_class" in row and row["true_class"]:
                idx_to_class[true_idx] = row["true_class"]
            if "pred_class" in row and row["pred_class"]:
                idx_to_class[pred_idx] = row["pred_class"]

    if prob_classes:
        class_names = prob_classes
    else:
        class_names = [idx_to_class[i] for i in sorted(idx_to_class)]

    return np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64), class_names


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    title: str,
    output_path: Path,
) -> Path:
    """Render and save a labeled confusion matrix PNG."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(max(6, len(class_names) * 1.4), max(5, len(class_names) * 1.2)))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=35, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(title)

    threshold = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > threshold else "black"
            ax.text(j, i, str(int(cm[i, j])), ha="center", va="center", color=color)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def _write_comparison_outputs(
    results: dict[str, dict[str, Any]],
    output_dir: Path,
) -> None:
    """Write comparison JSON, CSV table, and markdown evaluation summary."""
    summary_json_path = output_dir / "comparison_summary.json"
    summary_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    csv_path = output_dir / "comparison_table.csv"
    metric_keys = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
        "num_samples",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", *metric_keys])
        writer.writeheader()
        for model_name, payload in results.items():
            row = {"model": model_name, **{k: round(float(payload[k]), 6) for k in metric_keys}}
            row["num_samples"] = int(payload["num_samples"])
            writer.writerow(row)

    md_lines = [
        "# Model Evaluation Report",
        "",
        "| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Samples |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model_name, payload in results.items():
        md_lines.append(
            f"| {model_name} | {payload['accuracy']:.4f} | "
            f"{payload['precision_macro']:.4f} | {payload['recall_macro']:.4f} | "
            f"{payload['f1_macro']:.4f} | {payload['num_samples']} |"
        )
    md_lines.append("")
    (output_dir / "evaluation_report.md").write_text("\n".join(md_lines), encoding="utf-8")


def evaluate_models(
    baseline_preds_path: Path | None,
    cv_preds_path: Path | None,
    output_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Evaluate available prediction files and generate comparison artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    candidates: list[tuple[str, Path | None]] = [
        ("baseline", baseline_preds_path),
        ("cv", cv_preds_path),
    ]

    results: dict[str, dict[str, Any]] = {}
    for model_label, pred_path in candidates:
        if pred_path is None or not pred_path.is_file():
            logger.info("Skipping %s evaluation (predictions file not found: %s).", model_label, pred_path)
            continue

        y_true, y_pred, class_names = load_predictions_csv(pred_path)
        metrics = compute_classification_metrics(y_true, y_pred, class_names=class_names)
        results[model_label] = metrics

        cm_array = np.asarray(metrics["confusion_matrix"], dtype=np.int64)
        plot_path = output_dir / f"{model_label}_confusion_matrix.png"
        plot_confusion_matrix(
            cm=cm_array,
            class_names=class_names,
            title=f"{model_label.replace('_', ' ').title()} Confusion Matrix",
            output_path=plot_path,
        )
        logger.info(
            "%s | Accuracy=%.4f | Macro F1=%.4f | Confusion matrix saved to %s",
            model_label,
            metrics["accuracy"],
            metrics["f1_macro"],
            plot_path,
        )

    if not results:
        raise FileNotFoundError(
            "No prediction CSV files were found to evaluate. "
            "Run baseline and/or CV training first."
        )

    _write_comparison_outputs(results, output_dir=output_dir)
    logger.info("Saved evaluation comparison artifacts to %s", output_dir)
    return results


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for model evaluation."""
    paths = PathConfig()
    parser = argparse.ArgumentParser(description="Evaluate baseline and CV rice leaf models.")
    parser.add_argument(
        "--baseline-preds",
        type=Path,
        default=paths.baseline_dir / "baseline_predictions.csv",
    )
    parser.add_argument(
        "--cv-preds",
        type=Path,
        default=paths.cv_dir / "cv_predictions.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=paths.evaluation_dir)
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for evaluating trained models."""
    configure_logging()
    args = parse_args()
    evaluate_models(
        baseline_preds_path=args.baseline_preds,
        cv_preds_path=args.cv_preds,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
