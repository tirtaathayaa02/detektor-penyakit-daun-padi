"""Transfer learning CNN training pipeline using PyTorch and torchvision."""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torchvision import models

from src.config import (
    CVTrainConfig,
    DataConfig,
    PathConfig,
    configure_logging,
    set_seed,
)
from src.evaluation.evaluate import compute_classification_metrics, save_predictions_csv
from src.models.dataset import (
    SplitBundle,
    build_dataloaders,
    prepare_or_load_splits,
)

logger = logging.getLogger(__name__)


def _replace_head_resnet(model: nn.Module, num_classes: int, dropout: float) -> None:
    in_features = model.fc.in_features
    model.fc = (
        nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        if dropout > 0
        else nn.Linear(in_features, num_classes)
    )


def _replace_head_classifier_last(model: nn.Module, num_classes: int, dropout: float) -> None:
    last_idx = len(model.classifier) - 1
    in_features = model.classifier[last_idx].in_features
    model.classifier[last_idx] = (
        nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, num_classes))
        if dropout > 0
        else nn.Linear(in_features, num_classes)
    )


_BACKBONE_SPECS: dict[
    str,
    tuple[Callable[..., nn.Module], Any, Callable[[nn.Module, int, float], None]],
] = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT, _replace_head_resnet),
    "mobilenet_v3_small": (
        models.mobilenet_v3_small,
        models.MobileNet_V3_Small_Weights.DEFAULT,
        _replace_head_classifier_last,
    ),
    "efficientnet_b0": (
        models.efficientnet_b0,
        models.EfficientNet_B0_Weights.DEFAULT,
        _replace_head_classifier_last,
    ),
}


def build_cv_model(
    backbone: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.2,
) -> nn.Module:
    """Instantiate a torchvision CNN backbone with a custom classification head."""
    if backbone not in _BACKBONE_SPECS:
        raise ValueError(
            f"Unsupported backbone '{backbone}'. Choose from: {sorted(_BACKBONE_SPECS)}"
        )

    builder, weights_enum, head_replacer = _BACKBONE_SPECS[backbone]
    weights = weights_enum if pretrained else None

    if pretrained and "TORCH_HOME" not in os.environ:
        cache_dir = PathConfig().artifacts_dir / ".torch_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["TORCH_HOME"] = str(cache_dir)
        torch.hub.set_dir(str(cache_dir))

    try:
        model = builder(weights=weights)
    except Exception as exc:  # pragma: no cover - fallback when weights cannot be downloaded
        if not pretrained:
            raise
        logger.warning(
            "Could not load pretrained weights for %s (%s); initializing randomly.",
            backbone,
            exc,
        )
        model = builder(weights=None)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    head_replacer(model, num_classes, dropout)
    return model


def resolve_device(device_pref: str = "auto") -> torch.device:
    """Resolve 'auto', 'cpu', or 'cuda' into a torch.device."""
    if device_pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_pref)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Run one training or evaluation epoch over ``loader``."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_targets.append(targets.detach().cpu().numpy())
            all_preds.append(preds.detach().cpu().numpy())
            all_probs.append(probs.detach().cpu().numpy())

    avg_loss = total_loss / max(total_samples, 1)
    y_true = np.concatenate(all_targets, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    probs_arr = np.concatenate(all_probs, axis=0)
    return avg_loss, y_true, y_pred, probs_arr


def train_cv_model(
    splits: SplitBundle,
    data_config: DataConfig,
    cv_config: CVTrainConfig,
    output_dir: Path,
) -> dict[str, Any]:
    """Train a transfer learning CNN and evaluate the best checkpoint on test data."""
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cv_config.device)
    logger.info("Training CV model (%s) on device: %s", cv_config.backbone, device)

    loaders = build_dataloaders(
        splits=splits,
        image_size=data_config.image_size,
        mean=data_config.mean,
        std=data_config.std,
        batch_size=cv_config.batch_size,
        num_workers=cv_config.num_workers,
        seed=cv_config.random_seed,
    )

    model = build_cv_model(
        backbone=cv_config.backbone,
        num_classes=len(splits.class_names),
        pretrained=cv_config.pretrained,
        freeze_backbone=cv_config.freeze_backbone,
        dropout=cv_config.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(
        trainable_params,
        lr=cv_config.learning_rate,
        weight_decay=cv_config.weight_decay,
    )
    scheduler = ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    best_val_f1 = -1.0
    epochs_without_improvement = 0
    best_checkpoint_path = output_dir / "best_model.pt"
    history: list[dict[str, Any]] = []

    for epoch in range(1, cv_config.epochs + 1):
        train_loss, y_train, pred_train, _ = _run_epoch(
            model, loaders["train"], criterion, device, optimizer=optimizer
        )
        val_loss, y_val, pred_val, _ = _run_epoch(
            model, loaders["val"], criterion, device, optimizer=None
        )

        train_metrics = compute_classification_metrics(y_train, pred_train)
        val_metrics = compute_classification_metrics(
            y_val, pred_val, class_names=splits.class_names
        )
        scheduler.step(val_metrics["f1_macro"])

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "train_accuracy": round(train_metrics["accuracy"], 6),
            "val_accuracy": round(val_metrics["accuracy"], 6),
            "val_f1_macro": round(val_metrics["f1_macro"], 6),
        }
        history.append(epoch_record)
        logger.info(
            "Epoch %d/%d | train_loss=%.4f val_loss=%.4f val_acc=%.4f val_f1=%.4f",
            epoch,
            cv_config.epochs,
            train_loss,
            val_loss,
            val_metrics["accuracy"],
            val_metrics["f1_macro"],
        )

        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            epochs_without_improvement = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "backbone": cv_config.backbone,
                "class_names": splits.class_names,
                "image_size": list(data_config.image_size),
                "mean": list(data_config.mean),
                "std": list(data_config.std),
                "dropout": cv_config.dropout,
                "best_epoch": epoch,
                "best_val_metrics": val_metrics,
            }
            torch.save(checkpoint, best_checkpoint_path)
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= cv_config.early_stopping_patience:
                logger.info(
                    "Early stopping triggered after %d epochs without val F1 improvement.",
                    cv_config.early_stopping_patience,
                )
                break

    # Load best checkpoint before final held-out test evaluation.
    best_state = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model_state_dict"])

    test_loss, y_test, pred_test, probs_test = _run_epoch(
        model, loaders["test"], criterion, device, optimizer=None
    )
    test_metrics = compute_classification_metrics(
        y_test, pred_test, class_names=splits.class_names
    )
    logger.info(
        "Best CV Test Loss: %.4f | Test Accuracy: %.4f | Test Macro F1: %.4f",
        test_loss,
        test_metrics["accuracy"],
        test_metrics["f1_macro"],
    )

    history_path = output_dir / "cv_history.json"
    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    metrics_payload = {
        "model_name": f"cv_{cv_config.backbone}",
        "class_names": splits.class_names,
        "best_epoch": best_state["best_epoch"],
        "split_sizes": {
            "train": len(splits.train),
            "val": len(splits.val),
            "test": len(splits.test),
        },
        "val_metrics": best_state["best_val_metrics"],
        "test_loss": float(test_loss),
        "test_metrics": test_metrics,
    }
    metrics_path = output_dir / "cv_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    predictions_path = output_dir / "cv_predictions.csv"
    save_predictions_csv(
        output_path=predictions_path,
        records=splits.test,
        y_true=y_test,
        y_pred=pred_test,
        probs=probs_test,
        class_names=splits.class_names,
    )

    logger.info("Saved CV training artifacts to %s", output_dir)
    return metrics_payload


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for CV model training."""
    paths = PathConfig()
    defaults = CVTrainConfig()
    parser = argparse.ArgumentParser(description="Train transfer-learning CNN for rice leaf disease.")
    parser.add_argument("--raw-dir", type=Path, default=paths.raw_data_dir)
    parser.add_argument("--manifest", type=Path, default=paths.splits_manifest_path)
    parser.add_argument("--output-dir", type=Path, default=paths.cv_dir)
    parser.add_argument(
        "--backbone",
        type=str,
        default=defaults.backbone,
        choices=sorted(_BACKBONE_SPECS),
    )
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--lr", type=float, default=defaults.learning_rate)
    parser.add_argument("--weight-decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--freeze-backbone", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--num-workers", type=int, default=defaults.num_workers)
    parser.add_argument("--device", type=str, default=defaults.device)
    parser.add_argument("--seed", type=int, default=defaults.random_seed)
    parser.add_argument("--force-resplit", action="store_true")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for CV model training."""
    configure_logging()
    args = parse_args()
    set_seed(args.seed)

    paths = PathConfig()
    paths.ensure_output_dirs()
    data_cfg = DataConfig(random_seed=args.seed)
    cv_cfg = CVTrainConfig(
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        freeze_backbone=args.freeze_backbone,
        dropout=args.dropout,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        random_seed=args.seed,
        device=args.device,
    )

    splits = prepare_or_load_splits(
        raw_dir=args.raw_dir,
        manifest_path=args.manifest,
        data_config=data_cfg,
        project_root=paths.project_root,
        force_resplit=args.force_resplit,
    )
    train_cv_model(
        splits=splits,
        data_config=data_cfg,
        cv_config=cv_cfg,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
