"""Inference helper and CLI for trained rice leaf disease CV checkpoints."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
import torch

from src.config import IMAGENET_MEAN, IMAGENET_STD, PathConfig, configure_logging
from src.models.dataset import build_transforms, validate_image_file
from src.models.train_cv import build_cv_model, resolve_device


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction output for a single rice leaf image."""

    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    top_k: list[tuple[str, float]]


class RiceLeafPredictor:
    """Loads a saved PyTorch checkpoint and performs single-image inference."""

    def __init__(self, checkpoint_path: Path, device: str = "auto") -> None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Model checkpoint not found: {checkpoint_path}. "
                "Train the CV model first via `python -m src.models.train_cv`."
            )

        self.checkpoint_path = checkpoint_path
        self.device = resolve_device(device)
        checkpoint: dict[str, Any] = torch.load(
            checkpoint_path, map_location=self.device, weights_only=False
        )

        self.backbone: str = checkpoint["backbone"]
        self.class_names: list[str] = list(checkpoint["class_names"])
        image_size_raw = checkpoint.get("image_size", [224, 224])
        self.image_size: tuple[int, int] = (int(image_size_raw[0]), int(image_size_raw[1]))
        mean = tuple(float(v) for v in checkpoint.get("mean", IMAGENET_MEAN))
        std = tuple(float(v) for v in checkpoint.get("std", IMAGENET_STD))
        dropout = float(checkpoint.get("dropout", 0.2))

        self.model = build_cv_model(
            backbone=self.backbone,
            num_classes=len(self.class_names),
            pretrained=False,
            dropout=dropout,
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.transform = build_transforms(
            image_size=self.image_size,
            mean=(mean[0], mean[1], mean[2]),
            std=(std[0], std[1], std[2]),
            is_train=False,
        )

    def predict_pil(self, image: Image.Image, top_k: int = 3) -> PredictionResult:
        """Predict rice leaf disease class probabilities from an in-memory PIL image."""
        rgb_image = image.convert("RGB")
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs_tensor = torch.softmax(logits, dim=1).squeeze(0).cpu()

        probs_list = probs_tensor.tolist()
        prob_map = {
            name: float(prob) for name, prob in zip(self.class_names, probs_list)
        }
        sorted_items = sorted(prob_map.items(), key=lambda item: item[1], reverse=True)
        predicted_class, confidence = sorted_items[0]

        return PredictionResult(
            predicted_class=predicted_class,
            confidence=confidence,
            probabilities=prob_map,
            top_k=sorted_items[: max(1, min(top_k, len(sorted_items)))],
        )

    def predict_file(self, image_path: Path, top_k: int = 3) -> PredictionResult:
        """Validate and predict disease class from an image file path."""
        if not validate_image_file(image_path):
            raise ValueError(f"Invalid or unreadable image file: {image_path}")

        with Image.open(image_path) as img:
            return self.predict_pil(img, top_k=top_k)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for single-image inference."""
    paths = PathConfig()
    parser = argparse.ArgumentParser(description="Run rice leaf disease prediction on an image.")
    parser.add_argument("--image", type=Path, required=True, help="Path to rice leaf image.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=paths.cv_dir / "best_model.pt",
        help="Path to trained PyTorch checkpoint.",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for single-image prediction."""
    configure_logging()
    args = parse_args()
    predictor = RiceLeafPredictor(checkpoint_path=args.checkpoint, device=args.device)
    result = predictor.predict_file(args.image, top_k=args.top_k)
    output = {
        "predicted_class": result.predicted_class,
        "confidence": round(result.confidence, 6),
        "top_k": [[cls_name, round(score, 6)] for cls_name, score in result.top_k],
        "probabilities": {k: round(v, 6) for k, v in result.probabilities.items()},
    }
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
