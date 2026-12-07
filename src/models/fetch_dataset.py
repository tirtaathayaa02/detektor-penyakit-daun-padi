"""Automated dataset acquisition helper for Rice Leaf Disease Detector.

Downloads the public ``Project-AgML/rice_leaf_disease_classification_bd`` dataset
(CC-BY-4.0, 773 field RGB images across 6 classes) via the Hugging Face
Datasets Server HTTP API (requiring no login, API key, or PyArrow binary),
organizes images into ``data/raw/<class_name>/``, and validates every file.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import logging
import shutil
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from src.config import PathConfig, configure_logging
from src.models.dataset import validate_image_file

logger = logging.getLogger(__name__)

HF_DATASET_ID = "Project-AgML/rice_leaf_disease_classification_bd"
HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
PAGE_SIZE = 100

FOLDER_NAME_ALIASES: dict[str, str] = {
    "bacterial_leaf_blight": "bacterial_blight",
}


def _fetch_json(url: str) -> dict[str, Any]:
    """Fetch and parse a JSON payload from ``url``."""
    req = urllib.request.Request(url, headers={"User-Agent": "rice-leaf-disease-detector/1.0"})
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def _extract_label_map(payload: dict[str, Any]) -> dict[int, str]:
    """Build integer-to-class-name mapping from Datasets Server feature metadata."""
    for feature in payload.get("features", []):
        if feature.get("name") == "label":
            names = feature.get("type", {}).get("names", [])
            return {
                idx: FOLDER_NAME_ALIASES.get(str(name), str(name))
                for idx, name in enumerate(names)
            }
    raise ValueError("Could not locate 'label' feature names in dataset metadata.")


def _download_and_save_row(
    row_idx: int,
    image_url: str,
    class_dir: Path,
) -> tuple[bool, Path | None]:
    """Download a single image URL, convert to JPEG, and validate readability."""
    out_path = class_dir / f"rice_{row_idx:04d}.jpg"
    try:
        req = urllib.request.Request(
            image_url, headers={"User-Agent": "rice-leaf-disease-detector/1.0"}
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            img_bytes = response.read()
        with Image.open(io.BytesIO(img_bytes)) as pil_img:
            pil_img.convert("RGB").save(out_path, format="JPEG", quality=95)
        if validate_image_file(out_path):
            return True, out_path
        out_path.unlink(missing_ok=True)
        return False, None
    except Exception as exc:
        logger.warning("Failed downloading sample %d (%s).", row_idx, exc)
        out_path.unlink(missing_ok=True)
        return False, None


def fetch_and_prepare_dataset(
    raw_dir: Path,
    dataset_id: str = HF_DATASET_ID,
    force: bool = False,
    max_per_class: int | None = None,
    max_workers: int = 8,
) -> dict[str, int]:
    """Download, extract, and validate rice leaf images into ``raw_dir/<class>/``.

    Returns:
        Mapping of ``class_name -> valid_image_count``.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    existing_dirs = [p for p in raw_dir.iterdir() if p.is_dir()]
    if existing_dirs and not force:
        counts: dict[str, int] = {}
        for class_dir in sorted(existing_dirs):
            valid_count = sum(
                1 for f in class_dir.iterdir() if f.is_file() and validate_image_file(f)
            )
            if valid_count > 0:
                counts[class_dir.name] = valid_count
        if counts:
            logger.info("Dataset already present in %s: %s", raw_dir, counts)
            return counts

    if force:
        for class_dir in existing_dirs:
            shutil.rmtree(class_dir)

    logger.info("Querying Hugging Face dataset index for %s ...", dataset_id)
    offset = 0
    total_rows: int | None = None
    label_map: dict[int, str] | None = None
    scheduled_items: list[tuple[int, str, str]] = []
    planned_counts: dict[str, int] = {}

    while total_rows is None or offset < total_rows:
        query = urllib.parse.urlencode(
            {
                "dataset": dataset_id,
                "config": "default",
                "split": "train",
                "offset": offset,
                "length": PAGE_SIZE,
            }
        )
        payload = _fetch_json(f"{HF_ROWS_ENDPOINT}?{query}")
        if total_rows is None:
            total_rows = int(payload["num_rows_total"])
            label_map = _extract_label_map(payload)
            planned_counts = {name: 0 for name in label_map.values()}
            logger.info(
                "Found %d rows across %d classes: %s",
                total_rows,
                len(label_map),
                list(label_map.values()),
            )

        rows = payload.get("rows", [])
        if not rows:
            break

        assert label_map is not None
        for entry in rows:
            row_idx = int(entry["row_idx"])
            row = entry["row"]
            class_name = label_map[int(row["label"])]
            if max_per_class is not None and planned_counts[class_name] >= max_per_class:
                continue
            image_src = row["image"]["src"]
            planned_counts[class_name] += 1
            scheduled_items.append((row_idx, class_name, image_src))

        offset += len(rows)

    for class_name in planned_counts:
        (raw_dir / class_name).mkdir(parents=True, exist_ok=True)

    counts = {name: 0 for name in planned_counts}
    skipped = 0

    logger.info("Downloading %d images with %d worker threads...", len(scheduled_items), max_workers)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_to_class = {
            pool.submit(_download_and_save_row, row_idx, image_src, raw_dir / class_name): class_name
            for row_idx, class_name, image_src in scheduled_items
        }
        for future in as_completed(future_to_class):
            class_name = future_to_class[future]
            ok, _ = future.result()
            if ok:
                counts[class_name] += 1
            else:
                skipped += 1

    total_valid = sum(counts.values())
    logger.info(
        "Dataset ready in %s: %d valid images across %d classes (%d skipped).",
        raw_dir,
        total_valid,
        len(counts),
        skipped,
    )
    for class_name, count in sorted(counts.items()):
        logger.info("  - %s: %d images", class_name, count)
    return counts


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for dataset fetching."""
    paths = PathConfig()
    parser = argparse.ArgumentParser(
        description="Fetch and validate an open rice leaf disease image dataset."
    )
    parser.add_argument("--raw-dir", type=Path, default=paths.raw_data_dir)
    parser.add_argument("--dataset-id", type=str, default=HF_DATASET_ID)
    parser.add_argument(
        "--force", action="store_true", help="Re-download and overwrite existing folders."
    )
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for automated dataset acquisition."""
    configure_logging()
    args = parse_args()
    fetch_and_prepare_dataset(
        raw_dir=args.raw_dir,
        dataset_id=args.dataset_id,
        force=args.force,
        max_per_class=args.max_per_class,
        max_workers=args.workers,
    )


if __name__ == "__main__":
    main()
