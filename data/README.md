# Dataset Guide (`data/`)

## Expected Directory Layout

Place raw labeled rice leaf images under `data/raw/` using one subdirectory per class:

```text
data/
├── raw/
│   ├── Bacterial_Leaf_Blight/
│   │   ├── img_001.jpg
│   │   └── ...
│   ├── Brown_Spot/
│   ├── Healthy/
│   └── Leaf_Blast/
├── processed/
│   └── splits_manifest.csv   # Generated automatically by the pipeline
└── README.md
```

> **Note:** The class names above are illustrative examples. `src/models/dataset.py` automatically discovers sorted subdirectories in `data/raw/`, or you can pin an explicit canonical class list by setting `DataConfig.expected_classes` in `src/config.py` once the dataset taxonomy is finalized.

## Supported Image Formats & Validation

- Supported extensions: `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`.
- Before splitting or training, `validate_image_file()` in `src/models/dataset.py` verifies each file with Pillow (`Image.verify()` + RGB decode). Corrupted or unreadable images are logged and skipped gracefully instead of crashing training.

## Train / Validation / Test Split Policy

- Default split ratios: **70% train / 15% validation / 15% test** (`DataConfig` in `src/config.py`), seeded with `random_seed = 42` and stratified by class whenever per-class counts permit.
- Running either `python -m src.baseline.train_baseline` or `python -m src.models.train_cv` saves `data/processed/splits_manifest.csv`.
- Subsequent runs reuse `splits_manifest.csv` automatically so the classical baseline and the deep learning CV model are trained and evaluated on the **exact same** samples. Pass `--force-resplit` to regenerate the manifest after adding or removing raw images.

## Data Hygiene Checklist

- Remove exact or near-duplicate photographs before splitting so identical leaves do not leak across train and test sets.
- If multiple photos were taken of the same plant/leaf from different angles, group them in the same split before finalizing `splits_manifest.csv`.
- Verify lighting, focus, and label accuracy before freezing the benchmark split.

## Dataset Provenance (Active Benchmark Dataset)

| Field | Details |
| --- | --- |
| Dataset Source / Citation | `Project-AgML/rice_leaf_disease_classification_bd` (Hugging Face, Aman 2025 Bangladesh field images) |
| Acquisition Helper | `python -m src.models.fetch_dataset` |
| Number of Classes | 6 (`bacterial_blight`: 116, `brown_spot`: 190, `healthy`: 110, `leaf_blast`: 133, `leaf_scald`: 107, `narrow_brown_spot`: 117) |
| Total Valid Images | 773 (541 train / 116 val / 116 test in `data/processed/splits_manifest.csv`) |
| License / Usage Terms | CC-BY-4.0 |

## AI-Tool Disclosure

This data pipeline documentation and the corresponding validation/splitting starter utilities were drafted with AI coding assistance and reviewed by the project team prior to dataset ingestion.
