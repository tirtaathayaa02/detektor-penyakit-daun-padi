# Rice Leaf Disease Detector (Project 4)

A modular, reproducible computer vision pipeline and web application for classifying rice leaf diseases from leaf photographs. The repository pairs an interpretable classical ML baseline (color, spatial, and edge features) with a PyTorch transfer-learning CNN, unified evaluation reporting, and a Streamlit decision-support UI.

> **Decision Support Disclaimer:** Model predictions are intended solely for preliminary screening and decision support—not as a standalone agronomic diagnosis. Always confirm disease identification and treatment decisions with a qualified agronomist or agricultural extension specialist.

## Project Structure

```text
rice-leaf-disease-detector/
├── data/
│   ├── raw/                  # Place labeled <class_name>/ image folders here
│   ├── processed/            # Auto-generated splits_manifest.csv
│   └── README.md
├── src/
│   ├── config.py             # Shared paths, hyperparameters, seed utilities
│   ├── baseline/
│   │   └── train_baseline.py # Color/texture feature baseline (scikit-learn)
│   ├── models/
│   │   ├── fetch_dataset.py  # Automated open dataset download & validation
│   │   ├── dataset.py        # Image validation, preprocessing, stratified splits, DataLoaders
│   │   ├── train_cv.py       # Transfer-learning CNN training (PyTorch + torchvision)
│   │   └── predict.py        # Inference wrapper and CLI
│   ├── evaluation/
│   │   └── evaluate.py       # Baseline vs. CV metrics & confusion matrices
│   └── app/
│       └── app.py            # Streamlit web interface
├── notebooks/                # Exploratory analysis notebooks
├── tests/
│   └── test_pipeline.py      # Unit & end-to-end smoke tests (pytest)
├── docs/
│   └── architecture_notes.md # Design rationale, diagrams, limitations
├── .gitignore
├── requirements.txt
└── README.md
```

## Local Setup

1. **Create and activate a virtual environment** (Python 3.10–3.12 recommended for PyTorch compatibility):
   ```bash
   python -m venv .venv
   # Windows (PowerShell)
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Prepare the dataset:**
   Fetch and validate the open `Project-AgML/rice_leaf_disease_classification_bd` field dataset (773 images across 6 classes) automatically, or place your own labeled folders under `data/raw/<class_name>/` (see [data/README.md](data/README.md)):
   ```bash
   python -m src.models.fetch_dataset
   ```

## Step-by-Step Usage

Run all commands from the `rice-leaf-disease-detector/` root directory:

1. **Run automated tests (uses synthetic images, no dataset required):**
   ```bash
   pytest -v
   ```

2. **Train the classical baseline model** (also creates `data/processed/splits_manifest.csv` on first run):
   ```bash
   python -m src.baseline.train_baseline --classifier random_forest
   ```

3. **Train the transfer-learning CV model** (reuses the exact same train/val/test split):
   ```bash
   python -m src.models.train_cv --backbone resnet18 --epochs 10 --batch-size 32
   ```
   Optional flags: `--backbone mobilenet_v3_small`, `--backbone efficientnet_b0`, `--freeze-backbone`, `--lr 3e-4`, `--force-resplit`.

4. **Evaluate and compare Baseline vs. CV model:**
   ```bash
   python -m src.evaluation.evaluate
   ```
   Outputs `comparison_summary.json`, `comparison_table.csv`, `evaluation_report.md`, and confusion matrix PNGs to `artifacts/evaluation/`.

5. **Run CLI inference on a single image:**
   ```bash
   python -m src.models.predict --image path/to/rice_leaf.jpg
   ```

6. **Launch the Streamlit web app locally:**
   ```bash
   streamlit run src/app/app.py
   ```

## Experimental Results

Observed held-out test-set results (`n = 116` test images from the 773-image, 6-class `Project-AgML/rice_leaf_disease_classification_bd` dataset, split 541 train / 116 val / 116 test with `seed=42`) recorded in [comparison_table.csv](artifacts/evaluation/comparison_table.csv):

| Model | Configuration | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline | Random Forest (`200` trees, RGB/HSV + spatial + edge features) | 0.6638 | 0.6648 | 0.6668 | 0.6631 |
| Main CV | ResNet-18 (ImageNet pretrained, `10` epochs, best val epoch `6`) | 0.7500 | 0.7724 | 0.7519 | 0.7462 |

Confusion matrices and per-class reports are saved under `artifacts/evaluation/` (`baseline_confusion_matrix.png`, `cv_confusion_matrix.png`, `comparison_summary.json`, and `evaluation_report.md`).

## Free Public Deployment Options

### Option A: Streamlit Community Cloud
1. Push this repository (including a trained `artifacts/cv/best_model.pt` checkpoint—or configure downloading the checkpoint from Hugging Face Hub/Git LFS if larger than GitHub's file limit—and ensure `artifacts/cv/best_model.pt` is tracked rather than ignored if deploying directly from Git).
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `src/app/app.py`.
4. Click **Deploy**. Streamlit Community Cloud automatically installs `requirements.txt`.

### Option B: Hugging Face Spaces (Streamlit SDK)
1. Create a new Space at [huggingface.co/spaces](https://huggingface.co/spaces) and choose **Streamlit** as the Space SDK.
2. Push your repository contents (or connect via Git) with `requirements.txt` at the repository root.
3. Add a small root-level `app.py` entry shim (`from src.app.app import main; main()`) or set `app_file: src/app/app.py` in the Space `README.md` YAML frontmatter.
4. Upload the trained `best_model.pt` checkpoint via Git LFS or load it from a Hugging Face model repo at startup.

## AI-Tool Disclosure

The initial folder scaffolding, modular Python starter code, unit test templates, and documentation for this project were generated with AI coding assistance. All code, dataset curation, experimental runs, and model evaluations remain the responsibility of the project team to review, validate, and verify before use.
