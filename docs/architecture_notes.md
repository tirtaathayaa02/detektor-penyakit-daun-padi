# Architecture Notes — Rice Leaf Disease Detector

## System Overview

The repository is structured around a reproducible two-tier modeling workflow: an interpretable **classical computer vision baseline** and a **transfer-learning CNN** evaluated on identical stratified splits, paired with a **Streamlit** decision-support interface.

```mermaid
flowchart LR
    Raw["data/raw/<class_name>/"] --> Validate["Image Validation & Discovery<br/>(src/models/dataset.py)"]
    Validate --> Manifest["Stratified Split Manifest<br/>(data/processed/splits_manifest.csv)"]
    Manifest --> Baseline["Color + Edge Feature Baseline<br/>(src/baseline/train_baseline.py)"]
    Manifest --> CV["Transfer-Learning CNN<br/>(src/models/train_cv.py)"]
    Baseline --> Eval["Unified Evaluation & Plots<br/>(src/evaluation/evaluate.py)"]
    CV --> Eval
    CV --> Predict["Inference Wrapper<br/>(src/models/predict.py)"]
    Predict --> App["Streamlit Web App<br/>(src/app/app.py)"]
```

## Modeling Stack

- **Deep Learning Stack**: PyTorch (`torch`) + `torchvision`
- **Classical Baseline & Metrics**: `scikit-learn` + `numpy` + `Pillow`
- **Visualization & UI**: `matplotlib` + `streamlit`

Using PyTorch + `torchvision` across `dataset.py`, `train_cv.py`, and `predict.py` keeps preprocessing (`build_transforms`), model loading (`build_cv_model`), and checkpoint metadata self-contained.

## Baseline vs. Main CV Model

### 1. Classical Baseline (`src/baseline/train_baseline.py`)
- **Features**:
  - Normalized RGB and HSV color histograms (captures chlorosis, browning, and necrotic yellowing).
  - Coarse spatial grid RGB mean & standard deviation (captures lesion distribution).
  - Grayscale finite-difference gradient-magnitude histogram and summary stats (captures lesion edge density/texture).
- **Classifier**: `StandardScaler` + balanced `RandomForestClassifier` (or `LogisticRegression` via `--classifier logreg`).
- **Purpose**: Establishes a fast, low-resource performance floor to verify whether deep spatial representations from a CNN meaningfully outperform handcrafted color/texture features.

### 2. Transfer-Learning CNN (`src/models/train_cv.py`)
- **Supported Backbones**:
  - `resnet18` (default: strong accuracy/speed trade-off on small-to-medium agricultural datasets)
  - `mobilenet_v3_small` (lightweight option for CPU or edge deployment)
  - `efficientnet_b0` (higher capacity compact backbone)
- **Training Pipeline**:
  - ImageNet-pretrained weights (configurable via `--no-pretrained`), optional backbone freezing (`--freeze-backbone`), dropout regularization, `AdamW` optimizer, `ReduceLROnPlateau` scheduler, and early stopping on validation macro F1-score.
  - Saves `artifacts/cv/best_model.pt` containing weights, `class_names`, `backbone`, normalization constants, and validation metrics so inference never drifts from training preprocessing.

## Evaluation Protocol (`src/evaluation/evaluate.py`)

Both pipelines write test-set predictions to a uniform CSV schema (`filepath, y_true, y_pred, true_class, pred_class, prob_<class>`). `evaluate.py` computes:
- Accuracy
- Macro & weighted Precision, Recall, and F1-score (macro F1 is prioritized when classes are imbalanced)
- Per-class classification report
- Labeled confusion matrix PNGs (`baseline_confusion_matrix.png`, `cv_confusion_matrix.png`)

## Experimental Results Comparison

Observed held-out test-set comparison (`n = 116` samples, 6 classes) generated in `artifacts/evaluation/comparison_table.csv`:

| Model | Backbone / Estimator | Accuracy | Macro Precision | Macro Recall | Macro F1 | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Baseline | Random Forest (`200` trees) | 0.6638 | 0.6648 | 0.6668 | 0.6631 | Handcrafted RGB/HSV + spatial + edge features |
| Main CV | ResNet-18 (ImageNet pretrained) | 0.7500 | 0.7724 | 0.7519 | 0.7462 | Best checkpoint at epoch 6 (`val_f1_macro = 0.8206`) |

## Limitations & Responsible Use

- **Domain Shift**: Field backgrounds, camera sensors, growth stages, and lighting differ from curated lab datasets and can reduce out-of-distribution confidence.
- **Co-occurring Conditions**: Single-label classification assumes one primary condition per leaf image, whereas field plants may exhibit nutrient deficiencies alongside fungal/bacterial lesions.
- **Decision Support Only**: The web interface explicitly states that model outputs are screening aids and must not replace qualified agronomic inspection.

## AI-Tool Disclosure

The initial project scaffolding, starter architecture documentation, and modular Python templates were created with AI coding assistance and are maintained/validated by the project team.
