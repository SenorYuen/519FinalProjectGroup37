# ENSF 519 — Pneumonia Severity Classification from Chest CT Scans

**Group 37** · Faris Janjua · Mohammed Zaid Shaikh · Adam Yuen

---

## Overview

This project classifies the severity of pneumonia-related lung abnormalities
from 3D chest CT scans using the
[MosMedData](https://www.kaggle.com/datasets/mathurinache/mosmeddata-chest-ct-scans-with-covid19)
dataset (1,110 NIfTI scans, 4 severity classes).

### Experiment Design

Three models are compared to isolate the effect of **architecture** vs.
**pretraining**:

| Model | Initialization | Architecture | Purpose |
|---|---|---|---|
| **A** | Random (scratch) | Custom 4-block 3D CNN | Baseline |
| **A′** | Random (scratch) | 3D ResNet-18 | Isolates architecture effect |
| **B** | MedicalNet (pretrained) | 3D ResNet-18 | Isolates pretraining effect |

**Comparisons:**
- **A vs A′** → effect of *architecture only* (custom CNN vs. ResNet-18, both from scratch)
- **A′ vs B** → effect of *pretraining only* (same ResNet-18, with vs. without MedicalNet weights)
- **A vs B** → combined effect

**Baseline:** majority-class classifier (always predicts "Mild") ≈ 61.6 % accuracy.

---

## Project Structure

```
519FinalProjectGroup37/
├── config.yaml          # All experiment settings — edit this to switch modes
├── requirements.txt     # Python dependencies (see PyTorch note below)
├── run.py               # Main entry point
├── src/
│   ├── utils.py         # Config, device, seed, logging, class weights
│   ├── train.py         # Training loop, early stopping, two-phase for Model B
│   ├── evaluate.py      # Metrics, confusion matrix, training curve plots
│   ├── data/
│   │   ├── download.py  # Kaggle dataset acquisition
│   │   └── dataset.py   # CTScanDataset, preprocessing, DataLoaders
│   └── models/
│       ├── model_a.py   # Custom 3D CNN (Model A)
│       ├── resnet3d.py  # 3D ResNet-18 (shared by Models A′ and B)
│       └── medicalnet.py# MedicalNet weight loading (Model B)
├── weights/             # MedicalNet pretrained weights (auto-downloaded or manual)
├── data/                # Downloaded dataset + preprocessed cache
└── results/             # Training logs, metrics, plots
```

> `weights/`, `data/`, and `results/` are gitignored — they are generated locally.

---

## Environment Setup

### Python Version

Python 3.10 or later is recommended.

### 1 — Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 2 — Install PyTorch

**CPU only (laptop / testing):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

**CUDA GPU (RTX 5070 Ti — CUDA 12.x):**
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

> To verify CUDA is available after install:
> ```python
> import torch; print(torch.cuda.is_available())
> ```

### 3 — Install remaining dependencies

```bash
pip install -r requirements.txt
```

---

## Kaggle Authentication

The dataset is downloaded automatically from Kaggle on first run.
You need a Kaggle API key:

1. Log in to [kaggle.com](https://www.kaggle.com) → **Settings** → **API** → **Create New Token**.
   This downloads `kaggle.json`.

2. Place it at `~/.kaggle/kaggle.json`:
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/kaggle.json
   chmod 600 ~/.kaggle/kaggle.json
   ```

   Alternatively, set environment variables:
   ```bash
   export KAGGLE_USERNAME=your_username
   export KAGGLE_KEY=your_api_key
   ```

3. Accept the dataset terms at:
   [https://www.kaggle.com/datasets/mathurinache/mosmeddata-chest-ct-scans-with-covid19](https://www.kaggle.com/datasets/mathurinache/mosmeddata-chest-ct-scans-with-covid19)

The dataset (~11 GB) is downloaded once and cached by kagglehub.
Preprocessed volumes are additionally cached in `data/cache/` so that
subsequent runs do not repeat the nibabel + resize step.

---

## MedicalNet Weights (Model B)

The pipeline attempts to auto-download the MedicalNet ResNet-18 pretrained
weights via `gdown`.  If that fails, download manually:

1. Visit **[https://github.com/Tencent/MedicalNet](https://github.com/Tencent/MedicalNet)**
   and follow the Google Drive download link for `resnet_18.pth`.

2. Place the file at:
   ```
   weights/resnet_18_medical.pth
   ```

3. Re-run the pipeline — Model B will load automatically.

> If weights are unavailable, **Model B is skipped** (Models A and A′ still run).

---

## Running the Pipeline

### Quick test (CPU-friendly, ~5–20 min)

Verifies the full pipeline with 12 scans and 2 epochs per model:

```bash
python run.py
# or equivalently:
python run.py --mode test
```

### Full training run (GPU recommended)

Trains all three models on the complete dataset:

```bash
python run.py --mode full
```

### Train specific models only

```bash
python run.py --mode full --models A A_prime
python run.py --mode full --models B
```

### Compare imbalance strategies

Set `mode: experiment` in `config.yaml`, or run:

```bash
python run.py --mode experiment
```

The configured experiment runs the selected models with three recipes:

| Experiment | Loss | Training sampler |
|---|---|---|
| `weighted_cross_entropy` | Inverse-frequency weighted cross-entropy | Natural distribution |
| `focal_balanced_sampling` | Focal loss without class weights | WeightedRandomSampler |
| `class_balanced_focal` | Effective-number weighted focal loss | Natural distribution |

This avoids combining a weighted loss with oversampling in the same recipe.
Set `experiment.settings: test` in `config.yaml` for the small test-mode dataset
and epoch settings. Results, checkpoints, and plots are kept under
`results/<experiment-name>/<model>/`; the comparison metrics are saved to
`results/experiment_results.json`. Validation and test loaders retain their
natural class distributions.

### Custom config file

```bash
python run.py --config my_config.yaml --mode full
```

---

## Configuration (`config.yaml`)

The key settings to know:

| Setting | Purpose |
|---|---|
| `mode` | `test`, `full`, or `experiment` |
| `device` | `auto` / `cpu` / `cuda` |
| `models.run` | List of models to train: `["A", "A_prime", "B"]` |
| `test_mode.max_samples` | Scans to use in test mode (default: 12) |
| `test_mode.target_shape` | Volume size in test mode `[D, H, W]` |
| `full_mode.target_shape` | Volume size in full mode (default: `[64, 128, 128]`) |
| `full_mode.max_epochs` | Maximum training epochs (default: 100) |
| `full_mode.early_stopping` | Enable early stopping when validation accuracy plateaus (default: `false`) |
| `full_mode.patience` | Epochs without validation improvement before stopping (default: 10; used when early stopping is enabled) |
| `medicalnet.weights_path` | Path to MedicalNet weights file |

---

## Expected Output

After a run, `results/` contains:

```
results/
├── run_test.log           # Full training log
├── combined_results.json  # Side-by-side metrics for all models
├── A/
│   ├── best_model.pt
│   ├── metrics.json
│   ├── confusion_matrix.png
│   └── training_curve.png
├── A_prime/
│   └── ...
└── B/
    └── ...
```

A comparison table is also printed to the console at the end:

```
────────────────────────────────────────────────────────
  RESULTS COMPARISON
────────────────────────────────────────────────────────
  Model                              Accuracy   Macro P   ...
────────────────────────────────────────────────────────
  Model A — Custom CNN (scratch)     0.XXXX     ...
  Model A′ — ResNet-18 3D (scratch)  0.XXXX     ...
  Model B — ResNet-18 (MedicalNet)   0.XXXX     ...
────────────────────────────────────────────────────────
  Majority-class baseline: ~0.6160
────────────────────────────────────────────────────────
```

---

## Hardware Notes

| Setting | Laptop (CPU) | Colleague's GPU (RTX 5070 Ti) |
|---|---|---|
| PyTorch install | `--index-url .../cpu` | `--index-url .../cu128` |
| Recommended mode | `test` first, then `full` if patient | `full` |
| `device` in config | `auto` (uses MPS on Apple Silicon) | `auto` or `cuda` |
| `full_mode.num_workers` | 0–2 | 4–8 |
| `full_mode.batch_size` | 2–4 | 8–16 |
| Estimated full-run time | Several hours | ~1–3 hours |

---

## Trained Model Checkpoints

After running the full pipeline, best-model weights are automatically copied to
`checkpoints/` so they can be committed alongside the code:

```
checkpoints/
├── A_best.pt        # Model A — Custom CNN (~11 MB)
├── A_prime_best.pt  # Model A′ — ResNet-18 scratch (~126 MB)
└── B_best.pt        # Model B — ResNet-18 MedicalNet (~126 MB)
```

These files are tracked by git (they are **not** in `.gitignore`).
If the checkpoints are absent, re-generate them with:

```bash
python run.py --mode full
```

The plots, per-class metrics, and confusion matrices for each model are saved
under `results/<model>/` and are also committed to the repository.

---

## Attribution

### External Datasets, Models, and Code

| Resource | Authors | Use in this project |
|---|---|---|
| [MosMedData](https://www.kaggle.com/datasets/mathurinache/mosmeddata-chest-ct-scans-with-covid19) | Morozov et al. (2020) | Training and evaluation dataset |
| [MedicalNet](https://github.com/Tencent/MedicalNet) | Chen et al. (2019) | Pretrained 3D ResNet-18 backbone for Model B |
| [3D CT classification example](https://keras.io/examples/vision/3D_image_classification/) | Zunair, H. (2020) | Reference architecture for Model A |
| [Focal Loss](https://arxiv.org/abs/1708.02002) | Lin et al. (2017) | Loss function for class imbalance |
| [Class-Balanced Loss](https://arxiv.org/abs/1901.05555) | Cui et al. (2019) | Effective-number weighting formula |

### AI Tools

This project used **Cursor (powered by Claude)** as an AI coding assistant
during development. AI assistance was used for:
- Scaffolding the initial project pipeline structure
- Debugging preprocessing and data loading code
- Writing and refining docstrings

All experimental design decisions, model architecture choices, training
configuration, result analysis, and report writing were performed by the
group members. All generated code was reviewed, understood, and validated
by the team before use.

---

## References

1. Morozov et al. (2020). MosMedData. *Digital Diagnostics*, 1(1).
2. Chen et al. (2019). Med3D: Transfer Learning for 3D Medical Image Analysis. *arXiv:1904.00625*.
3. Zunair, H. (2020). 3D image classification from CT scans. Keras Code Examples.
4. Lin et al. (2017). Focal Loss for Dense Object Detection. *ICCV*.
5. Cui et al. (2019). Class-Balanced Loss Based on Effective Number of Samples. *CVPR*.
