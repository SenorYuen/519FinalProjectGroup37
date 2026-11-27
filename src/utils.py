"""
Shared utilities: config loading, device selection, seeding, logging,
class weight computation.
"""

import os
import random
import logging
import yaml
import numpy as np
import torch
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    """Load and return the YAML configuration file as a dict."""
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def get_mode_cfg(cfg: dict) -> dict:
    """Return the settings block that matches the active mode."""
    mode = cfg.get("mode", "test")
    if mode == "test":
        return cfg["test_mode"]
    if mode == "experiment":
        settings = cfg.get("experiment", {}).get("settings", "full")
        if settings == "test":
            return cfg["test_mode"]
        if settings == "full":
            return cfg["full_mode"]
        raise ValueError("experiment.settings must be either 'test' or 'full'.")
    return cfg["full_mode"]


# ─────────────────────────────────────────────────────────────────────────────
# Device
# ─────────────────────────────────────────────────────────────────────────────

def get_device(cfg: dict) -> torch.device:
    """
    Resolve the compute device.

    "auto"  → CUDA → MPS (Apple Silicon) → CPU
    "cpu"   → always CPU
    "cuda"  → CUDA (raises if unavailable)
    """
    spec = cfg.get("device", "auto")

    if spec == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(spec)

    return device


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42):
    """Set all relevant random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def setup_logging(output_dir: str, name: str = "run") -> logging.Logger:
    """
    Configure the root logger so that all module-level loggers (src.train,
    src.evaluate, etc.) automatically write to both the console and a log file.

    Args:
        output_dir: Directory for the log file (created if absent).
        name:       Used as the log file basename (e.g. "run_test.log").

    Returns:
        A named Logger for the caller (child of root; inherits handlers).
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    if root.handlers:
        return logging.getLogger(name)  # Already configured

    root.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")

    # Console — INFO and above
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    # File — DEBUG and above
    fh = logging.FileHandler(os.path.join(output_dir, f"{name}.log"), mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    return logging.getLogger(name)


# ─────────────────────────────────────────────────────────────────────────────
# Class weights
# ─────────────────────────────────────────────────────────────────────────────

def compute_class_weights(labels: list, num_classes: int) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for weighted cross-entropy loss.

    Weights are normalised so that their sum equals num_classes, keeping the
    effective learning rate consistent regardless of class imbalance.

    Args:
        labels:      Flat list of integer class labels from the training set.
        num_classes: Total number of classes.

    Returns:
        FloatTensor of shape (num_classes,).
    """
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts = np.where(counts == 0, 1.0, counts)   # avoid division by zero
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_classes
    return torch.tensor(weights, dtype=torch.float32)
