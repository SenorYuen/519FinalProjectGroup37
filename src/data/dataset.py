"""
PyTorch Dataset and DataLoader construction for 3D CT scan classification.

Preprocessing pipeline per scan:
  1. Load NIfTI → canonical orientation via nibabel
  2. Clip HU values to [hu_min, hu_max]
  3. Normalise to [0, 1]
  4. Resize to target_shape (D, H, W) using trilinear interpolation
  5. Add channel dim → (1, D, H, W)

Optional disk cache: preprocessed volumes are saved as .npy files so that
subsequent epochs skip the nibabel + scipy resize steps entirely.
"""

import random
import logging
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────────────────────────────────────

def load_and_preprocess(
    path: Path,
    target_shape: tuple,
    hu_min: float,
    hu_max: float,
) -> np.ndarray:
    """
    Load a NIfTI CT scan and return a preprocessed float32 array.

    Args:
        path:         Path to .nii or .nii.gz file.
        target_shape: (D, H, W) target spatial dimensions.
        hu_min:       Lower HU clipping bound.
        hu_max:       Upper HU clipping bound.

    Returns:
        np.ndarray of shape (1, D, H, W), dtype float32, values in [0, 1].
    """
    import nibabel as nib
    from scipy.ndimage import zoom

    img = nib.load(str(path))
    # Reorient to RAS+ canonical to ensure consistent axis ordering
    img = nib.as_closest_canonical(img)
    volume = np.asarray(img.dataobj, dtype=np.float32)

    if volume.ndim == 4:
        volume = volume[..., 0]  # drop extra dimension if present

    # nibabel canonical: (x=R, y=A, z=S) → axes are (W, H, D)
    # We want (D, H, W) for PyTorch convolutions
    volume = np.transpose(volume, (2, 1, 0))   # (D, H, W)

    # HU clipping
    volume = np.clip(volume, hu_min, hu_max)

    # Normalise to [0, 1]
    volume = (volume - hu_min) / (hu_max - hu_min)

    # Resize to target_shape
    D, H, W = volume.shape
    tD, tH, tW = target_shape
    factors = (tD / D, tH / H, tW / W)
    if factors != (1.0, 1.0, 1.0):
        volume = zoom(volume, factors, order=1)  # trilinear

    # Add channel dimension
    return volume[np.newaxis].astype(np.float32)   # (1, D, H, W)


def _cache_key(path: Path, target_shape: tuple) -> str:
    """Unique filename for a cached preprocessed volume."""
    shape_tag = "x".join(str(d) for d in target_shape)
    return f"{path.stem}_{shape_tag}.npy"


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation
# ─────────────────────────────────────────────────────────────────────────────

def augment_volume(volume: np.ndarray) -> np.ndarray:
    """
    Apply random augmentations in-place on a (1, D, H, W) array.

    Augmentations:
      • Random flip along each spatial axis (independent 50 % chance each)
      • Random 90° axial rotation (H–W plane)
    """
    vol = volume.copy()

    # Independent flips along D, H, W
    for axis in (1, 2, 3):
        if random.random() > 0.5:
            vol = np.flip(vol, axis=axis).copy()

    # Random 90° rotation in the axial (H–W) plane
    k = random.randint(0, 3)
    if k > 0:
        vol = np.rot90(vol, k=k, axes=(2, 3)).copy()

    return vol


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class CTScanDataset(Dataset):
    """
    PyTorch Dataset for 3D CT scan severity classification.

    Args:
        records:      List of dicts with keys "path" (Path) and "label" (int).
        target_shape: (D, H, W) after resizing.
        hu_min:       HU lower clip bound.
        hu_max:       HU upper clip bound.
        augment:      Whether to apply random augmentations.
        cache_dir:    Directory for caching preprocessed .npy volumes.
                      Pass None to disable caching.
    """

    def __init__(
        self,
        records: list,
        target_shape: tuple,
        hu_min: float = -1000.0,
        hu_max: float = 400.0,
        augment: bool = False,
        cache_dir: Path | None = None,
    ):
        self.records = records
        self.target_shape = target_shape
        self.hu_min = hu_min
        self.hu_max = hu_max
        self.augment = augment
        self.cache_dir = Path(cache_dir) if cache_dir else None

        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        path = rec["path"]

        try:
            volume = self._load_volume(path)
        except Exception as exc:
            logger.error(f"Failed to load {path}: {exc}")
            volume = np.zeros((1, *self.target_shape), dtype=np.float32)

        if self.augment:
            volume = augment_volume(volume)

        return torch.tensor(volume, dtype=torch.float32), int(rec["label"])

    def _load_volume(self, path: Path) -> np.ndarray:
        """Load from disk cache if available, otherwise preprocess and cache."""
        if self.cache_dir is not None:
            cache_path = self.cache_dir / _cache_key(path, self.target_shape)
            if cache_path.exists():
                return np.load(cache_path)
            volume = load_and_preprocess(path, self.target_shape, self.hu_min, self.hu_max)
            np.save(cache_path, volume)
            return volume

        return load_and_preprocess(path, self.target_shape, self.hu_min, self.hu_max)


# ─────────────────────────────────────────────────────────────────────────────
# Splitting
# ─────────────────────────────────────────────────────────────────────────────

def stratified_split(
    records: list,
    val_split: float,
    test_split: float,
    seed: int = 42,
) -> tuple[list, list, list]:
    """
    Stratified train / val / test split that preserves class proportions.

    Returns:
        (train_records, val_records, test_records)
    """
    import math

    rng = random.Random(seed)
    by_label = defaultdict(list)
    for rec in records:
        by_label[rec["label"]].append(rec)

    train_recs, val_recs, test_recs = [], [], []

    for label, recs in sorted(by_label.items()):
        recs = recs.copy()
        rng.shuffle(recs)
        n = len(recs)
        n_val  = max(1, math.floor(n * val_split))
        n_test = max(1, math.floor(n * test_split))
        n_train = n - n_val - n_test

        if n_train < 1:
            logger.warning(
                f"Class {label} has only {n} sample(s); "
                "split proportions may not hold."
            )
            n_train = max(1, n - 2)
            n_val   = max(0, (n - n_train) // 2)
            n_test  = max(0, n - n_train - n_val)

        train_recs.extend(recs[:n_train])
        val_recs.extend(recs[n_train : n_train + n_val])
        test_recs.extend(recs[n_train + n_val :])

    rng.shuffle(train_recs)
    rng.shuffle(val_recs)
    rng.shuffle(test_recs)

    return train_recs, val_recs, test_recs


def _stratified_sample(records: list, n: int, seed: int) -> list:
    """
    Sample *n* records with rough stratification across classes.
    Used in test mode to get a balanced tiny subset.
    """
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for rec in records:
        by_label[rec["label"]].append(rec)

    per_class = max(1, n // len(by_label))
    sampled = []
    for label in sorted(by_label):
        bucket = by_label[label].copy()
        rng.shuffle(bucket)
        sampled.extend(bucket[:per_class])

    rng.shuffle(sampled)
    return sampled[:n]


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def get_dataloaders(
    cfg: dict,
    records: list,
    mode_cfg: dict,
    balanced_sampling: bool = False,
) -> tuple:
    """
    Build train / val / test DataLoaders for the given records.

    Args:
        cfg:      Full config dict.
        records:  All scan records returned by discover_files().
        mode_cfg: The active mode block (test_mode or full_mode).

    Returns:
        (train_loader, val_loader, test_loader, class_weights, class_counts)
        class_weights is a FloatTensor of shape (num_classes,) for the loss.
        class_counts is a LongTensor of training examples per class.
    """
    from src.utils import compute_class_weights

    seed         = cfg.get("seed", 42)
    target_shape = tuple(mode_cfg["target_shape"])
    hu_min       = cfg["data"]["hu_min"]
    hu_max       = cfg["data"]["hu_max"]
    val_split    = cfg["data"]["val_split"]
    test_split   = cfg["data"]["test_split"]
    batch_size   = mode_cfg["batch_size"]
    num_workers  = mode_cfg["num_workers"]
    num_classes  = cfg["data"]["num_classes"]

    # Optional disk cache (None disables caching)
    cache_root = cfg["data"].get("cache_dir")
    if cache_root:
        shape_tag  = "x".join(str(d) for d in target_shape)
        cache_dir  = Path(cache_root) / shape_tag
    else:
        cache_dir = None

    # Optionally limit to a small subset (test mode)
    max_samples = mode_cfg.get("max_samples")
    if max_samples:
        records = _stratified_sample(records, max_samples, seed)
        logger.info(f"Test mode: using {len(records)} scans total")

    train_recs, val_recs, test_recs = stratified_split(
        records, val_split, test_split, seed
    )
    logger.info(
        f"Dataset split — "
        f"train: {len(train_recs)}, val: {len(val_recs)}, test: {len(test_recs)}"
    )

    common = dict(target_shape=target_shape, hu_min=hu_min, hu_max=hu_max,
                  cache_dir=cache_dir)
    train_ds = CTScanDataset(train_recs, **common, augment=True)
    val_ds   = CTScanDataset(val_recs,   **common, augment=False)
    test_ds  = CTScanDataset(test_recs,  **common, augment=False)

    pin = torch.cuda.is_available()

    train_labels = [r["label"] for r in train_recs]
    class_counts = torch.bincount(
        torch.tensor(train_labels, dtype=torch.long), minlength=num_classes
    )
    sampler = None
    if balanced_sampling:
        sample_weights = torch.tensor(
            [1.0 / class_counts[label].item() for label in train_labels],
            dtype=torch.double,
        )
        sampler = WeightedRandomSampler(
            sample_weights,
            num_samples=len(train_ds),
            replacement=True,
            generator=torch.Generator().manual_seed(seed),
        )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin,
    )

    # Class weights from training labels (inverse frequency, normalised)
    class_weights = compute_class_weights(train_labels, num_classes)

    return train_loader, val_loader, test_loader, class_weights, class_counts
