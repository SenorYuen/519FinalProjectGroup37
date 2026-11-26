"""
Dataset acquisition from Kaggle using kagglehub.

The MosMedData dataset contains 1,110 NIfTI chest CT scans organised
into class folders (CT-0 … CT-4).  This module:
  1. Authenticates with Kaggle.
  2. Downloads the dataset (cached after first run).
  3. Walks the directory tree to build a list of scan records.
"""

import os
import logging
from pathlib import Path
from collections import Counter

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Authentication helpers
# ─────────────────────────────────────────────────────────────────────────────

def _setup_kaggle_auth():
    """
    Ensure Kaggle credentials are reachable by kagglehub.

    Priority order:
      1. ~/.kaggle/kaggle.json  (classic API key file)
      2. KAGGLE_USERNAME + KAGGLE_KEY env vars
      3. KAGGLE_API_TOKEN env var  (new KGAT_... token format)

    Prints a helpful warning if none are found.
    """
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        logger.debug("Kaggle credentials: ~/.kaggle/kaggle.json")
        return

    username = os.environ.get("KAGGLE_USERNAME", "")
    key = os.environ.get("KAGGLE_KEY", "")
    token = os.environ.get("KAGGLE_API_TOKEN", "")

    # Map KAGGLE_API_TOKEN → KAGGLE_KEY if the classic key is absent
    if token and not key:
        os.environ["KAGGLE_KEY"] = token
        logger.debug("Mapped KAGGLE_API_TOKEN → KAGGLE_KEY for kagglehub.")

    if not (username and os.environ.get("KAGGLE_KEY")):
        logger.warning(
            "\nKaggle credentials not found. The download may fail.\n"
            "Fix options:\n"
            "  Option A — Create ~/.kaggle/kaggle.json:\n"
            '    {"username": "YOUR_USERNAME", "key": "YOUR_API_KEY"}\n'
            "    chmod 600 ~/.kaggle/kaggle.json\n"
            "  Option B — Set environment variables:\n"
            "    export KAGGLE_USERNAME=your_username\n"
            "    export KAGGLE_KEY=your_api_key\n"
            "Get your key at: https://www.kaggle.com/settings → API\n"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Download
# ─────────────────────────────────────────────────────────────────────────────

def download_dataset(cfg: dict) -> Path:
    """
    Download the MosMedData dataset from Kaggle (skips if already cached).

    Returns:
        Path to the root of the downloaded dataset.
    """
    import kagglehub

    dataset_id = cfg["data"]["dataset_id"]
    local_dir = Path(cfg["data"]["data_dir"])

    # Persist the downloaded path so we don't re-download across runs
    marker = local_dir / ".downloaded"
    if marker.exists():
        cached = Path(marker.read_text().strip())
        if cached.exists():
            logger.info(f"Dataset already present at: {cached}")
            return cached

    logger.info(f"Downloading dataset '{dataset_id}' from Kaggle …")
    _setup_kaggle_auth()

    try:
        downloaded = Path(kagglehub.dataset_download(dataset_id))
        logger.info(f"Download complete: {downloaded}")
        local_dir.mkdir(parents=True, exist_ok=True)
        marker.write_text(str(downloaded))
        return downloaded

    except Exception as exc:
        logger.error(
            f"Dataset download failed: {exc}\n\n"
            "Troubleshooting:\n"
            "  1. Ensure your Kaggle credentials are set up (see above).\n"
            "  2. Accept the dataset terms at:\n"
            f"     https://www.kaggle.com/datasets/{dataset_id}\n"
            "  3. Install kagglehub:  pip install kagglehub>=0.3.0\n"
        )
        raise


# ─────────────────────────────────────────────────────────────────────────────
# File discovery
# ─────────────────────────────────────────────────────────────────────────────

def discover_files(data_root: Path, cfg: dict) -> list:
    """
    Recursively find all NIfTI files in *data_root* and map them to labels.

    Expected dataset structure (MosMedData):
        studies/
            CT-0/   →  class 0 (None)
            CT-1/   →  class 1 (Mild)
            CT-2/   →  class 2 (Moderate)
            CT-3/   →  class 3 (Severe, merged)
            CT-4/   →  class 3 (Severe, merged)

    Args:
        data_root: Root directory of the downloaded dataset.
        cfg:       Full config dict (uses cfg["data"]["label_map"]).

    Returns:
        List of dicts: [{"path": Path, "label": int, "class_name": str}, …]
    """
    label_map: dict = cfg["data"]["label_map"]
    records = []

    # Find all NIfTI files (compressed or uncompressed)
    nii_files = sorted(
        list(data_root.rglob("*.nii.gz")) + list(data_root.rglob("*.nii"))
    )

    if not nii_files:
        raise FileNotFoundError(
            f"No NIfTI files found under '{data_root}'.\n"
            "Check that the dataset downloaded correctly."
        )

    for path in nii_files:
        # Walk up the path to find a folder name that matches a label_map key
        label = None
        class_name = None
        for parent in path.parents:
            if parent.name in label_map:
                label = label_map[parent.name]
                class_name = parent.name
                break

        if label is None:
            logger.debug(f"Skipping (no matching label folder): {path}")
            continue

        records.append({"path": path, "label": label, "class_name": class_name})

    if not records:
        found_dirs = {p.parent.name for p in nii_files}
        raise ValueError(
            f"Found {len(nii_files)} NIfTI files but none mapped to a label.\n"
            f"Expected folder names: {list(label_map.keys())}\n"
            f"Found folder names:    {sorted(found_dirs)}"
        )

    counts = dict(sorted(Counter(r["label"] for r in records).items()))
    class_names = cfg["data"]["class_names"]
    logger.info(
        f"Discovered {len(records)} scans — "
        + ", ".join(
            f"class {k} ({class_names[k]}): {v}" for k, v in counts.items()
        )
    )

    return records
