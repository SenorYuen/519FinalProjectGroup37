"""
MedicalNet pretrained weight loading for Model B.

MedicalNet (Chen et al., 2019) provides a 3D ResNet-18 pretrained on
multiple medical imaging segmentation datasets covering diverse organs
and modalities.  Using it as a backbone for Model B lets us isolate the
effect of medical-domain pretraining vs. the effect of architecture.

Reference: https://arxiv.org/abs/1904.00625
GitHub:    https://github.com/Tencent/MedicalNet

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  WEIGHTS DOWNLOAD
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Auto-download is attempted via gdown (Google Drive).
  If that fails, download manually:

    1. Visit: https://github.com/Tencent/MedicalNet
       and follow the Google Drive link for resnet_18.pth

    2. Place the file at:
         ./weights/resnet_18_medical.pth

    3. Re-run the pipeline — Model B will load automatically.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import logging
from pathlib import Path

import torch

from src.models.resnet3d import ResNet3D, resnet18_3d

logger = logging.getLogger(__name__)

# Google Drive file ID for MedicalNet ResNet-18 pretrained weights.
# If this ID becomes stale, download manually per the instructions above.
_GDRIVE_FILE_ID = "1399As_S8xlHdrFxJGBrJl6mDfBJRl5Tf"


# ─────────────────────────────────────────────────────────────────────────────
# Download
# ─────────────────────────────────────────────────────────────────────────────

def download_medicalnet_weights(weights_path: str) -> bool:
    """
    Ensure MedicalNet weights are present at *weights_path*.

    Returns True if the file is ready to use, False if unavailable.
    """
    p = Path(weights_path)
    if p.exists() and p.stat().st_size > 1_000_000:
        logger.info(f"MedicalNet weights found: {p}")
        return True

    logger.info("MedicalNet weights not found — attempting auto-download via gdown …")
    p.parent.mkdir(parents=True, exist_ok=True)

    try:
        import gdown
        url = f"https://drive.google.com/uc?id={_GDRIVE_FILE_ID}"
        gdown.download(url, str(p), quiet=False)

        if p.exists() and p.stat().st_size > 1_000_000:
            logger.info(f"MedicalNet weights saved to: {p}")
            return True
        else:
            logger.warning("Downloaded file is too small — likely an error page.")
            p.unlink(missing_ok=True)
    except ImportError:
        logger.warning("gdown is not installed (pip install gdown).")
    except Exception as exc:
        logger.warning(f"Auto-download failed: {exc}")

    _print_manual_instructions(p)
    return False


def _print_manual_instructions(p: Path):
    logger.warning(
        "\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
        "  MedicalNet weights could not be downloaded automatically.\n"
        "\n"
        "  Manual steps:\n"
        "  1. Visit https://github.com/Tencent/MedicalNet\n"
        "     and download resnet_18.pth via the Google Drive link.\n"
        "\n"
        f"  2. Place the file at:\n"
        f"       {p.resolve()}\n"
        "\n"
        "  3. Re-run the pipeline.\n"
        "     Model B will be SKIPPED until the file is present.\n"
        "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Weight loading
# ─────────────────────────────────────────────────────────────────────────────

def load_medicalnet_resnet18(
    weights_path: str,
    num_classes: int = 4,
    dropout: float = 0.5,
) -> ResNet3D:
    """
    Build a 3D ResNet-18 and load MedicalNet backbone weights.

    The pretrained FC layer is intentionally ignored (strict=False) so that
    only the backbone (conv1 … layer4) is transferred.  A fresh FC head
    is randomly initialised for the target number of classes.

    Args:
        weights_path: Path to resnet_18_medical.pth.
        num_classes:  Number of output classes.
        dropout:      Dropout rate before the FC layer.

    Returns:
        ResNet3D with pretrained backbone, fresh classification head.
    """
    model = resnet18_3d(num_classes=num_classes, dropout=dropout)

    logger.info(f"Loading MedicalNet weights from {weights_path} …")
    state = torch.load(weights_path, map_location="cpu", weights_only=True)

    # Unwrap checkpoint dict if present
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]

    # Strip DataParallel "module." prefix
    state = {k.replace("module.", ""): v for k, v in state.items()}

    missing, unexpected = model.load_state_dict(state, strict=False)

    # Classify missing keys: FC head (expected) vs backbone (unexpected)
    fc_missing       = [k for k in missing if k.startswith("fc.")]
    backbone_missing = [k for k in missing if not k.startswith("fc.")]

    if backbone_missing:
        # MedicalNet uses a ResNet variant where residual projection layers
        # (layer*.0.downsample.*) may be absent because those shortcut
        # connections are handled via zero-padding rather than 1×1×1 conv.
        # Affected layers are randomly initialised; conv/bn weights do load.
        logger.warning(
            f"{len(backbone_missing)} backbone projection key(s) absent from "
            f"MedicalNet checkpoint — these layers use identity shortcuts in "
            f"the pretrained model and are randomly initialised here: "
            f"{backbone_missing[:3]}{'…' if len(backbone_missing) > 3 else ''}"
        )
    logger.info(
        f"MedicalNet backbone loaded. "
        f"FC head randomly initialised ({len(fc_missing)} keys). "
        f"Backbone projection layers missing: {len(backbone_missing)}."
    )

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Freeze / unfreeze helpers (used during two-phase training)
# ─────────────────────────────────────────────────────────────────────────────

def freeze_backbone(model: ResNet3D):
    """Freeze all layers except the final FC head (Phase 1 of Model B)."""
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc.")
    logger.info("Backbone frozen — training FC head only.")


def unfreeze_all(model: ResNet3D):
    """Unfreeze every parameter (Phase 2 of Model B — full fine-tune)."""
    for param in model.parameters():
        param.requires_grad = True
    logger.info("All layers unfrozen — full fine-tuning.")
