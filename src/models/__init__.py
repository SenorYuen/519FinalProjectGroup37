"""
Model factory — returns the correct model for a given experiment name.
"""

import logging

logger = logging.getLogger(__name__)


def get_model(model_name: str, cfg: dict, num_classes: int = 4):
    """
    Build and return the requested model.

    Args:
        model_name:  "A", "A_prime", or "B"
        cfg:         Full config dict
        num_classes: Number of output classes

    Returns:
        (model, two_phase)
        two_phase is True only for Model B (frozen-head → full fine-tune).
        model is None if Model B weights are unavailable (caller should skip).
    """
    if model_name == "A":
        from src.models.model_a import CustomCNN3D
        model = CustomCNN3D(num_classes=num_classes, dropout=0.5)
        model.display_name = "Model A — Custom CNN (scratch)"
        return model, False

    elif model_name == "A_prime":
        from src.models.resnet3d import resnet18_3d
        model = resnet18_3d(num_classes=num_classes, dropout=0.5)
        model.display_name = "Model A′ — ResNet-18 3D (scratch)"
        return model, False

    elif model_name == "B":
        from src.models.medicalnet import download_medicalnet_weights, load_medicalnet_resnet18

        weights_path = cfg["medicalnet"]["weights_path"]
        available = download_medicalnet_weights(weights_path)

        if not available:
            logger.warning(
                "Model B will be SKIPPED — MedicalNet weights unavailable. "
                "See the instructions printed above to download them manually."
            )
            return None, True

        model = load_medicalnet_resnet18(
            weights_path=weights_path,
            num_classes=num_classes,
            dropout=0.5,
        )
        model.display_name = "Model B — ResNet-18 3D (MedicalNet pretrained)"
        return model, True

    else:
        raise ValueError(
            f"Unknown model name: {model_name!r}. Choose from: A, A_prime, B"
        )
