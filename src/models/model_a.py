"""
Model A — Custom 3D CNN trained from scratch.

Architecture (adapted from Zunair 2020, Keras CT classification example):
  4 × (Conv3D → BatchNorm → ReLU → MaxPool) blocks (64 → 128 → 256 → 256 filters)
  → Global Average Pooling
  → Dropout
  → Linear classifier (num_classes)

Input:  (B, 1, D, H, W)   single-channel 3D volume
Output: (B, num_classes)  raw logits
"""

import torch
import torch.nn as nn


class ConvBlock3D(nn.Module):
    """3D convolutional block: Conv → BN → ReLU → MaxPool."""

    def __init__(self, in_ch: int, out_ch: int, pool: bool = True):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if pool:
            layers.append(nn.MaxPool3d(kernel_size=2, stride=2))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class CustomCNN3D(nn.Module):
    """
    Custom 3D CNN for CT scan severity classification (Model A).

    Args:
        num_classes: Number of output classes.
        dropout:     Dropout probability before the final linear layer.
    """

    def __init__(self, num_classes: int = 4, dropout: float = 0.5):
        super().__init__()

        self.encoder = nn.Sequential(
            ConvBlock3D(1,   64),   # → (B, 64,  D/2,  H/2,  W/2)
            ConvBlock3D(64,  128),  # → (B, 128, D/4,  H/4,  W/4)
            ConvBlock3D(128, 256),  # → (B, 256, D/8,  H/8,  W/8)
            ConvBlock3D(256, 256),  # → (B, 256, D/16, H/16, W/16)
        )
        self.global_pool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout     = nn.Dropout(p=dropout)
        self.classifier  = nn.Linear(256, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.classifier(x)
