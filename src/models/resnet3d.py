"""
3D ResNet-18 — architecture compatible with MedicalNet pretrained weights.

This module is shared by:
  • Model A′ — ResNet-18 trained from scratch (random init)
  • Model B  — ResNet-18 loaded with MedicalNet backbone weights

The layer names, kernel sizes, and strides exactly mirror the MedicalNet
implementation (Chen et al., 2019 — https://arxiv.org/abs/1904.00625) so that
MedicalNet state-dicts can be loaded with strict=False (the FC head is replaced).

Input:  (B, 1, D, H, W)   single-channel 3D volume
Output: (B, num_classes)  raw logits
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Building blocks
# ─────────────────────────────────────────────────────────────────────────────

def _conv3x3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv3d:
    """3×3×3 convolution with same-padding, no bias (BN follows)."""
    return nn.Conv3d(
        in_planes, out_planes,
        kernel_size=3, stride=stride, padding=1, bias=False,
    )


class BasicBlock3D(nn.Module):
    """
    Residual block for ResNet-18/34.

    Two 3×3×3 convolutions with a skip connection.
    Optional 1×1×1 projection when dimensions change.
    """
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ):
        super().__init__()
        self.conv1      = _conv3x3x3(inplanes, planes, stride)
        self.bn1        = nn.BatchNorm3d(planes)
        self.relu       = nn.ReLU(inplace=True)
        self.conv2      = _conv3x3x3(planes, planes)
        self.bn2        = nn.BatchNorm3d(planes)
        self.downsample = downsample
        self.stride     = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        if self.downsample is not None:
            residual = self.downsample(x)

        out = self.relu(out + residual)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# ResNet
# ─────────────────────────────────────────────────────────────────────────────

class ResNet3D(nn.Module):
    """
    3D ResNet compatible with MedicalNet pretrained weights.

    Args:
        block:       Block class (BasicBlock3D for ResNet-18/34).
        layers:      Blocks per stage, e.g. [2, 2, 2, 2] for ResNet-18.
        num_classes: Output dimension.
        dropout:     Dropout probability before the FC layer.
    """

    def __init__(
        self,
        block,
        layers: list[int],
        num_classes: int = 4,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.inplanes = 64

        # ── Stem ──────────────────────────────────────────────────────
        # kernel_size=7, stride=2 matches MedicalNet exactly
        self.conv1   = nn.Conv3d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1     = nn.BatchNorm3d(64)
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool3d(kernel_size=3, stride=2, padding=1)

        # ── Residual stages ───────────────────────────────────────────
        self.layer1 = self._make_layer(block, 64,  layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # ── Head ──────────────────────────────────────────────────────
        self.avgpool    = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.dropout    = nn.Dropout(p=dropout)
        self.fc         = nn.Linear(512 * block.expansion, num_classes)

        self._init_weights()

    # ── Helpers ───────────────────────────────────────────────────────────

    def _make_layer(
        self,
        block,
        planes: int,
        num_blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv3d(
                    self.inplanes, planes * block.expansion,
                    kernel_size=1, stride=stride, bias=False,
                ),
                nn.BatchNorm3d(planes * block.expansion),
            )

        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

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

    # ── Forward ───────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        return self.fc(x)


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def resnet18_3d(num_classes: int = 4, dropout: float = 0.5) -> ResNet3D:
    """Build a 3D ResNet-18 with random weight initialisation."""
    return ResNet3D(BasicBlock3D, [2, 2, 2, 2], num_classes=num_classes, dropout=dropout)
