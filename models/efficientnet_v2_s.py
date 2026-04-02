"""Importable EfficientNetV2-S model definition."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import efficientnet_v2_s


MODEL_NAME = "EfficientNetV2-S"


def build_efficientnet_v2_s(num_classes: int = 100, **_: object) -> nn.Module:
    return efficientnet_v2_s(weights=None, num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


__all__ = ["MODEL_NAME", "build_efficientnet_v2_s", "count_parameters"]
