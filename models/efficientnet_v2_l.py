"""Importable EfficientNetV2-L model definition."""

from __future__ import annotations

import torch.nn as nn
from torchvision.models import efficientnet_v2_l


MODEL_NAME = "EfficientNetV2-L"


def build_efficientnet_v2_l(num_classes: int = 100, **_: object) -> nn.Module:
    return efficientnet_v2_l(weights=None, num_classes=num_classes)


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


__all__ = ["MODEL_NAME", "build_efficientnet_v2_l", "count_parameters"]
