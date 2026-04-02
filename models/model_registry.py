"""Model registry and dynamic loader for image classification models."""

from __future__ import annotations

from importlib import import_module
from typing import Any, Callable

import torch.nn as nn

from .efficientnet_v2_l import build_efficientnet_v2_l
from .efficientnet_v2_s import build_efficientnet_v2_s
from .wrn_28_10 import build_wrn_28_10
from .wrn_70_16 import build_wrn_70_16


ModelBuilder = Callable[..., nn.Module]


def _wrap_builder(builder: Callable[..., nn.Module]) -> ModelBuilder:
    def wrapped(num_classes: int, **kwargs: Any) -> nn.Module:
        return builder(num_classes=num_classes, **kwargs)

    return wrapped


REGISTERED_MODELS: dict[str, ModelBuilder] = {
    "efficientnet_v2_l": _wrap_builder(build_efficientnet_v2_l),
    "efficientnet_v2_s": _wrap_builder(build_efficientnet_v2_s),
    "wrn_28_10": _wrap_builder(build_wrn_28_10),
    "wrn_70_16": _wrap_builder(build_wrn_70_16),
}


def available_models() -> list[str]:
    return sorted(REGISTERED_MODELS.keys())


def build_model(model_name: str, num_classes: int, **kwargs: Any) -> nn.Module:
    if model_name in REGISTERED_MODELS:
        return REGISTERED_MODELS[model_name](num_classes, **kwargs)

    if ":" not in model_name:
        raise ValueError(
            f"Unknown model '{model_name}'. Available registered models: {', '.join(available_models())}. "
            "You can also pass a dynamic builder path like 'my_module:build_model'."
        )

    module_name, builder_name = model_name.split(":", 1)
    module = import_module(module_name)
    builder = getattr(module, builder_name)
    model = builder(num_classes=num_classes, **kwargs)
    if not isinstance(model, nn.Module):
        raise TypeError(f"Builder '{model_name}' did not return a torch.nn.Module.")
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters())


__all__ = ["REGISTERED_MODELS", "available_models", "build_model", "count_parameters"]
