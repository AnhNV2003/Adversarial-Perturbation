"""Shared MLflow helpers for training scripts."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import numpy as np
import torch
import requests


def import_mlflow_or_raise():
    try:
        import mlflow
        import mlflow.pytorch
        from mlflow.models import infer_signature
    except ImportError as exc:
        raise SystemExit(
            "MLflow integration requested, but `mlflow` is not installed. "
            "Install requirements-mlflow.txt in the training environment."
        ) from exc
    return mlflow, infer_signature


def parse_mlflow_tags(tag_items: list[str] | None) -> dict[str, str]:
    tags: dict[str, str] = {}
    if not tag_items:
        return tags
    for item in tag_items:
        if "=" not in item:
            raise ValueError(f"Invalid --mlflow-tag '{item}'. Expected key=value format.")
        key, value = item.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ValueError(f"Invalid --mlflow-tag '{item}'. Tag key cannot be empty.")
        tags[key] = value
    return tags


def setup_mlflow_tracking(
    *,
    mlflow,
    tracking_uri: str,
    experiment_name: str,
    run_name: str | None,
    tags: dict[str, str],
    log_system_metrics: bool,
    system_metrics_sampling_interval: int,
    system_metrics_samples_before_logging: int,
    nested: bool,
):
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    if log_system_metrics:
        mlflow.set_system_metrics_sampling_interval(system_metrics_sampling_interval)
        mlflow.set_system_metrics_samples_before_logging(system_metrics_samples_before_logging)
    return mlflow.start_run(
        run_name=run_name,
        nested=nested,
        log_system_metrics=log_system_metrics,
        tags=tags,
    )


def check_mlflow_server_health(tracking_uri: str, timeout: float = 5.0) -> None:
    if not tracking_uri.startswith(("http://", "https://")):
        return
    health_url = tracking_uri.rstrip("/") + "/health"
    try:
        response = requests.get(health_url, timeout=timeout)
        response.raise_for_status()
    except Exception as exc:
        raise SystemExit(
            f"MLflow server is not reachable at {health_url}. "
            "Start the MLflow service first or disable --use-mlflow."
        ) from exc


def infer_model_signature(model: torch.nn.Module, loader, device: str, infer_signature):
    model.eval()
    images, _ = next(iter(loader))
    sample_inputs = images[: min(8, images.size(0))].to(device)
    with torch.no_grad():
        sample_outputs = model(sample_inputs)
    input_example = sample_inputs.detach().cpu().numpy()
    output_example = sample_outputs.detach().cpu().numpy()
    signature = infer_signature(input_example, output_example)
    return signature, input_example


def log_common_artifacts(
    *,
    mlflow,
    script_path: Path,
    model: torch.nn.Module,
    extra_paths: list[Path] | None = None,
) -> None:
    artifact_paths = [script_path]
    model_source = inspect.getsourcefile(model.__class__)
    if model_source:
        artifact_paths.append(Path(model_source))
    if extra_paths:
        artifact_paths.extend(extra_paths)

    seen: set[Path] = set()
    for path in artifact_paths:
        resolved = path.resolve()
        if resolved in seen or not resolved.exists():
            continue
        seen.add(resolved)
        mlflow.log_artifact(str(resolved), artifact_path="code")


def to_builtin(value: Any) -> Any:
    if isinstance(value, (np.generic,)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value
