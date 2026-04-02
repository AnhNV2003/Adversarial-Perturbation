"""Evaluate a registered model checkpoint on CIFAR-100 test split."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn

from pipelines.cifar100_pipeline import (
    CIFAR100Config,
    create_dataloaders,
    evaluate,
    find_cifar100_root,
    load_cifar100_arrays,
    set_seed,
)
from models.model_registry import available_models, build_model, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/phd/vlm/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/mnt/phd/vlm/outputs/cifar100_test"))
    parser.add_argument(
        "--model-name",
        type=str,
        default="wrn_28_10",
        help=(
            "Registered model name or dynamic builder path module:function. "
            f"Built-ins: {', '.join(available_models())}"
        ),
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-val-split", type=float, default=0.1)
    return parser.parse_args()


def sanitize_name(model_name: str) -> str:
    return model_name.replace(":", "__").replace("/", "_")


def main() -> None:
    args = parse_args()
    cfg = CIFAR100Config(
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        train_val_split=args.train_val_split,
    )

    set_seed(cfg.seed)
    cifar_root = find_cifar100_root(args.data_root)
    train_images, train_labels, test_images, test_labels, _ = load_cifar100_arrays(cifar_root)
    _, _, test_loader = create_dataloaders(
        train_images=train_images,
        train_labels=train_labels,
        test_images=test_images,
        test_labels=test_labels,
        cfg=cfg,
    )

    model = build_model(args.model_name, num_classes=cfg.num_classes).to(cfg.device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=cfg.device))
    param_count = count_parameters(model)

    criterion = nn.CrossEntropyLoss()
    test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, cfg.device)

    output_dir = args.output_dir / sanitize_name(args.model_name)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(
        {
            "dataset": ["CIFAR-100"],
            "model_name": [args.model_name],
            "num_params": [param_count],
            "test_size": [len(test_loader.dataset)],
            "test_loss": [test_loss],
            "test_acc": [test_acc],
            "checkpoint": [str(args.checkpoint)],
        }
    )
    summary_df.to_csv(output_dir / "test_summary.csv", index=False)
    print(summary_df.to_string(index=False))
    print(f"Outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
