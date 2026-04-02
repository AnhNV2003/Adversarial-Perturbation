"""Train a registered model on CIFAR-100 with a fixed official-test split."""

from __future__ import annotations

import argparse
import time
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
    train_one_epoch,
)
from models.model_registry import available_models, build_model, count_parameters
from tracking.mlflow_tracking import (
    check_mlflow_server_health,
    import_mlflow_or_raise,
    infer_model_signature,
    log_common_artifacts,
    parse_mlflow_tags,
    setup_mlflow_tracking,
    to_builtin,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("/mnt/phd/vlm/data"))
    parser.add_argument("--output-dir", type=Path, default=Path("/mnt/phd/vlm/outputs/cifar100_train"))
    parser.add_argument(
        "--model-name",
        type=str,
        default="wrn_28_10",
        help=(
            "Registered model name or dynamic builder path module:function. "
            f"Built-ins: {', '.join(available_models())}"
        ),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--scheduler", type=str, choices=("cosine", "multistep"), default="cosine")
    parser.add_argument(
        "--lr-milestones",
        type=str,
        default="60,120,160",
        help="Comma-separated milestones for MultiStepLR. Ignored for cosine.",
    )
    parser.add_argument("--lr-gamma", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--drop-rate", type=float, default=0.3)
    parser.add_argument("--random-erasing-p", type=float, default=0.25)
    parser.add_argument("--train-val-split", type=float, default=0.1)
    parser.add_argument("--disable-early-stop", action="store_true")
    parser.add_argument("--early-stop-patience", type=int, default=15)
    parser.add_argument("--early-stop-min-delta", type=float, default=0.001)
    parser.add_argument("--early-stop-start-epoch", type=int, default=20)
    parser.add_argument("--use-mlflow", action="store_true")
    parser.add_argument("--mlflow-tracking-uri", type=str, default="http://127.0.0.1:5000")
    parser.add_argument("--mlflow-experiment", type=str, default="cifar100-training")
    parser.add_argument("--mlflow-run-name", type=str, default=None)
    parser.add_argument("--mlflow-log-model", action="store_true")
    parser.add_argument("--mlflow-log-system-metrics", action="store_true")
    parser.add_argument("--mlflow-nested", action="store_true")
    parser.add_argument("--mlflow-timeout", type=float, default=5.0)
    parser.add_argument("--mlflow-system-metrics-sampling-interval", type=int, default=10)
    parser.add_argument("--mlflow-system-metrics-samples-before-logging", type=int, default=1)
    parser.add_argument(
        "--mlflow-tag",
        action="append",
        default=[],
        help="Extra MLflow tags in key=value format. Can be passed multiple times.",
    )
    return parser.parse_args()


def sanitize_name(model_name: str) -> str:
    return model_name.replace(":", "__").replace("/", "_")


def parse_milestones(raw: str) -> list[int]:
    raw = raw.strip()
    if not raw:
        return []
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def main() -> None:
    args = parse_args()
    cfg = CIFAR100Config(
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        random_erasing_p=args.random_erasing_p,
        train_val_split=args.train_val_split,
    )

    set_seed(cfg.seed)
    cifar_root = find_cifar100_root(args.data_root)
    train_images, train_labels, test_images, test_labels, _ = load_cifar100_arrays(cifar_root)
    train_loader, val_loader, test_loader = create_dataloaders(
        train_images=train_images,
        train_labels=train_labels,
        test_images=test_images,
        test_labels=test_labels,
        cfg=cfg,
    )

    model = build_model(
        args.model_name,
        num_classes=cfg.num_classes,
        drop_rate=args.drop_rate,
    ).to(cfg.device)
    param_count = count_parameters(model)
    print(f"Model: {args.model_name} ({param_count / 1_000_000:.2f}M params)")
    val_size = len(val_loader.dataset) if val_loader is not None else 0
    print(f"Split: train={len(train_loader.dataset)}, val={val_size}, test={len(test_loader.dataset)}")
    print(
        f"Regularization: label_smoothing={cfg.label_smoothing}, "
        f"weight_decay={cfg.weight_decay}, drop_rate={args.drop_rate}, "
        f"random_erasing_p={cfg.random_erasing_p}"
    )
    print(
        f"Scheduler: type={args.scheduler}, milestones={args.lr_milestones}, gamma={args.lr_gamma}"
    )
    print(
        f"Early stopping: enabled={not args.disable_early_stop}, monitor=val_acc, "
        f"patience={args.early_stop_patience}, min_delta={args.early_stop_min_delta}, "
        f"start_epoch={args.early_stop_start_epoch}"
    )

    dataset_summary = {
        "dataset": "CIFAR-100",
        "data_root": str(args.data_root),
        "cifar_root": str(cifar_root),
        "train_size": len(train_loader.dataset),
        "val_size": val_size,
        "test_size": len(test_loader.dataset),
        "num_classes": cfg.num_classes,
        "image_size": cfg.image_size,
        "mean": list(cfg.mean),
        "std": list(cfg.std),
        "train_val_split": cfg.train_val_split,
    }
    run_params = {
        "dataset": "CIFAR-100",
        "model_name": args.model_name,
        "num_params": param_count,
        "epochs": cfg.epochs,
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "lr": cfg.lr,
        "scheduler": args.scheduler,
        "lr_milestones": args.lr_milestones,
        "lr_gamma": args.lr_gamma,
        "momentum": cfg.momentum,
        "weight_decay": cfg.weight_decay,
        "label_smoothing": cfg.label_smoothing,
        "drop_rate": args.drop_rate,
        "random_erasing_p": cfg.random_erasing_p,
        "seed": cfg.seed,
        "train_val_split": cfg.train_val_split,
        "device": cfg.device,
        "early_stop_enabled": not args.disable_early_stop,
        "early_stop_monitor": "val_acc",
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
        "early_stop_start_epoch": args.early_stop_start_epoch,
    }
    mlflow_run_context = None
    mlflow_run = None
    mlflow = None
    if args.use_mlflow:
        check_mlflow_server_health(args.mlflow_tracking_uri, timeout=args.mlflow_timeout)
        mlflow, infer_signature = import_mlflow_or_raise()
        mlflow_tags = parse_mlflow_tags(args.mlflow_tag)
        mlflow_tags.update(
            {
                "project": "vlm-cifar100",
                "dataset": "CIFAR-100",
                "model_name": args.model_name,
                "script": "train_cifar100.py",
            }
        )
        mlflow_run_context = setup_mlflow_tracking(
            mlflow=mlflow,
            tracking_uri=args.mlflow_tracking_uri,
            experiment_name=args.mlflow_experiment,
            run_name=args.mlflow_run_name,
            tags=mlflow_tags,
            log_system_metrics=args.mlflow_log_system_metrics,
            system_metrics_sampling_interval=args.mlflow_system_metrics_sampling_interval,
            system_metrics_samples_before_logging=args.mlflow_system_metrics_samples_before_logging,
            nested=args.mlflow_nested,
        )
        mlflow_run = mlflow_run_context.__enter__()
        mlflow.log_params({key: to_builtin(value) for key, value in run_params.items()})
        mlflow.log_dict(dataset_summary, "metadata/dataset_summary.json")
        log_common_artifacts(
            mlflow=mlflow,
            script_path=Path(__file__),
            model=model,
            extra_paths=[
                Path("/mnt/phd/vlm/pipelines/cifar100_pipeline.py"),
                Path("/mnt/phd/vlm/models/model_registry.py"),
                Path("/mnt/phd/vlm/requirements.txt"),
                Path("/mnt/phd/vlm/requirements-mlflow.txt"),
            ],
        )

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=True,
    )
    milestones = parse_milestones(args.lr_milestones)
    if args.scheduler == "multistep":
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=milestones,
            gamma=args.lr_gamma,
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    model_dir = args.output_dir / sanitize_name(args.model_name)
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / "best.pt"
    history = []
    best_val_acc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device)
        if val_loader is not None:
            val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, cfg.device)
        else:
            val_loss = float("nan")
            val_acc = float("nan")

        lr = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "epoch": epoch,
                "lr": lr,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | lr={lr:.5f} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )
        if mlflow is not None:
            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    "learning_rate": lr,
                },
                step=epoch,
            )

        if val_loader is not None:
            improved = val_acc > best_val_acc + args.early_stop_min_delta
            if improved:
                best_val_acc = val_acc
                best_epoch = epoch
                epochs_without_improvement = 0
                torch.save(model.state_dict(), checkpoint_path)
                if mlflow is not None:
                    mlflow.log_metric("best_val_acc", best_val_acc, step=epoch)
                    mlflow.log_metric("best_epoch", best_epoch, step=epoch)
            elif epoch >= args.early_stop_start_epoch:
                epochs_without_improvement += 1
        else:
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)

        scheduler.step()

        if (
            val_loader is not None
            and
            not args.disable_early_stop
            and epoch >= args.early_stop_start_epoch
            and epochs_without_improvement >= args.early_stop_patience
        ):
            print(
                f"Early stopping triggered at epoch {epoch}. "
                f"Best val_acc={best_val_acc:.4f} at epoch {best_epoch}."
            )
            if mlflow is not None:
                mlflow.log_metric("early_stop_triggered", 1)
                mlflow.log_metric("stopped_epoch", epoch)
            break

    elapsed_minutes = (time.time() - start_time) / 60.0
    print(f"Training finished in {elapsed_minutes:.2f} minutes")
    if val_loader is not None:
        print(f"Best val_acc={best_val_acc:.4f}")
    else:
        print("Best val_acc=N/A (train_val_split=0.0)")

    history_df = pd.DataFrame(history)
    history_path = model_dir / "history.csv"
    history_df.to_csv(history_path, index=False)

    model.load_state_dict(torch.load(checkpoint_path, map_location=cfg.device))
    test_loss, test_acc, _, _ = evaluate(model, test_loader, criterion, cfg.device)

    final_best_val_acc = best_val_acc if val_loader is not None else float("nan")

    summary_df = pd.DataFrame(
        {
            "dataset": ["CIFAR-100"],
            "model_name": [args.model_name],
            "num_params": [param_count],
            "train_size": [len(train_loader.dataset)],
            "val_size": [val_size],
            "test_size": [len(test_loader.dataset)],
            "best_val_acc": [final_best_val_acc],
            "best_epoch": [best_epoch],
            "test_loss": [test_loss],
            "test_acc": [test_acc],
            "epochs": [cfg.epochs],
            "batch_size": [cfg.batch_size],
            "scheduler": [args.scheduler],
            "lr_milestones": [args.lr_milestones],
            "lr_gamma": [args.lr_gamma],
            "label_smoothing": [cfg.label_smoothing],
            "weight_decay": [cfg.weight_decay],
            "drop_rate": [args.drop_rate],
            "random_erasing_p": [cfg.random_erasing_p],
            "early_stop_enabled": [not args.disable_early_stop],
            "early_stop_patience": [args.early_stop_patience],
            "early_stop_min_delta": [args.early_stop_min_delta],
            "early_stop_start_epoch": [args.early_stop_start_epoch],
            "checkpoint_path": [str(checkpoint_path)],
            "mlflow_run_id": [mlflow_run.info.run_id if mlflow_run is not None else None],
        }
    )
    summary_df.to_csv(model_dir / "train_summary.csv", index=False)
    print(summary_df.to_string(index=False))
    print(f"Outputs saved to: {model_dir}")

    if mlflow is not None:
        mlflow.log_metrics(
            {
                "final/best_val_acc": final_best_val_acc,
                "final/best_epoch": best_epoch,
                "final/test_loss": test_loss,
                "final/test_acc": test_acc,
                "final/train_minutes": elapsed_minutes,
            }
        )
        mlflow.log_artifact(str(history_path), artifact_path="reports")
        mlflow.log_artifact(str(model_dir / "train_summary.csv"), artifact_path="reports")
        mlflow.log_artifact(str(checkpoint_path), artifact_path="checkpoints")
        mlflow.log_table(history_df, artifact_file="reports/history.json")
        mlflow.log_table(summary_df, artifact_file="reports/train_summary.json")
        if args.mlflow_log_model:
            signature, input_example = infer_model_signature(
                model=model,
                loader=test_loader,
                device=cfg.device,
                infer_signature=infer_signature,
            )
            mlflow.pytorch.log_model(
                model,
                name="model",
                signature=signature,
                input_example=input_example,
                params={key: to_builtin(value) for key, value in run_params.items()},
                metadata={
                    "dataset": "CIFAR-100",
                    "checkpoint_path": str(checkpoint_path),
                    "best_val_acc": final_best_val_acc,
                    "test_acc": test_acc,
                },
                tags={
                    "model_name": args.model_name,
                    "dataset": "CIFAR-100",
                },
                model_type="classifier",
            )
        mlflow_run_context.__exit__(None, None, None)


if __name__ == "__main__":
    main()
