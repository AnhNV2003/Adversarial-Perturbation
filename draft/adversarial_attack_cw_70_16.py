import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from adversarial_attack_pgd import (
    Config,
    WideResNet,
    create_dataloaders,
    denormalize_batch,
    ensure_cifar10,
    evaluate_clean,
    evaluate_under_attack,
    load_cifar10_arrays,
    plot_confusion_matrix,
    plot_learning_curves,
    plot_perturbation_histograms,
    plot_recall_drop,
    save_dataframe,
    set_seed,
    show_adversarial_examples,
    train_one_epoch,
)

try:
    import torchattacks
except ImportError as exc:
    raise SystemExit(
        "Missing dependency `torchattacks`. Install it with `pip install torchattacks`."
    ) from exc


DEFAULT_CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train WideResNet-70-16 on CIFAR-10 and evaluate CW adversarial robustness."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/adversarial_attack_cw_70_16"),
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--cifar-url", type=str, default=DEFAULT_CIFAR10_URL)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=128,
        help="Lower default batch size than WRN-28-10 because WRN-70-16 is much larger.",
    )
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cw-c",
        type=float,
        default=1.0,
        help="CW c parameter. torchattacks docs list default c=1.",
    )
    parser.add_argument(
        "--cw-kappa",
        type=float,
        default=0.0,
        help="CW confidence parameter (kappa).",
    )
    parser.add_argument(
        "--cw-steps",
        type=int,
        default=50,
        help="CW optimization steps. torchattacks docs list default steps=50.",
    )
    parser.add_argument(
        "--cw-lr",
        type=float,
        default=0.01,
        help="CW Adam learning rate. torchattacks docs list default lr=0.01.",
    )
    parser.add_argument("--max-adv-examples", type=int, default=8)
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config()
    cfg.seed = args.seed
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg.lr = args.lr
    cfg.model_name = "WideResNet-70-16"
    return cfg


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    set_seed(cfg.seed)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "wrn70_16_cifar10_best.pt"

    cifar_root = ensure_cifar10(args.data_root, args.download, args.cifar_url)
    print(f"Using CIFAR-10 from {cifar_root}")
    print(f"Using device: {cfg.device}")

    train_images, train_labels, test_images, test_labels, class_names = load_cifar10_arrays(cifar_root)
    train_loader, val_loader, test_loader = create_dataloaders(
        train_images, train_labels, test_images, test_labels, cfg
    )

    summary_df = pd.DataFrame(
        {
            "split": ["train", "test"],
            "num_samples": [len(train_labels), len(test_labels)],
            "num_classes": [len(class_names), len(class_names)],
            "image_height": [32, 32],
            "image_width": [32, 32],
            "channels": [3, 3],
        }
    )
    save_dataframe(summary_df, output_dir / "dataset_summary.csv")

    model = WideResNet(depth=70, widen_factor=16, num_classes=cfg.num_classes, drop_rate=0.0).to(cfg.device)
    num_params_million = sum(param.numel() for param in model.parameters()) / 1e6
    print(f"Model: {cfg.model_name} ({num_params_million:.2f}M params)")

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=cfg.lr,
        momentum=cfg.momentum,
        weight_decay=cfg.weight_decay,
        nesterov=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = 0.0
    start_time = time.time()
    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, cfg.device)
        val_loss, val_acc, _, _ = evaluate_clean(model, val_loader, criterion, cfg.device)
        current_lr = optimizer.param_groups[0]["lr"]

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)

        scheduler.step()
        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | lr={current_lr:.5f} | "
            f"train_loss={train_loss:.4f} | train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} | val_acc={val_acc:.4f}"
        )

    elapsed = time.time() - start_time
    print(f"Training finished in {elapsed / 60:.2f} minutes")
    print(f"Best val_acc={best_val_acc:.4f}")

    history_df = pd.DataFrame(history)
    save_dataframe(history_df, output_dir / "history.csv")
    plot_learning_curves(history_df, output_dir)

    model.load_state_dict(torch.load(checkpoint_path, map_location=cfg.device))

    test_loss_clean, test_acc_clean, y_true_clean, y_pred_clean = evaluate_clean(
        model, test_loader, criterion, cfg.device
    )
    clean_summary = pd.DataFrame(
        {
            "metric": ["test_loss_clean", "test_acc_clean"],
            "value": [test_loss_clean, test_acc_clean],
        }
    )
    clean_summary.to_csv(output_dir / "clean_summary.csv", index=False)

    report_clean = pd.DataFrame(
        classification_report(y_true_clean, y_pred_clean, target_names=class_names, output_dict=True)
    ).T
    save_dataframe(report_clean, output_dir / "report_clean.csv")
    cm_clean = confusion_matrix(y_true_clean, y_pred_clean)
    plot_confusion_matrix(
        cm_clean,
        class_names,
        "Confusion Matrix on Clean Test Set",
        "Blues",
        output_dir / "confusion_matrix_clean.png",
    )

    attack = torchattacks.CW(
        model,
        c=args.cw_c,
        kappa=args.cw_kappa,
        steps=args.cw_steps,
        lr=args.cw_lr,
    )
    attack.set_normalization_used(mean=cfg.mean, std=cfg.std)

    adv_acc, y_true_adv, y_pred_adv, clean_images_norm, adv_images_norm = evaluate_under_attack(
        model, test_loader, attack, cfg.device
    )

    clean_correct_mask = y_pred_clean == y_true_clean
    successful_attack_mask = clean_correct_mask & (y_pred_adv != y_true_adv)
    attack_success_rate = successful_attack_mask.sum() / max(clean_correct_mask.sum(), 1)

    comparison_df = pd.DataFrame(
        {
            "metric": [
                "clean_test_accuracy",
                "adversarial_test_accuracy",
                "attack_success_rate_on_originally_correct_samples",
                "cw_c",
                "cw_kappa",
                "cw_steps",
                "cw_lr",
            ],
            "value": [
                test_acc_clean,
                adv_acc,
                attack_success_rate,
                args.cw_c,
                args.cw_kappa,
                args.cw_steps,
                args.cw_lr,
            ],
        }
    )
    comparison_df.to_csv(output_dir / "comparison.csv", index=False)

    report_adv = pd.DataFrame(
        classification_report(y_true_adv, y_pred_adv, target_names=class_names, output_dict=True)
    ).T
    save_dataframe(report_adv, output_dir / "report_adv.csv")
    cm_adv = confusion_matrix(y_true_adv, y_pred_adv)
    plot_confusion_matrix(
        cm_adv,
        class_names,
        "Confusion Matrix on CW Adversarial Test Set",
        "Reds",
        output_dir / "confusion_matrix_adv.png",
    )

    clean_report_core = report_clean.loc[class_names, ["precision", "recall", "f1-score"]].copy()
    adv_report_core = report_adv.loc[class_names, ["precision", "recall", "f1-score"]].copy()
    clean_report_core.columns = [f"clean_{column}" for column in clean_report_core.columns]
    adv_report_core.columns = [f"adv_{column}" for column in adv_report_core.columns]
    class_comparison = pd.concat([clean_report_core, adv_report_core], axis=1)
    class_comparison["recall_drop"] = class_comparison["clean_recall"] - class_comparison["adv_recall"]
    class_comparison["f1_drop"] = class_comparison["clean_f1-score"] - class_comparison["adv_f1-score"]
    save_dataframe(
        class_comparison.sort_values("recall_drop", ascending=False),
        output_dir / "class_comparison.csv",
    )
    plot_recall_drop(class_comparison, output_dir / "recall_drop.png")

    clean_images = denormalize_batch(clean_images_norm, cfg.mean, cfg.std).clamp(0, 1)
    adv_images = denormalize_batch(adv_images_norm, cfg.mean, cfg.std).clamp(0, 1)
    delta = adv_images - clean_images

    linf_per_sample = delta.abs().amax(dim=(1, 2, 3)).numpy()
    l2_per_sample = torch.norm(delta.view(delta.size(0), -1), p=2, dim=1).numpy()

    perturbation_df = pd.DataFrame({"linf": linf_per_sample, "l2": l2_per_sample})
    save_dataframe(perturbation_df.describe().T, output_dir / "perturbation_summary.csv")
    plot_perturbation_histograms(perturbation_df, output_dir / "perturbation_histograms.png")

    show_adversarial_examples(
        clean_images,
        adv_images,
        y_true_adv,
        y_pred_clean,
        y_pred_adv,
        class_names,
        output_dir / "adversarial_examples.png",
        max_samples=args.max_adv_examples,
    )

    final_summary = pd.DataFrame(
        {
            "model": [cfg.model_name],
            "dataset": ["CIFAR-10"],
            "clean_test_acc": [test_acc_clean],
            "cw_adv_acc": [adv_acc],
            "attack_success_rate": [attack_success_rate],
            "cw_c": [args.cw_c],
            "cw_kappa": [args.cw_kappa],
            "cw_steps": [args.cw_steps],
            "cw_lr": [args.cw_lr],
            "epochs": [cfg.epochs],
            "batch_size": [cfg.batch_size],
        }
    )
    final_summary.to_csv(output_dir / "final_summary.csv", index=False)
    print("\nFinal summary")
    print(final_summary.to_string(index=False))
    print(f"\nArtifacts saved to {output_dir}")


if __name__ == "__main__":
    main()
