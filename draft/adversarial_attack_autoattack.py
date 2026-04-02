import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from autoattack import AutoAttack
from sklearn.metrics import classification_report, confusion_matrix

from adversarial_attack_pgd import (
    Config,
    WideResNet,
    create_dataloaders,
    ensure_cifar10,
    evaluate_clean,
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


DEFAULT_CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


class NormalizedModel(nn.Module):
    def __init__(self, model: nn.Module, mean: tuple[float, float, float], std: tuple[float, float, float]):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.mean) / self.std
        return self.model(x)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train WideResNet on CIFAR-10 and evaluate AutoAttack robustness."
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/adversarial_attack_autoattack"),
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--cifar-url", type=str, default=DEFAULT_CIFAR10_URL)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--aa-norm", type=str, default="Linf", choices=["Linf", "L2", "L1"])
    parser.add_argument("--aa-eps", type=float, default=8 / 255)
    parser.add_argument("--aa-version", type=str, default="standard", choices=["standard", "plus", "rand"])
    parser.add_argument(
        "--aa-batch-size",
        type=int,
        default=128,
        help="Batch size passed to AutoAttack run_standard_evaluation(..., bs=...).",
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
    cfg.eps = args.aa_eps
    return cfg


def build_raw_test_tensors(test_images: np.ndarray, test_labels: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    x_test = torch.from_numpy(test_images).permute(0, 3, 1, 2).float() / 255.0
    y_test = torch.from_numpy(test_labels).long()
    return x_test, y_test


@torch.no_grad()
def predict_on_raw_inputs(model: nn.Module, images: torch.Tensor, device: str, batch_size: int) -> np.ndarray:
    model.eval()
    preds = []
    for start in range(0, len(images), batch_size):
        batch = images[start : start + batch_size].to(device)
        logits = model(batch)
        preds.append(logits.argmax(dim=1).cpu())
    return torch.cat(preds).numpy()


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    set_seed(cfg.seed)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "wrn28_10_cifar10_best.pt"
    aa_log_path = output_dir / "autoattack_log.txt"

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

    model = WideResNet(depth=28, widen_factor=10, num_classes=cfg.num_classes, drop_rate=0.0).to(cfg.device)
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

    wrapped_model = NormalizedModel(model, cfg.mean, cfg.std).to(cfg.device)
    wrapped_model.eval()
    x_test_raw, y_test = build_raw_test_tensors(test_images, test_labels)

    adversary = AutoAttack(
        wrapped_model,
        norm=args.aa_norm,
        eps=args.aa_eps,
        version=args.aa_version,
        log_path=str(aa_log_path),
    )
    adversary.seed = cfg.seed
    adv_images = adversary.run_standard_evaluation(
        x_test_raw.to(cfg.device),
        y_test.to(cfg.device),
        bs=args.aa_batch_size,
    )
    adv_images = adv_images.detach().cpu()
    y_true_adv = y_test.numpy()
    y_pred_adv = predict_on_raw_inputs(wrapped_model, adv_images, cfg.device, args.aa_batch_size)
    adv_acc = (y_pred_adv == y_true_adv).mean()

    clean_correct_mask = y_pred_clean == y_true_clean
    successful_attack_mask = clean_correct_mask & (y_pred_adv != y_true_adv)
    attack_success_rate = successful_attack_mask.sum() / max(clean_correct_mask.sum(), 1)

    comparison_df = pd.DataFrame(
        {
            "metric": [
                "clean_test_accuracy",
                "adversarial_test_accuracy",
                "attack_success_rate_on_originally_correct_samples",
                "aa_norm",
                "aa_eps",
                "aa_version",
                "aa_batch_size",
            ],
            "value": [
                test_acc_clean,
                adv_acc,
                attack_success_rate,
                args.aa_norm,
                args.aa_eps,
                args.aa_version,
                args.aa_batch_size,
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
        f"Confusion Matrix on AutoAttack ({args.aa_version}) Test Set",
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

    clean_images = x_test_raw.cpu()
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
            "autoattack_adv_acc": [adv_acc],
            "attack_success_rate": [attack_success_rate],
            "aa_norm": [args.aa_norm],
            "aa_eps": [args.aa_eps],
            "aa_version": [args.aa_version],
            "aa_batch_size": [args.aa_batch_size],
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
