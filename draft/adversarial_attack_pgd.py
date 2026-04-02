import argparse
import pickle
import random
import tarfile
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    import torchattacks
except ImportError as exc:
    raise SystemExit(
        "Missing dependency `torchattacks`. Install it with `pip install torchattacks`."
    ) from exc


DEFAULT_CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


@dataclass
class Config:
    seed: int = 42
    image_size: int = 32
    num_classes: int = 10
    batch_size: int = 128
    num_workers: int = 2
    epochs: int = 20
    lr: float = 0.1
    weight_decay: float = 5e-4
    momentum: float = 0.9
    label_smoothing: float = 0.0
    train_val_split: float = 0.1
    model_name: str = "WideResNet-28-10"
    eps: float = 8 / 255
    alpha: float = 2 / 255
    pgd_steps: int = 10
    mean: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
    std: tuple[float, float, float] = (0.2470, 0.2435, 0.2616)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train WideResNet on CIFAR-10 and evaluate PGD adversarial robustness."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Directory containing cifar-10-batches-py or cifar-10-python.tar.gz.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/adversarial_attack_base"),
        help="Directory to store checkpoints, CSV summaries, and figures.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download CIFAR-10 Python archive if it is missing.",
    )
    parser.add_argument(
        "--cifar-url",
        type=str,
        default=DEFAULT_CIFAR10_URL,
        help="Download URL for the CIFAR-10 Python archive.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eps", type=float, default=8 / 255)
    parser.add_argument("--alpha", type=float, default=2 / 255)
    parser.add_argument("--pgd-steps", type=int, default=10)
    parser.add_argument(
        "--max-adv-examples",
        type=int,
        default=8,
        help="Maximum successful adversarial examples to visualize.",
    )
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> Config:
    cfg = Config()
    cfg.seed = args.seed
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.num_workers = args.num_workers
    cfg.lr = args.lr
    cfg.eps = args.eps
    cfg.alpha = args.alpha
    cfg.pgd_steps = args.pgd_steps
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_cifar10(data_root: Path, download: bool, url: str) -> Path:
    data_root.mkdir(parents=True, exist_ok=True)
    extracted_dir = data_root / "cifar-10-batches-py"
    archive_path = data_root / "cifar-10-python.tar.gz"

    if extracted_dir.exists():
        return extracted_dir

    if archive_path.exists():
        extract_cifar10_archive(archive_path, data_root)
        return extracted_dir

    if not download:
        raise FileNotFoundError(
            f"Could not find {extracted_dir} or {archive_path}. "
            "Pass --download to fetch CIFAR-10 automatically."
        )

    print(f"Downloading CIFAR-10 from {url} to {archive_path}")
    urllib.request.urlretrieve(url, archive_path)
    extract_cifar10_archive(archive_path, data_root)
    return extracted_dir


def extract_cifar10_archive(archive_path: Path, dest_root: Path) -> None:
    print(f"Extracting {archive_path} into {dest_root}")
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(dest_root)


def load_pickle(file_path: Path) -> dict:
    with open(file_path, "rb") as handle:
        return pickle.load(handle, encoding="bytes")


def load_cifar10_arrays(cifar_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    meta = load_pickle(cifar_root / "batches.meta")
    class_names = [name.decode("utf-8") for name in meta[b"label_names"]]

    train_images = []
    train_labels: list[int] = []
    for batch_idx in range(1, 6):
        batch = load_pickle(cifar_root / f"data_batch_{batch_idx}")
        train_images.append(batch[b"data"])
        train_labels.extend(batch[b"labels"])

    train_images = np.concatenate(train_images, axis=0)
    train_labels_np = np.array(train_labels)

    test_batch = load_pickle(cifar_root / "test_batch")
    test_images = test_batch[b"data"]
    test_labels = np.array(test_batch[b"labels"])

    train_images = train_images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    test_images = test_images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)

    return train_images, train_labels_np, test_images, test_labels, class_names


class CIFAR10ArrayDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        image = Image.fromarray(self.images[idx])
        label = int(self.labels[idx])
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def create_dataloaders(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    cfg: Config,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(cfg.mean, cfg.std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(cfg.mean, cfg.std),
        ]
    )

    num_train = len(train_images)
    indices = np.arange(num_train)
    np.random.shuffle(indices)

    val_size = int(num_train * cfg.train_val_split)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_dataset = CIFAR10ArrayDataset(
        train_images[train_indices],
        train_labels[train_indices],
        transform=train_transform,
    )
    val_dataset = CIFAR10ArrayDataset(
        train_images[val_indices],
        train_labels[val_indices],
        transform=eval_transform,
    )
    test_dataset = CIFAR10ArrayDataset(test_images, test_labels, transform=eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader


class BasicBlock(nn.Module):
    def __init__(self, in_planes: int, out_planes: int, stride: int, drop_rate: float = 0.0):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(
            in_planes, out_planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_planes)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_planes, out_planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.drop_rate = drop_rate
        self.equal_in_out = in_planes == out_planes
        self.shortcut = (
            None
            if self.equal_in_out
            else nn.Conv2d(
                in_planes, out_planes, kernel_size=1, stride=stride, padding=0, bias=False
            )
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.equal_in_out:
            x = self.relu1(self.bn1(x))
            out = x
        else:
            out = self.relu1(self.bn1(x))
        out = self.conv1(out)
        out = self.relu2(self.bn2(out))
        if self.drop_rate > 0:
            out = F.dropout(out, p=self.drop_rate, training=self.training)
        out = self.conv2(out)
        return out + (x if self.equal_in_out else self.shortcut(x))


class NetworkBlock(nn.Module):
    def __init__(
        self,
        nb_layers: int,
        in_planes: int,
        out_planes: int,
        block: type[BasicBlock],
        stride: int,
        drop_rate: float = 0.0,
    ):
        super().__init__()
        layers = []
        for layer_idx in range(nb_layers):
            layers.append(
                block(
                    in_planes if layer_idx == 0 else out_planes,
                    out_planes,
                    stride if layer_idx == 0 else 1,
                    drop_rate,
                )
            )
        self.layer = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x)


class WideResNet(nn.Module):
    def __init__(self, depth: int, widen_factor: int, num_classes: int, drop_rate: float = 0.0):
        super().__init__()
        if (depth - 4) % 6 != 0:
            raise ValueError("WideResNet depth must satisfy (depth - 4) % 6 == 0")

        n = (depth - 4) // 6
        k = widen_factor
        n_channels = [16, 16 * k, 32 * k, 64 * k]

        self.conv1 = nn.Conv2d(3, n_channels[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.block1 = NetworkBlock(n, n_channels[0], n_channels[1], BasicBlock, 1, drop_rate)
        self.block2 = NetworkBlock(n, n_channels[1], n_channels[2], BasicBlock, 2, drop_rate)
        self.block3 = NetworkBlock(n, n_channels[2], n_channels[3], BasicBlock, 2, drop_rate)
        self.bn1 = nn.BatchNorm2d(n_channels[3])
        self.relu = nn.ReLU(inplace=True)
        self.fc = nn.Linear(n_channels[3], num_classes)
        self.n_channels = n_channels[3]

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.constant_(module.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv1(x)
        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)
        out = self.relu(self.bn1(out))
        out = F.adaptive_avg_pool2d(out, 1)
        out = out.view(-1, self.n_channels)
        return self.fc(out)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: str,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    preds_all = []
    labels_all = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds_all.extend(logits.argmax(dim=1).detach().cpu().numpy())
        labels_all.extend(labels.detach().cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(labels_all, preds_all)
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate_clean(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    model.eval()
    running_loss = 0.0
    preds_all = []
    labels_all = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        running_loss += loss.item() * images.size(0)
        preds_all.extend(logits.argmax(dim=1).cpu().numpy())
        labels_all.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_acc = accuracy_score(labels_all, preds_all)
    return epoch_loss, epoch_acc, np.array(labels_all), np.array(preds_all)


def evaluate_under_attack(
    model: nn.Module,
    loader: DataLoader,
    attack,
    device: str,
) -> tuple[float, np.ndarray, np.ndarray, torch.Tensor, torch.Tensor]:
    model.eval()
    adv_preds_all = []
    labels_all = []
    adv_images_all = []
    clean_images_all = []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        adv_images = attack(images, labels)
        logits_adv = model(adv_images)
        preds_adv = logits_adv.argmax(dim=1)

        adv_preds_all.extend(preds_adv.detach().cpu().numpy())
        labels_all.extend(labels.detach().cpu().numpy())
        adv_images_all.append(adv_images.detach().cpu())
        clean_images_all.append(images.detach().cpu())

    adv_images_all = torch.cat(adv_images_all)
    clean_images_all = torch.cat(clean_images_all)
    labels_all_np = np.array(labels_all)
    adv_preds_all_np = np.array(adv_preds_all)
    adv_acc = accuracy_score(labels_all_np, adv_preds_all_np)
    return adv_acc, labels_all_np, adv_preds_all_np, clean_images_all, adv_images_all


def denormalize_batch(x: torch.Tensor, mean: tuple[float, float, float], std: tuple[float, float, float]) -> torch.Tensor:
    mean_t = torch.tensor(mean, dtype=x.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, dtype=x.dtype).view(1, 3, 1, 1)
    return x * std_t + mean_t


def plot_learning_curves(history_df: pd.DataFrame, output_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(history_df["epoch"], history_df["train_loss"], label="train_loss")
    axes[0].plot(history_df["epoch"], history_df["val_loss"], label="val_loss")
    axes[0].set_title("Loss Curve")
    axes[0].legend()

    axes[1].plot(history_df["epoch"], history_df["train_acc"], label="train_acc")
    axes[1].plot(history_df["epoch"], history_df["val_acc"], label="val_acc")
    axes[1].set_title("Accuracy Curve")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_dir / "learning_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, cmap: str, output_path: Path) -> None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_recall_drop(class_comparison: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(12, 5))
    class_comparison["recall_drop"].sort_values(ascending=False).plot(
        kind="bar", title="Recall Drop by Class: Clean vs PGD"
    )
    plt.ylabel("Recall Drop")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_perturbation_histograms(perturbation_df: pd.DataFrame, output_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(perturbation_df["linf"], bins=30)
    axes[0].set_title("Distribution of L_inf Perturbation")
    axes[1].hist(perturbation_df["l2"], bins=30)
    axes[1].set_title("Distribution of L2 Perturbation")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def show_adversarial_examples(
    clean_images: torch.Tensor,
    adv_images: torch.Tensor,
    y_true: np.ndarray,
    y_pred_clean: np.ndarray,
    y_pred_adv: np.ndarray,
    class_names: list[str],
    output_path: Path,
    max_samples: int = 8,
) -> None:
    mask = (y_pred_clean == y_true) & (y_pred_adv != y_true)
    selected = np.where(mask)[0][:max_samples]

    if len(selected) == 0:
        print("No successful adversarial examples found to visualize.")
        return

    fig, axes = plt.subplots(len(selected), 3, figsize=(10, 3 * len(selected)))
    if len(selected) == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, idx in enumerate(selected):
        clean_img = clean_images[idx].permute(1, 2, 0).numpy()
        adv_img = adv_images[idx].permute(1, 2, 0).numpy()
        diff_img = np.abs(adv_img - clean_img)

        axes[row, 0].imshow(clean_img)
        axes[row, 0].set_title(
            f"Clean\nTrue={class_names[y_true[idx]]}\nPred={class_names[y_pred_clean[idx]]}"
        )
        axes[row, 0].axis("off")

        axes[row, 1].imshow(adv_img)
        axes[row, 1].set_title(
            f"Adversarial\nTrue={class_names[y_true[idx]]}\nPred={class_names[y_pred_adv[idx]]}"
        )
        axes[row, 1].axis("off")

        axes[row, 2].imshow(diff_img / (diff_img.max() + 1e-8))
        axes[row, 2].set_title("Normalized |Delta|")
        axes[row, 2].axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_dataframe(df: pd.DataFrame, output_path: Path) -> None:
    df.to_csv(output_path, index=True)


def main() -> None:
    args = parse_args()
    cfg = build_config(args)
    set_seed(cfg.seed)

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "wrn28_10_cifar10_best.pt"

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

    attack = torchattacks.PGD(
        model,
        eps=cfg.eps,
        alpha=cfg.alpha,
        steps=cfg.pgd_steps,
        random_start=True,
    )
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
                "epsilon_linf",
                "alpha",
                "pgd_steps",
            ],
            "value": [
                test_acc_clean,
                adv_acc,
                attack_success_rate,
                cfg.eps,
                cfg.alpha,
                cfg.pgd_steps,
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
        "Confusion Matrix on PGD Adversarial Test Set",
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
            "pgd_adv_acc": [adv_acc],
            "attack_success_rate": [attack_success_rate],
            "eps_linf": [cfg.eps],
            "alpha": [cfg.alpha],
            "pgd_steps": [cfg.pgd_steps],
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
