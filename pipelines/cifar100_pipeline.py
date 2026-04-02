"""Shared CIFAR-100 training and evaluation utilities."""

from __future__ import annotations

import pickle
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms


@dataclass
class CIFAR100Config:
    seed: int = 42
    image_size: int = 32
    num_classes: int = 100
    batch_size: int = 128
    num_workers: int = 2
    epochs: int = 20
    lr: float = 0.1
    weight_decay: float = 1e-3
    momentum: float = 0.9
    label_smoothing: float = 0.1
    random_erasing_p: float = 0.25
    train_val_split: float = 0.1
    mean: tuple[float, float, float] = (0.5071, 0.4867, 0.4408)
    std: tuple[float, float, float] = (0.2675, 0.2565, 0.2761)
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class CIFAR100ArrayDataset(Dataset):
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_pickle(file_path: Path) -> dict:
    with open(file_path, "rb") as handle:
        return pickle.load(handle, encoding="latin1")


def load_cifar100_arrays(cifar_root: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    train_batch = load_pickle(cifar_root / "train")
    test_batch = load_pickle(cifar_root / "test")
    meta = load_pickle(cifar_root / "meta")

    train_images = train_batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    train_labels = np.array(train_batch["fine_labels"])
    test_images = test_batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    test_labels = np.array(test_batch["fine_labels"])
    class_names = list(meta["fine_label_names"])

    return train_images, train_labels, test_images, test_labels, class_names


def stratified_train_val_split(
    labels: np.ndarray,
    val_ratio: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_indices: list[np.ndarray] = []
    val_indices: list[np.ndarray] = []

    for class_id in np.unique(labels):
        class_indices = np.flatnonzero(labels == class_id)
        rng.shuffle(class_indices)
        class_val_size = int(len(class_indices) * val_ratio)
        if class_val_size == 0 and val_ratio > 0:
            class_val_size = 1
        val_indices.append(class_indices[:class_val_size])
        train_indices.append(class_indices[class_val_size:])

    train_indices_np = np.concatenate(train_indices)
    val_indices_np = np.concatenate(val_indices)
    rng.shuffle(train_indices_np)
    rng.shuffle(val_indices_np)
    return train_indices_np, val_indices_np


def create_dataloaders(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    test_images: np.ndarray,
    test_labels: np.ndarray,
    cfg: CIFAR100Config,
) -> tuple[DataLoader, DataLoader | None, DataLoader]:
    train_transform_steps: list[transforms.Transform] = [
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(cfg.mean, cfg.std),
    ]
    if cfg.random_erasing_p > 0:
        train_transform_steps.append(
            transforms.RandomErasing(
                p=cfg.random_erasing_p,
                scale=(0.02, 0.2),
                ratio=(0.3, 3.3),
                value="random",
            )
        )
    train_transform = transforms.Compose(train_transform_steps)
    eval_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(cfg.mean, cfg.std),
        ]
    )

    if cfg.train_val_split > 0:
        train_indices, val_indices = stratified_train_val_split(
            labels=train_labels,
            val_ratio=cfg.train_val_split,
            seed=cfg.seed,
        )
        train_dataset = CIFAR100ArrayDataset(
            train_images[train_indices],
            train_labels[train_indices],
            transform=train_transform,
        )
        val_dataset = CIFAR100ArrayDataset(
            train_images[val_indices],
            train_labels[val_indices],
            transform=eval_transform,
        )
    else:
        train_dataset = CIFAR100ArrayDataset(
            train_images,
            train_labels,
            transform=train_transform,
        )
        val_dataset = None
    test_dataset = CIFAR100ArrayDataset(test_images, test_labels, transform=eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )
    val_loader = None
    if val_dataset is not None:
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
def evaluate(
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
        preds_all.extend(logits.argmax(dim=1).detach().cpu().numpy())
        labels_all.extend(labels.detach().cpu().numpy())

    epoch_loss = running_loss / len(loader.dataset)
    labels_np = np.array(labels_all)
    preds_np = np.array(preds_all)
    epoch_acc = accuracy_score(labels_np, preds_np)
    return epoch_loss, epoch_acc, labels_np, preds_np


def find_cifar100_root(data_root: Path) -> Path:
    candidate = data_root / "cifar-100-python"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(
        f"Could not find extracted CIFAR-100 dataset at {candidate}. "
        "Run install_cifar100.py first."
    )


__all__ = [
    "CIFAR100Config",
    "create_dataloaders",
    "evaluate",
    "find_cifar100_root",
    "load_cifar100_arrays",
    "set_seed",
    "train_one_epoch",
]
