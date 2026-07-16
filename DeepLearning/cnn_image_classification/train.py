"""Shared training pipeline for CIFAR-10.

Handles: dataset download (cached), train/val split, augmentation,
device auto-detection, mixed-precision, and a reusable training loop that
works for both SimpleCNN and the ResNet18 transfer model.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

# ---------------------------------------------------------------------------
# Constants (top-level knobs). GPU values are the defaults; CPU-fallback
# values live in the comments so the example still runs without CUDA.
# ---------------------------------------------------------------------------
SEED: int = 42

BATCH_SIZE: int = 256            # CPU fallback: 64
NUM_WORKERS: int = 2             # CPU fallback: 0
VAL_FRACTION: float = 0.1        # 10% of train set held out for validation.

EPOCHS_SIMPLE: int = 20          # CPU fallback: 5
EPOCHS_RESNET: int = 8           # CPU fallback: 3

# SUBSET_SIZE limits how many TRAIN images are used. None = full 50k (GPU).
# CPU fallback: set to 10_000 to keep runtime reasonable.
SUBSET_SIZE: int | None = None   # CPU fallback: 10_000

LR_SIMPLE: float = 3e-3          # Peak LR for OneCycleLR (SimpleCNN).
LR_RESNET: float = 1e-3          # Lower peak LR: pretrained weights need gentler steps.
WEIGHT_DECAY: float = 5e-4

DATA_DIR: Path = Path(__file__).parent / "data"

# CIFAR-10 channel statistics (precomputed dataset mean/std) used to
# normalise inputs to ~zero-mean/unit-variance -> faster, stabler training.
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

CLASS_NAMES = (
    "plane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)


@dataclass
class History:
    """Per-epoch metrics captured during training."""
    train_loss: list[float] = field(default_factory=list)
    train_acc: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)
    train_seconds: float = 0.0


def set_seed(seed: int = SEED) -> None:
    """Seed python/numpy/torch RNGs for reproducible runs."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """Return CUDA device if available, else CPU, and print the choice."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        print(f"[device] Using CUDA -> {torch.cuda.get_device_name(0)}")
    else:
        print("[device] CUDA not available -> using CPU (training will be slower)")
    return device


def _build_transforms(resnet: bool) -> tuple[transforms.Compose, transforms.Compose]:
    """Build (train, eval) transform pipelines.

    Augmentation is applied to the TRAIN set only. Reason: augmentation
    (random crops/flips) synthesises new plausible views of each image so the
    model sees more variation and overfits less. On val/test we want a clean,
    deterministic measurement of real performance, so we never augment there.

    ResNet18 was pretrained on 224x224 ImageNet images, so for the transfer
    model we upscale CIFAR's 32x32 images to 224 and normalise with ImageNet
    statistics to match the distribution the backbone expects.
    """
    if resnet:
        imagenet_mean = (0.485, 0.456, 0.406)
        imagenet_std = (0.229, 0.224, 0.225)
        train_tf = transforms.Compose([
            transforms.Resize(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ])
        eval_tf = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(imagenet_mean, imagenet_std),
        ])
    else:
        train_tf = transforms.Compose([
            # Pad by 4px then randomly crop back to 32 -> small translations.
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ])
        eval_tf = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ])
    return train_tf, eval_tf


def get_dataloaders(
    resnet: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Download CIFAR-10 (cached) and return train/val/test dataloaders.

    torchvision skips the download automatically if the archive is already
    present in DATA_DIR, so re-runs are fast.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_tf, eval_tf = _build_transforms(resnet)

    # Two dataset objects over the same files: one augmented (train), one not
    # (val), so the held-out split is evaluated cleanly.
    full_train_aug = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=train_tf)
    full_train_eval = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=eval_tf)
    test_set = datasets.CIFAR10(DATA_DIR, train=False, download=True, transform=eval_tf)

    # Reproducible train/val index split.
    n_total = len(full_train_aug)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_total)
    if SUBSET_SIZE is not None:
        perm = perm[:SUBSET_SIZE]

    n_val = int(len(perm) * VAL_FRACTION)
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_set = Subset(full_train_aug, train_idx.tolist())
    val_set = Subset(full_train_eval, val_idx.tolist())

    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=pin, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=pin,
    )
    print(f"[data] train={len(train_set)}  val={len(val_set)}  test={len(test_set)}")
    return train_loader, val_loader, test_loader


@torch.no_grad()
def _evaluate_epoch(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float]:
    """Run one no-grad pass; return (avg_loss, accuracy)."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    epochs: int,
    max_lr: float,
    model_name: str = "model",
) -> History:
    """Train `model` and return its metric History.

    Uses:
      * CrossEntropyLoss  -> standard multi-class classification loss.
      * AdamW             -> Adam with decoupled weight decay (good default).
      * OneCycleLR        -> ramps LR up then down over training; often
                             converges faster and generalises better.
      * torch.amp (CUDA)  -> mixed precision. Runs matmuls/convs in float16
                             while keeping a float32 master copy. On RTX Tensor
                             Cores this is ~2x faster and uses less VRAM at
                             virtually no accuracy cost ("nearly free speed").
    """
    criterion = nn.CrossEntropyLoss()
    # Optimise only trainable params (frozen ResNet backbone is excluded).
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=max_lr, weight_decay=WEIGHT_DECAY)

    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lr, epochs=epochs, steps_per_epoch=steps_per_epoch,
    )

    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = History()
    model.to(device)
    print(f"\n[train] {model_name}: {epochs} epochs, {steps_per_epoch} steps/epoch")
    start = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / total
        train_acc = correct / total
        val_loss, val_acc = _evaluate_epoch(model, val_loader, criterion, device)

        history.train_loss.append(train_loss)
        history.train_acc.append(train_acc)
        history.val_loss.append(val_loss)
        history.val_acc.append(val_acc)

        print(
            f"  epoch {epoch:2d}/{epochs}  "
            f"train_loss={train_loss:.3f} train_acc={train_acc:.3f}  "
            f"val_loss={val_loss:.3f} val_acc={val_acc:.3f}"
        )

    history.train_seconds = time.time() - start
    print(f"[train] {model_name} done in {history.train_seconds:.1f}s")
    return history
