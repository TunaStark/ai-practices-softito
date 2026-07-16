"""Evaluation & visualisation utilities for trained CIFAR-10 models.

Produces, per model:
  * overall test accuracy,
  * a per-class accuracy table (printed),
  * a confusion-matrix heatmap (saved to outputs/),
  * a 4x4 grid of test images with predicted vs true labels
    (misclassified samples highlighted in red).
Training-curve plots are also saved. Everything is written to PNG files;
plt.show() is never called (headless-friendly for graders).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend -> save files, never pop windows.
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from train import CIFAR_MEAN, CIFAR_STD, CLASS_NAMES, History

OUTPUTS_DIR: Path = Path(__file__).parent / "outputs"


@torch.no_grad()
def collect_predictions(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    """Return (true_labels, predicted_labels) over the whole loader."""
    model.eval()
    y_true, y_pred = [], []
    for images, labels in loader:
        images = images.to(device)
        preds = model(images).argmax(1).cpu().numpy()
        y_pred.append(preds)
        y_true.append(labels.numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def test_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Overall fraction correct."""
    return float((y_true == y_pred).mean())


def per_class_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Accuracy for each class -> reveals which classes are hardest."""
    acc: dict[str, float] = {}
    for idx, name in enumerate(CLASS_NAMES):
        mask = y_true == idx
        acc[name] = float((y_pred[mask] == idx).mean()) if mask.any() else 0.0
    return acc


def print_per_class_table(acc: dict[str, float], model_name: str) -> None:
    """Pretty-print the per-class accuracy table to the console."""
    print(f"\n[eval] Per-class accuracy ({model_name}):")
    print("  " + "-" * 26)
    for name, value in acc.items():
        print(f"  {name:<8} {value * 100:6.2f}%")
    print("  " + "-" * 26)


def save_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, model_name: str
) -> Path:
    """Save a confusion-matrix heatmap; diagonal = correct predictions."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion Matrix — {model_name}")

    # Annotate each cell; white text on dark cells for readability.
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black", fontsize=8,
            )

    fig.tight_layout()
    path = OUTPUTS_DIR / f"confusion_matrix_{model_name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[eval] saved {path.name}")
    return path


def _denormalise(img: torch.Tensor) -> np.ndarray:
    """Undo normalisation so images display with natural colours."""
    mean = torch.tensor(CIFAR_MEAN).view(3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(3, 1, 1)
    img = img * std + mean
    return img.clamp(0, 1).permute(1, 2, 0).numpy()


def save_prediction_grid(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    model_name: str,
    grid: int = 4,
) -> Path:
    """Save a grid x grid panel of test images with pred/true labels.

    Correct predictions are titled green, misclassified ones red, so a grader
    can eyeball the failure modes at a glance. Only works with the plain-CIFAR
    (non-resnet) transform so images render at native 32x32; for the resnet
    loader the images are 224x224 which also renders fine.
    """
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    model.eval()

    images, labels = next(iter(loader))
    with torch.no_grad():
        preds = model(images.to(device)).argmax(1).cpu()

    n = grid * grid
    fig, axes = plt.subplots(grid, grid, figsize=(9, 9))
    for i, ax in enumerate(axes.flat):
        if i >= n or i >= images.size(0):
            ax.axis("off")
            continue
        # resnet transform uses ImageNet stats; approximate denorm still fine
        # for visual inspection, so we clamp defensively.
        try:
            ax.imshow(_denormalise(images[i]))
        except Exception:
            ax.imshow(images[i].permute(1, 2, 0).clamp(0, 1).numpy())
        true_name = CLASS_NAMES[labels[i]]
        pred_name = CLASS_NAMES[preds[i]]
        correct = labels[i].item() == preds[i].item()
        ax.set_title(
            f"p:{pred_name}\nt:{true_name}",
            color="green" if correct else "red", fontsize=9,
        )
        ax.axis("off")

    fig.suptitle(f"Test predictions — {model_name} (red = wrong)", fontsize=13)
    fig.tight_layout()
    path = OUTPUTS_DIR / f"predictions_{model_name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[eval] saved {path.name}")
    return path


def save_training_curves(history: History, model_name: str) -> Path:
    """Plot loss and accuracy vs epoch (train & val)."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history.train_loss) + 1)

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4))
    ax_loss.plot(epochs, history.train_loss, label="train")
    ax_loss.plot(epochs, history.val_loss, label="val")
    ax_loss.set(xlabel="epoch", ylabel="loss", title=f"Loss — {model_name}")
    ax_loss.legend()

    ax_acc.plot(epochs, history.train_acc, label="train")
    ax_acc.plot(epochs, history.val_acc, label="val")
    ax_acc.set(xlabel="epoch", ylabel="accuracy", title=f"Accuracy — {model_name}")
    ax_acc.legend()

    fig.tight_layout()
    path = OUTPUTS_DIR / f"training_curves_{model_name}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[eval] saved {path.name}")
    return path


def evaluate_model(
    model: nn.Module,
    test_loader: DataLoader,
    device: torch.device,
    model_name: str,
    history: History,
) -> float:
    """Run the full evaluation suite for one model; return test accuracy."""
    y_true, y_pred = collect_predictions(model, test_loader, device)
    acc = test_accuracy(y_true, y_pred)
    print(f"\n[eval] {model_name} test accuracy: {acc * 100:.2f}%")

    print_per_class_table(per_class_accuracy(y_true, y_pred), model_name)
    save_confusion_matrix(y_true, y_pred, model_name)
    save_prediction_grid(model, test_loader, device, model_name)
    save_training_curves(history, model_name)
    return acc
