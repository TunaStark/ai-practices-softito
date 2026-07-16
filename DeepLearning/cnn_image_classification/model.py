"""CNN model definitions for CIFAR-10 classification.

Two models are provided so the portfolio can tell a clear story:
  1. SimpleCNN  -> a convolutional network trained from scratch.
  2. ResNet18   -> an ImageNet-pretrained network adapted via transfer learning.

The contrast between "learn everything from 50k images" and "reuse features
learned from 1.2M ImageNet images" is the educational core of this example.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

NUM_CLASSES: int = 10  # CIFAR-10 has 10 classes.


class SimpleCNN(nn.Module):
    """A small CNN built from scratch.

    Design: 3 convolutional blocks, each doubling the channel depth while
    halving the spatial resolution. Deeper layers therefore see a larger
    receptive field and encode more abstract features (edges -> textures ->
    object parts). A dropout-regularised linear head does the final mapping.

    Input tensor shape: (B, 3, 32, 32)  -- CIFAR-10 RGB images.
    """

    def __init__(self, num_classes: int = NUM_CLASSES, dropout: float = 0.4) -> None:
        super().__init__()

        # --- Block 1: 3 -> 32 channels ---------------------------------
        # Conv2d learns 32 small filters (3x3) that slide over the image and
        # detect local patterns. BatchNorm stabilises/accelerates training by
        # normalising activations. ReLU adds non-linearity. MaxPool halves H,W.
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),  # (B, 32, 32, 32)
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                              # (B, 32, 16, 16)
        )

        # --- Block 2: 32 -> 64 channels --------------------------------
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),  # (B, 64, 16, 16)
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                               # (B, 64, 8, 8)
        )

        # --- Block 3: 64 -> 128 channels -------------------------------
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # (B, 128, 8, 8)
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),                                # (B, 128, 4, 4)
        )

        # --- Classifier head -------------------------------------------
        # Flatten the 128x4x4 feature map into a vector and map to logits.
        # Dropout randomly zeroes activations during training to prevent the
        # head from co-adapting/memorising -> better generalisation.
        self.classifier = nn.Sequential(
            nn.Flatten(),                     # (B, 128*4*4 = 2048)
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),      # (B, 10) raw logits
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.classifier(x)


def build_resnet18_transfer(
    num_classes: int = NUM_CLASSES, unfreeze_layer4: bool = True
) -> nn.Module:
    """Return an ImageNet-pretrained ResNet18 adapted for CIFAR-10.

    Why transfer learning helps: the early/mid convolutional layers of a
    network trained on ImageNet already encode generic visual features
    (edges, colours, textures, simple shapes) that transfer to almost any
    natural-image task. Reusing them means we need far less data and far
    fewer epochs than training from scratch, and we usually get higher
    accuracy.

    Strategy used here:
      * Freeze the whole backbone first (no gradient -> features act as a
        fixed feature extractor, fast and low-overfit).
      * Optionally UNFREEZE the last residual block (layer4) so its
        higher-level features can specialise to CIFAR-10. Frozen-backbone is
        cheapest; partial fine-tuning of the top block usually wins when you
        have the compute, because ImageNet's abstract features are not a
        perfect match for CIFAR's tiny 32x32 images.
      * Always replace the final fully-connected layer (1000 ImageNet classes
        -> 10 CIFAR classes); the new layer is trainable by construction.
    """
    weights = ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)

    # Freeze every parameter first: requires_grad=False -> no weight update.
    for param in model.parameters():
        param.requires_grad = False

    # Partial fine-tuning: re-enable gradients for the top residual block.
    if unfreeze_layer4:
        for param in model.layer4.parameters():
            param.requires_grad = True

    # Swap the classifier head. New nn.Linear defaults to requires_grad=True.
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)

    return model


def count_trainable_params(model: nn.Module) -> int:
    """Count parameters that will actually be updated during training."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_total_params(model: nn.Module) -> int:
    """Count all parameters (trainable + frozen)."""
    return sum(p.numel() for p in model.parameters())
