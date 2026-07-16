"""Orchestrator: train & evaluate both CNNs on CIFAR-10, then compare them.

Run with:  python main.py

Story: a from-scratch SimpleCNN vs an ImageNet-pretrained ResNet18 adapted by
transfer learning. The final table makes the scratch-vs-transfer trade-off
(parameters, training time, accuracy) explicit.
"""
from __future__ import annotations

from model import (
    SimpleCNN,
    build_resnet18_transfer,
    count_total_params,
    count_trainable_params,
)
from train import (
    EPOCHS_RESNET,
    EPOCHS_SIMPLE,
    LR_RESNET,
    LR_SIMPLE,
    get_dataloaders,
    get_device,
    set_seed,
    train_model,
)
from evaluate import evaluate_model


def main() -> None:
    set_seed()
    device = get_device()

    results: dict[str, dict[str, float]] = {}

    # ------------------------------------------------------------------ #
    # 1. SimpleCNN (from scratch, native 32x32 inputs)                   #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print(" MODEL 1: SimpleCNN (trained from scratch)")
    print("=" * 60)
    train_loader, val_loader, test_loader = get_dataloaders(resnet=False)
    simple = SimpleCNN()
    simple_hist = train_model(
        simple, train_loader, val_loader, device,
        epochs=EPOCHS_SIMPLE, max_lr=LR_SIMPLE, model_name="SimpleCNN",
    )
    simple_acc = evaluate_model(simple, test_loader, device, "SimpleCNN", simple_hist)
    results["SimpleCNN"] = {
        "total_params": count_total_params(simple),
        "trainable_params": count_trainable_params(simple),
        "train_seconds": simple_hist.train_seconds,
        "test_acc": simple_acc,
    }

    # ------------------------------------------------------------------ #
    # 2. ResNet18 transfer (pretrained, 224x224 inputs)                  #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print(" MODEL 2: ResNet18 (transfer learning, layer4 fine-tuned)")
    print("=" * 60)
    # ResNet needs the resized/ImageNet-normalised loaders.
    r_train_loader, r_val_loader, r_test_loader = get_dataloaders(resnet=True)
    resnet = build_resnet18_transfer(unfreeze_layer4=True)
    resnet_hist = train_model(
        resnet, r_train_loader, r_val_loader, device,
        epochs=EPOCHS_RESNET, max_lr=LR_RESNET, model_name="ResNet18",
    )
    resnet_acc = evaluate_model(resnet, r_test_loader, device, "ResNet18", resnet_hist)
    results["ResNet18"] = {
        "total_params": count_total_params(resnet),
        "trainable_params": count_trainable_params(resnet),
        "train_seconds": resnet_hist.train_seconds,
        "test_acc": resnet_acc,
    }

    # ------------------------------------------------------------------ #
    # 3. Final comparison table                                          #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print(" FINAL COMPARISON")
    print("=" * 60)
    header = f"{'model':<12}{'total':>12}{'trainable':>12}{'train(s)':>10}{'test acc':>10}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        print(
            f"{name:<12}"
            f"{r['total_params']:>12,}"
            f"{r['trainable_params']:>12,}"
            f"{r['train_seconds']:>10.1f}"
            f"{r['test_acc'] * 100:>9.2f}%"
        )
    print("\nDone. Plots saved to outputs/.")


if __name__ == "__main__":
    main()
