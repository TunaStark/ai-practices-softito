# CNN Image Classification — CIFAR-10 (Scratch CNN vs Transfer Learning)

Trains and compares two convolutional neural networks on the CIFAR-10 dataset
(60,000 32×32 colour images, 10 classes):

1. **SimpleCNN** — a 3-block convolutional network trained from scratch.
2. **ResNet18** — an ImageNet-pretrained network adapted by transfer learning
   (frozen backbone + fine-tuned top block + new 10-class head).

The side-by-side comparison shows *why* transfer learning is so effective:
higher accuracy, fewer trained parameters, and less time than learning
everything from scratch.

## Theory (the short version)

A **convolution** slides small learnable filters across an image; each filter
responds to a local pattern (an edge, a colour blob, a texture). Because the
same filter is reused at every position, CNNs are *translation-equivariant* and
need far fewer parameters than a fully-connected MLP, which would have to learn
each pixel-position combination independently. **Pooling** (here max-pooling)
downsamples the feature maps, giving a degree of spatial invariance and letting
deeper layers cover a larger receptive field — so early layers see edges and
later layers see object parts. Stacking conv → batch-norm → ReLU → pool blocks
builds a hierarchy of increasingly abstract features. This structural prior
(locality + weight sharing) is exactly why CNNs crush MLPs on images: an MLP
throws away the 2-D spatial structure the moment it flattens the pixels.

**Transfer learning** reuses a network already trained on a huge dataset
(ImageNet, 1.2M images). Its early/mid filters encode generic visual features
that transfer to almost any natural-image task, so we freeze them and only
train a new classifier head (plus optionally fine-tune the top block). This
needs less data and fewer epochs while usually beating a from-scratch model.
Training uses **data augmentation** (random crops/flips) to reduce overfitting,
**AdamW** + **OneCycleLR** for fast convergence, and **mixed precision**
(`torch.amp`) on CUDA for near-free speedups on RTX Tensor Cores.

## Install & run

Python 3.13 on Windows 11. PyTorch needs the CUDA wheel to use the GPU:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt   # remaining deps (numpy, matplotlib, scikit-learn)
python main.py
```

The code auto-detects the device and prints whether it is using CUDA or CPU.
CIFAR-10 downloads automatically to `data/` on first run (cached afterwards).

### GPU vs CPU budgets

Defaults are sized for an RTX 4070 Ti Super (16 GB) and finish in well under
~15 minutes: full 50k train images, 20 epochs (SimpleCNN) / 8 epochs
(ResNet18), batch size 256, mixed precision. Without CUDA, edit the constants
at the top of `train.py` to the CPU-fallback values noted in the comments
(`SUBSET_SIZE = 10_000`, `EPOCHS_SIMPLE = 5`, `EPOCHS_RESNET = 3`,
`BATCH_SIZE = 64`, `NUM_WORKERS = 0`).

## Files

| File          | Role                                                        |
|---------------|-------------------------------------------------------------|
| `model.py`    | `SimpleCNN` and `build_resnet18_transfer()` definitions.    |
| `train.py`    | Data pipeline, augmentation, device detection, train loop.  |
| `evaluate.py` | Test accuracy, per-class table, confusion matrix, grids.    |
| `main.py`     | Orchestrates both models and prints the comparison table.   |

## Expected output

Console: device banner, per-epoch train/val loss & accuracy for each model,
per-class accuracy tables, and a final comparison table like:

```
model            total    trainable  train(s)  test acc
SimpleCNN      ~0.6M       ~0.6M         ~120     ~83%
ResNet18       ~11.2M      ~8.4M         ~300     ~92%
```

(Exact numbers vary by run/hardware.) PNGs saved to `outputs/`:
training curves, confusion matrices, and 4×4 prediction grids (misclassified
images titled in red) for both models.

## What I learned

- CNNs encode a strong spatial prior (locality + weight sharing) that makes
  them dramatically more data-efficient than MLPs on images.
- Data augmentation belongs on the training set only — the validation/test
  sets must stay clean to measure real performance.
- Transfer learning turns a small dataset into a strong result: reusing
  ImageNet features beat the from-scratch model with fewer trained parameters.
- Partial fine-tuning (unfreezing `layer4`) outperforms a fully frozen
  backbone because ImageNet's abstract features aren't a perfect match for
  CIFAR's tiny images.
- Mixed precision (`torch.amp`) is nearly free speed on RTX GPUs and a good
  default whenever CUDA is available.
