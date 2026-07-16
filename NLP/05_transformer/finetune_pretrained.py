"""Part B — fine-tune pretrained DistilBERT on IMDB (the modern workflow).

Where Part A trained a transformer from random weights on 25k reviews, this fine-tunes
distilbert-base-uncased, which was already *pretrained* on billions of words of English via
masked-language-modeling. That pretraining gave us, for free, a model that already
understands grammar, word meaning, and context — so 2 short epochs of fine-tuning on our
labels crush everything trained from scratch in this repo. This is why "pretrain then
fine-tune" is the dominant paradigm in modern NLP.

Implemented as a manual training loop (simpler and more transparent than the Trainer API,
and version-stable). Uses fp16 autocast on CUDA for a near-free ~2x speedup on RTX cards.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = "distilbert-base-uncased"
MAX_LENGTH = 256


def _encode(tokenizer, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize a list of texts to (input_ids, attention_mask) tensors."""
    enc = tokenizer(texts, truncation=True, padding="max_length",
                    max_length=MAX_LENGTH, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


def finetune(device: torch.device, train_size: int, test_size: int,
             epochs: int, batch_size: int, seed: int) -> float:
    """Fine-tune DistilBERT; return test accuracy."""
    print(f"\n[Part B] Fine-tuning {MODEL_NAME}  "
          f"(train={train_size:,} test={test_size:,} epochs={epochs} batch={batch_size})")
    torch.manual_seed(seed)

    ds = load_dataset("stanfordnlp/imdb")
    train = ds["train"].shuffle(seed=seed).select(range(train_size))
    test = ds["test"].shuffle(seed=seed).select(range(test_size))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("[Part B] tokenizing...")
    tr_ids, tr_mask = _encode(tokenizer, list(train["text"]))
    te_ids, te_mask = _encode(tokenizer, list(test["text"]))
    tr_y = torch.tensor(train["label"], dtype=torch.long)
    te_y = torch.tensor(test["label"], dtype=torch.long)

    train_dl = DataLoader(TensorDataset(tr_ids, tr_mask, tr_y), batch_size=batch_size, shuffle=True)
    test_dl = DataLoader(TensorDataset(te_ids, te_mask, te_y), batch_size=batch_size)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        for ids, mask, y in train_dl:
            ids, mask, y = ids.to(device), mask.to(device), y.to(device)
            optimizer.zero_grad()
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(input_ids=ids, attention_mask=mask, labels=y)
            scaler.scale(out.loss).backward()
            scaler.step(optimizer)
            scaler.update()
        print(f"  epoch {epoch}/{epochs} done ({time.time() - t0:.0f}s elapsed)")

    # Evaluate.
    model.eval()
    correct, n = 0, 0
    with torch.no_grad():
        for ids, mask, y in test_dl:
            ids, mask = ids.to(device), mask.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = model(input_ids=ids, attention_mask=mask).logits
            correct += (logits.argmax(-1).cpu() == y).sum().item()
            n += y.size(0)
    acc = correct / n
    print(f"[Part B] DistilBERT test accuracy = {acc:.4f}  (train time {time.time() - t0:.0f}s)")
    return acc
