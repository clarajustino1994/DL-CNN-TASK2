"""Base classifier for the 43 GTSRB classes (transfer learning).

ResNet-18 pretrained on ImageNet, last layer replaced by a 43-class layer, and
the whole network fine-tuned. Training follows the course recommendations
(sessions 1-2): AdamW with weight decay, warmup + cosine learning-rate decay,
data augmentation, early stopping on val accuracy, fixed seeds, and the
checkpoint with the best val accuracy is kept.

Then the best model predicts every split, and the results are saved for the
analysis steps in outputs/classifier/:
    best.pt                    model weights
    history.csv                loss / accuracy per epoch
    predictions_<split>.csv    per image: true/predicted class, confidence, entropy
    probs_<split>.npy          softmax probabilities (N x 43)

The pretrained weights must be a local file: MareNostrum has no internet.
    python train_classifier.py --weights weights/resnet18-f37072fd.pth
"""

import argparse
import csv
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from dataset import SignDataset, get_transform

N_CLASSES = 43
SPLITS = ["val", "test_seen", "unseen_val", "unseen_test"]


def build_model(weights=None):
    model = models.resnet18(weights=None)
    if weights:
        model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.fc = nn.Linear(model.fc.in_features, N_CLASSES)
    return model


def warmup_cosine(warmup_steps, total_steps):
    """LR factor per step: linear warmup, then cosine decay to 0 (session 2)."""

    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    return factor


def run_epoch(model, loader, device, optimizer=None, scheduler=None):
    model.train(optimizer is not None)
    loss_fn = nn.CrossEntropyLoss()
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, y, _ in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = loss_fn(logits, y)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs = [torch.softmax(model(x.to(device)), 1).cpu() for x, _, _ in loader]
    return torch.cat(probs).numpy()


def save_predictions(probs, ds, names, out_dir, split):
    np.save(out_dir / f"probs_{split}.npy", probs)
    pred = probs.argmax(1)
    conf = probs.max(1)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(1)
    with open(out_dir / f"predictions_{split}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "path",
                "true_class_id",
                "true_class_name",
                "true_label",
                "pred_label",
                "pred_class_name",
                "confidence",
                "entropy",
            ]
        )
        for i, r in enumerate(ds.rows):
            true = [r["path"], r["class_id"], r["class_name"], r["label"]]
            predicted = [pred[i], names[pred[i]], f"{conf[i]:.6f}", f"{entropy[i]:.6f}"]
            w.writerow(true + predicted)
    labels = np.array([int(r["label"]) for r in ds.rows])
    acc = f"accuracy {(pred == labels).mean():.4f}  " if (labels >= 0).all() else ""
    print(
        f"{split:<12} n={len(labels):<6} {acc}mean confidence {conf.mean():.4f}  "
        f"mean entropy {entropy.mean():.4f}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--weights",
        help="ImageNet ResNet-18 weights (.pth); omit to train from scratch",
    )
    p.add_argument("--out-dir", default="outputs/classifier")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument(
        "--patience", type=int, default=5, help="early stopping: epochs without gain"
    )
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():  # Apple Silicon GPU (local runs)
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device {device}, args {vars(args)}", flush=True)

    def loader(split, train=False):
        ds = SignDataset(
            f"splits/{split}.csv", get_transform(args.image_size, train=train)
        )
        return DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=train,
            num_workers=args.workers,
            # keep workers alive between epochs (on macOS they would otherwise
            # be re-created and re-copy all cached images every epoch)
            persistent_workers=args.workers > 0,
        )

    train_loader, val_loader = loader("train", train=True), loader("val")
    model = build_model(args.weights).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        warmup_cosine(
            args.warmup_epochs * steps_per_epoch, args.epochs * steps_per_epoch
        ),
    )

    best_acc, epochs_without_gain = 0.0, 0
    with open(out_dir / "history.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            tr_loss, tr_acc = run_epoch(
                model, train_loader, device, optimizer, scheduler
            )
            va_loss, va_acc = run_epoch(model, val_loader, device)
            log.writerow([epoch, tr_loss, tr_acc, va_loss, va_acc])
            f.flush()
            if va_acc > best_acc:
                best_acc, epochs_without_gain = va_acc, 0
                torch.save(model.state_dict(), out_dir / "best.pt")
            else:
                epochs_without_gain += 1
            print(
                f"epoch {epoch:2d}  train loss {tr_loss:.4f} acc {tr_acc:.4f}  "
                f"val loss {va_loss:.4f} acc {va_acc:.4f}  {time.time() - t0:.0f}s",
                flush=True,
            )
            if epochs_without_gain >= args.patience:
                print(f"early stopping: no val gain in {args.patience} epochs")
                break

    print(f"best val accuracy {best_acc:.4f}", flush=True)
    model.load_state_dict(torch.load(out_dir / "best.pt", map_location=device))
    names = {int(r["label"]): r["class_name"] for r in train_loader.dataset.rows}
    for split in SPLITS:
        lo = loader(split)
        save_predictions(predict(model, lo, device), lo.dataset, names, out_dir, split)


if __name__ == "__main__":
    main()
