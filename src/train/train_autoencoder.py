"""Approach 1 (OOD detection): train the autoencoder and score every split.

The autoencoder is trained on seen (GTSRB) images only, with the mean squared
reconstruction error. Early stopping and checkpoint selection use the
reconstruction loss on the seen val split. No class labels are used.

Then the best model scores every image of every split and writes, in
outputs/autoencoder/:
    best.pt                  model weights
    history.csv              train / val reconstruction loss per epoch
    scores_<split>.csv       per image: reconstruction error (the OOD score:
                             higher = less like the training data)
    latents_<split>.npy      bottleneck vectors z (N x latent_dim), used by the
                             Mahalanobis step

Run from the project root:
    python -m src.train.train_autoencoder
Only redo the scores (e.g. after the splits changed), without training:
    python -m src.train.train_autoencoder --eval-only
"""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

from src.models.autoencoder import IMAGE_SIZE, ConvAutoencoder, reconstruction_error
from src.train.utils import get_device, make_loader, set_seed, warmup_cosine

SCORE_SPLITS = ["train", "val", "test_seen", "unseen_test"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out-dir", default="outputs/autoencoder")
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument(
        "--patience", type=int, default=5, help="early stopping: epochs without gain"
    )
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--eval-only",
        action="store_true",
        help="skip training: score every split with the existing best.pt",
    )
    return p.parse_args()


def loader(split, args, train=False):
    # Pixels stay in [0, 1] (no ImageNet normalisation) to match the sigmoid
    # output, and there is no augmentation: the autoencoder has to model what
    # the real seen images look like.
    return make_loader(
        split,
        IMAGE_SIZE,
        args.batch_size,
        args.workers,
        train=train,
        augment=False,
        normalize=False,
    )


def run_epoch(model, data, device, optimizer=None, scheduler=None):
    """Mean reconstruction loss over one pass; trains when an optimizer is given."""
    model.train(optimizer is not None)
    total, n = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for x, _, _ in data:
            x = x.to(device)
            x_hat, _ = model(x)
            loss = reconstruction_error(x, x_hat).mean()
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
            total += loss.item() * len(x)
            n += len(x)
    return total / n


def train(args, device, out_dir):
    train_data, val_data = loader("train", args, train=True), loader("val", args)
    model = ConvAutoencoder(args.latent_dim).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    steps = len(train_data)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(args.warmup_epochs * steps, args.epochs * steps)
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"autoencoder: latent_dim {args.latent_dim}, {n_params:,} parameters")

    best, waited = float("inf"), 0
    with open(out_dir / "history.csv", "w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["epoch", "train_mse", "val_mse"])
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            tr = run_epoch(model, train_data, device, optimizer, scheduler)
            va = run_epoch(model, val_data, device)
            log.writerow([epoch, tr, va])
            f.flush()
            improved = va < best
            if improved:
                best, waited = va, 0
                torch.save(
                    {
                        "model": model.state_dict(),
                        "latent_dim": args.latent_dim,
                        "epoch": epoch,
                        "val_mse": va,
                        "config": vars(args),
                    },
                    out_dir / "best.pt",
                )
            else:
                waited += 1
            print(
                f"epoch {epoch:2d}  train mse {tr:.5f}  val mse {va:.5f}  "
                f"{time.time() - t0:.0f}s" + ("  *best*" if improved else ""),
                flush=True,
            )
            if waited >= args.patience:
                print(f"early stopping: no val gain in {args.patience} epochs")
                break
    print(f"best val mse {best:.5f}")


@torch.no_grad()
def score_split(model, split, args, device):
    """Reconstruction error and latent vector of every image of a split."""
    data = loader(split, args)
    errors, latents = [], []
    for x, _, _ in data:
        x = x.to(device)
        x_hat, z = model(x)
        errors.append(reconstruction_error(x, x_hat).cpu())
        latents.append(z.cpu())
    return data.dataset.rows, torch.cat(errors).numpy(), torch.cat(latents).numpy()


def write_scores(rows, errors, err_min, err_max, path):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "path",
                "dataset",
                "class_id",
                "class_name",
                "label",
                "recon_error",
                "recon_error_norm",
            ]
        )
        for r, e in zip(rows, errors):
            norm = (e - err_min) / (err_max - err_min)
            meta = [r["path"], r["dataset"], r["class_id"], r["class_name"], r["label"]]
            w.writerow(meta + [f"{e:.6f}", f"{norm:.6f}"])


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device {device}, args {vars(args)}", flush=True)

    if not args.eval_only:
        train(args, device, out_dir)

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model = ConvAutoencoder(ckpt["latent_dim"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"scoring with the epoch {ckpt['epoch']} model", flush=True)

    scored = {s: score_split(model, s, args, device) for s in SCORE_SPLITS}
    # Normalised error e_n = (e - e_min) / (e_max - e_min), as in the session.
    # min / max come from seen val images only, never from test or unseen data.
    val_errors = scored["val"][1]
    err_min, err_max = float(val_errors.min()), float(val_errors.max())
    summary = {"best_epoch": ckpt["epoch"], "val_error_min": err_min}
    summary["val_error_max"] = err_max
    for split, (rows, errors, latents) in scored.items():
        write_scores(rows, errors, err_min, err_max, out_dir / f"scores_{split}.csv")
        np.save(out_dir / f"latents_{split}.npy", latents)
        summary[split] = {
            "n": len(rows),
            "mean_error": float(errors.mean()),
            "median_error": float(np.median(errors)),
        }
        print(
            f"{split:<12} n={len(rows):<6} mean error {errors.mean():.5f}  "
            f"median {np.median(errors):.5f}",
            flush=True,
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"outputs in {out_dir}")


if __name__ == "__main__":
    main()
