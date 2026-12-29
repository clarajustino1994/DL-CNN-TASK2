"""Approach 1b: Mahalanobis distance in the autoencoder latent space.

Following Denouden et al. (2018), "Improving reconstruction autoencoder
out-of-distribution detection with Mahalanobis distance" (reference [1] of
the assignment).

The reconstruction error has a blind spot: an unseen image can land in a
region of the latent space where no training image lies and still be
reconstructed well, because the decoder generalises. The paper therefore also
measures how far the latent vector z of an image is from the latent vectors of
the training data:

    1. fit a Gaussian N(mu, Sigma) to the latent vectors of the train split
    2. score  d(z) = sqrt((z - mu)^T Sigma^-1 (z - mu))
    3. combine it with the reconstruction error, each normalised first

Three scores are written (higher = more out-of-distribution):
    mahalanobis        distance to the single Gaussian of all training data
                       (the method of the paper)
    mahalanobis_class  distance to the closest of the 43 class Gaussians,
                       with a covariance shared by all classes (Lee et al.,
                       2018); uses the training labels
    combined           z-scored reconstruction error + z-scored mahalanobis

Inputs come from outputs/autoencoder (run src.train.train_autoencoder first).
Only training data is used to fit the Gaussians, and only seen val data to
normalise the scores: no test or unseen image influences the scores.

Run from the project root:
    python -m src.ood.mahalanobis
    python -m src.evaluation.evaluate_ood --scores-dir outputs/mahalanobis \
        --score combined
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

SPLITS = ["train", "val", "test_seen", "unseen_val", "unseen_test"]
SCORES = ["mahalanobis", "mahalanobis_class", "combined"]


class Whitener:
    """Linear map under which Mahalanobis distance becomes Euclidean distance.

    With Sigma = L L^T (Cholesky), d(z, mu) = || L^-1 (z - mu) ||. Whitening
    once and then using Euclidean distances avoids inverting Sigma
    explicitly, which is numerically fragile.

    A small ridge (``ridge`` times the mean variance) is added to the
    diagonal so that Sigma stays invertible even if some latent dimensions
    are almost constant.
    """

    def __init__(self, covariance, ridge=1e-6):
        d = covariance.shape[0]
        reg = ridge * np.trace(covariance) / d
        self.covariance = covariance + reg * np.eye(d)
        chol = np.linalg.cholesky(self.covariance)
        self.inv_chol = np.linalg.inv(chol)

    def __call__(self, x):
        return x @ self.inv_chol.T

    @property
    def condition_number(self):
        return float(np.linalg.cond(self.covariance))


def fit_global(z, ridge):
    """Single Gaussian over all training latents (Denouden et al.)."""
    mean = z.mean(0)
    whitener = Whitener(np.cov(z, rowvar=False), ridge)
    return mean, whitener


def fit_class_conditional(z, labels, ridge):
    """One mean per class and a covariance shared by all classes (Lee et al.)."""
    classes = np.unique(labels)
    means = np.stack([z[labels == c].mean(0) for c in classes])
    residuals = z - means[np.searchsorted(classes, labels)]
    whitener = Whitener(np.cov(residuals, rowvar=False), ridge)
    return means, whitener


def distance_global(z, mean, whitener):
    return np.linalg.norm(whitener(z - mean), axis=1)


def distance_class(z, means, whitener):
    """Distance to the closest class mean, all in whitened space."""
    zw, mw = whitener(z), whitener(means)
    sq = (zw**2).sum(1, keepdims=True) - 2 * zw @ mw.T + (mw**2).sum(1)
    return np.sqrt(np.clip(sq.min(1), 0, None))


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def zscore(values, reference):
    return (values - reference.mean()) / reference.std()


def write_scores(rows, scores, path):
    fields = ["path", "dataset", "class_id", "class_name", "label", "recon_error"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(fields + SCORES)
        for i, r in enumerate(rows):
            values = [f"{scores[name][i]:.6f}" for name in SCORES]
            w.writerow([r[k] for k in fields] + values)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ae-dir", default="outputs/autoencoder")
    p.add_argument("--out-dir", default="outputs/mahalanobis")
    p.add_argument("--ridge", type=float, default=1e-6)
    args = p.parse_args()

    ae_dir, out_dir = Path(args.ae_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = {}
    for split in SPLITS:
        rows = read_rows(ae_dir / f"scores_{split}.csv")
        z = np.load(ae_dir / f"latents_{split}.npy").astype(np.float64)
        if len(rows) != len(z):
            raise ValueError(f"{split}: {len(rows)} score rows but {len(z)} latents")
        recon = np.array([float(r["recon_error"]) for r in rows])
        data[split] = (rows, z, recon)

    # Fit on training latents only.
    _, z_train, _ = data["train"]
    labels = np.array([int(r["label"]) for r in data["train"][0]])
    mean, whitener = fit_global(z_train, args.ridge)
    class_means, class_whitener = fit_class_conditional(z_train, labels, args.ridge)

    distances = {
        split: (
            distance_global(z, mean, whitener),
            distance_class(z, class_means, class_whitener),
        )
        for split, (_, z, _) in data.items()
    }

    # Normalisation statistics from seen val data only (Denouden et al.
    # combine the two scores after putting them on a comparable scale).
    val_recon = data["val"][2]
    val_maha = distances["val"][0]

    summary = {
        "n_train": int(len(z_train)),
        "latent_dim": int(z_train.shape[1]),
        "ridge": args.ridge,
        "condition_number_global": whitener.condition_number,
        "condition_number_class": class_whitener.condition_number,
    }
    for split, (rows, _, recon) in data.items():
        maha, maha_class = distances[split]
        scores = {
            "mahalanobis": maha,
            "mahalanobis_class": maha_class,
            "combined": zscore(recon, val_recon) + zscore(maha, val_maha),
        }
        write_scores(rows, scores, out_dir / f"scores_{split}.csv")
        summary[split] = {name: float(np.median(v)) for name, v in scores.items()}
        print(
            f"{split:<12} n={len(rows):<6} median mahalanobis {np.median(maha):7.2f}"
            f"  class {np.median(maha_class):7.2f}",
            flush=True,
        )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"outputs in {out_dir}")


if __name__ == "__main__":
    main()
