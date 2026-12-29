"""How does the classifier behave on UNSEEN classes? (step 2 of the lab)

The classifier knows 43 German signs. Here it is given Chinese signs of 26
classes it was never trained on, so every answer is wrong by definition. The
questions are which seen class it answers, and how confident it is.

Only unseen images are analysed. Reads the files saved by train_classifier.py
(no model, GPU or images needed):
    python analyse_unseen.py                      # unseen_test
    python analyse_unseen.py --split unseen_val

Output in outputs/classifier/analysis_<split>/:
    unseen_classes.csv      per unseen class: confidence, entropy, top 3 answers
    predicted_classes.csv   per seen class: how many unseen images it attracts
    confidence_entropy.png  distribution over all unseen images
    confidence_per_class.png
    unseen_to_seen.png      unseen class (row) -> predicted seen class (column)
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CONFIDENT = 0.9  # "confident" = highest softmax probability above this
MIN_SHARE = 0.1  # heatmap: hide seen classes that never reach this share

BLUE, LIGHT_BLUE = "#257de0", "#b6d5f8"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#84b9f3", "#0e3d7e"])


def load(folder, split):
    with open(folder / f"predictions_{split}.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    probs = np.load(folder / f"probs_{split}.npy").astype(np.float64)
    assert len(rows) == len(probs), "the csv and npy files do not match"
    assert all(r["true_label"] == "-1" for r in rows), f"{split} has seen classes"
    return rows, probs


def seen_class_names():
    with open("splits/train.csv", newline="") as f:
        return {int(r["label"]): r["class_name"] for r in csv.DictReader(f)}


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow(
                {k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()}
            )


def style(ax, grid):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(AXIS)
    ax.tick_params(colors=MUTED, length=0)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_distributions(conf, entropy, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for ax, x, top, title in (
        (axes[0], conf, 1, "Confidence (highest softmax probability)"),
        (axes[1], entropy, entropy.max(), "Entropy of the softmax output"),
    ):
        ax.hist(
            x,
            np.linspace(0, top, 21),
            weights=np.full(len(x), 1 / len(x)),
            color=BLUE,
            edgecolor="white",
            linewidth=1.5,
        )
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.set_xlabel(title)
        style(ax, "y")
    axes[0].set_ylabel("Share of the unseen images")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_per_class(conf, ids, label, path):
    order = sorted(label, key=lambda c: np.median(conf[ids == c]))
    fig, ax = plt.subplots(figsize=(8, 0.29 * len(order) + 1))
    ax.boxplot(
        [conf[ids == c] for c in order],
        orientation="horizontal",
        whis=(0, 100),
        widths=0.55,
        patch_artist=True,
        boxprops={"facecolor": LIGHT_BLUE, "edgecolor": BLUE},
        medianprops={"color": INK, "linewidth": 2},
        whiskerprops={"color": BLUE},
        capprops={"color": BLUE},
    )
    ax.set_yticks(
        range(1, len(order) + 1), [f"{label[c]} ({(ids == c).sum()})" for c in order]
    )
    ax.set_xlim(0, 1.01)
    ax.set_xlabel("Confidence: line = median, box = middle 50%, whiskers = min and max")
    style(ax, "x")
    ax.tick_params(axis="y", colors=INK, labelsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_unseen_to_seen(counts, classes, label, names, path):
    share = counts / counts.sum(1, keepdims=True)
    used = np.flatnonzero(share.max(0) >= MIN_SHARE)
    fig, ax = plt.subplots(figsize=(4.5 + 0.27 * len(used), 3.2 + 0.25 * len(classes)))
    im = ax.imshow(share[:, used], cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(used)), [names[k] for k in used], rotation=90, fontsize=8)
    ax.set_yticks(
        range(len(classes)),
        [f"{label[c]} ({n})" for c, n in zip(classes, counts.sum(1))],
        fontsize=8,
    )
    ax.set_xticks(np.arange(len(used)) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(classes)) - 0.5, minor=True)
    ax.grid(which="minor", color=GRID, linewidth=0.6)
    ax.tick_params(which="both", length=0, colors=INK)
    ax.spines[:].set_color(AXIS)
    ax.set_xlabel(
        f"Predicted seen class (at least {MIN_SHARE:.0%} of an unseen class)",
        color=MUTED,
    )
    ax.set_ylabel("Unseen class (number of images)", color=MUTED)
    bar = fig.colorbar(im, format=lambda v, _: f"{v:.0%}")
    bar.set_label("Share of the unseen class", color=MUTED)
    bar.outline.set_visible(False)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="outputs/classifier")
    p.add_argument(
        "--split", default="unseen_test", choices=["unseen_test", "unseen_val"]
    )
    args = p.parse_args()
    out = Path(args.dir) / f"analysis_{args.split}"
    out.mkdir(parents=True, exist_ok=True)

    rows, probs = load(Path(args.dir), args.split)
    names = seen_class_names()
    ids = np.array([int(r["true_class_id"]) for r in rows])
    label = {int(r["true_class_id"]): r["true_class_name"] for r in rows}
    classes = sorted(label)

    pred, conf = probs.argmax(1), probs.max(1)
    entropy = -(probs * np.log(np.clip(probs, 1e-12, None))).sum(1)
    counts = np.array(
        [np.bincount(pred[ids == c], minlength=probs.shape[1]) for c in classes]
    )

    table = []
    for c, n in zip(classes, counts):
        m = ids == c
        top = [k for k in np.argsort(-n, kind="stable")[:3] if n[k]]
        table.append(
            {
                "class_id": c,
                "class_name": label[c],
                "images": int(m.sum()),
                "mean_confidence": float(conf[m].mean()),
                "median_confidence": float(np.median(conf[m])),
                f"share_over_{CONFIDENT}": float((conf[m] > CONFIDENT).mean()),
                "mean_entropy": float(entropy[m].mean()),
                "top_predictions": " | ".join(
                    f"{names[k]}: {n[k] / m.sum():.0%}" for k in top
                ),
            }
        )
    write_csv(out / "unseen_classes.csv", table)

    total = counts.sum(0)
    write_csv(
        out / "predicted_classes.csv",
        [
            {
                "predicted_class_id": int(k),
                "predicted_class_name": names[k],
                "unseen_images": int(total[k]),
                "share_of_all": float(total[k] / len(pred)),
                "mean_confidence": float(conf[pred == k].mean()),
                "main_source": label[classes[counts[:, k].argmax()]],
            }
            for k in np.argsort(-total, kind="stable")
            if total[k]
        ],
    )

    print(f"{args.split}: {len(rows)} images of {len(classes)} unseen classes")
    print(
        f"confidence: mean {conf.mean():.3f}, median {np.median(conf):.3f}   "
        f"entropy: mean {entropy.mean():.3f} (maximum {np.log(probs.shape[1]):.2f})"
    )
    print(
        "share of images with confidence over  "
        + "  ".join(f"{t}: {(conf > t).mean():.1%}" for t in (0.5, 0.9, 0.99))
    )
    print(f"seen classes used as answer: {(total > 0).sum()} of {probs.shape[1]}")
    for r in sorted(table, key=lambda r: -r["mean_confidence"]):
        print(
            f"  {r['class_name']:<34} n={r['images']:<4} "
            f"conf {r['mean_confidence']:.3f}  {r['top_predictions']}"
        )

    plot_distributions(conf, entropy, out / "confidence_entropy.png")
    plot_per_class(conf, ids, label, out / "confidence_per_class.png")
    plot_unseen_to_seen(counts, classes, label, names, out / "unseen_to_seen.png")
    print(f"results in {out}")


if __name__ == "__main__":
    main()
