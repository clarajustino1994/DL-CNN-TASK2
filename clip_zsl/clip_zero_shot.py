"""Zero-shot classification of the unseen (TSRD) signs with a pretrained CLIP.

CLIP is not trained here. An image gets the class whose text prompt is closest
to it in CLIP's shared image/text embedding space.

1. Compute the image embeddings once per split (cached on disk).
2. Compare the prompt strategies of prompts.py on unseen_val and keep the one
   with the best balanced accuracy.
3. Evaluate that strategy, with two sets of candidate classes:
       unseen26  only the 26 unseen classes (the OOD detector is always right)
       all69     43 seen + 26 unseen classes (the detector can be wrong)
   on unseen_test, and for all69 also on test_seen.

Output in outputs/clip/<model>/:
    embeddings_<split>.npz                 normalised image embeddings
    prompt_comparison.csv                  step 2, unseen_val only
    metrics.csv                            step 3, one row per evaluation
    predictions_<split>_<candidates>.csv   per image: classes, confidence, entropy, top 5
    per_class_<split>_<candidates>.csv     precision, recall, confidence per class
    confusion_<split>_<candidates>.png     rows = true class, normalised

To combine with an OOD detector, join predictions_*_all69.csv or
predictions_*_unseen26.csv with the detector's output on the `path` column.

Run from the project root, no internet needed:
    python clip_zsl/clip_zero_shot.py --model weights/clip-vit-base-patch32
"""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from transformers import AutoTokenizer, CLIPModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.dataset import SignDataset  # noqa: E402
from prompts import STRATEGIES, class_prompts  # noqa: E402

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def read_rows(split):
    with open(f"splits/{split}.csv", newline="") as f:
        return list(csv.DictReader(f))


def row_key(r):
    return r["dataset"], int(r["class_id"])


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------------------------------------------------------------- embeddings


@torch.no_grad()
def image_embeddings(split, model, device, out_dir, args):
    """Embeddings in CSV order. Recomputed if the split CSV has changed."""
    cache = out_dir / f"embeddings_{split}.npz"
    # Hash the text, so that Windows/Linux line endings give the same value.
    text = Path(f"splits/{split}.csv").read_text(encoding="utf-8")
    digest = hashlib.sha256(text.encode()).hexdigest()
    if cache.is_file():
        saved = np.load(cache)
        if str(saved["digest"]) == digest:
            print(f"{split}: embeddings read from {cache}", flush=True)
            return saved["embeddings"]

    size = model.config.vision_config.image_size
    # Resized to a square like in the other parts of the project. CLIP's own
    # preprocessing would cut the edges of signs that are not square.
    transform = transforms.Compose(
        [
            transforms.Resize(
                (size, size), interpolation=transforms.InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(CLIP_MEAN, CLIP_STD),
        ]
    )
    loader = DataLoader(
        SignDataset(f"splits/{split}.csv", transform),
        batch_size=args.batch_size,
        num_workers=args.workers,
    )
    out = []
    for i, (x, _, _) in enumerate(loader, 1):
        pooled = model.vision_model(pixel_values=x.to(device)).pooler_output
        e = model.visual_projection(pooled)
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
        if i % 10 == 0 or i == len(loader):
            print(f"{split}: batch {i}/{len(loader)}", flush=True)
    emb = torch.cat(out).numpy()
    np.savez(cache, embeddings=emb, digest=digest)
    return emb


@torch.no_grad()
def text_embeddings(strategy, keys, names, model, tokenizer, device):
    """One normalised embedding per class (the mean over the templates)."""
    max_len = model.config.text_config.max_position_embeddings
    out = []
    for k in keys:
        tok = tokenizer(
            class_prompts(strategy, k, names[k]), padding=True, return_tensors="pt"
        )
        assert tok["input_ids"].shape[1] <= max_len, f"prompt too long for {k}"
        pooled = model.text_model(
            input_ids=tok["input_ids"].to(device),
            attention_mask=tok["attention_mask"].to(device),
        ).pooler_output
        e = torch.nn.functional.normalize(model.text_projection(pooled), dim=-1)
        out.append(torch.nn.functional.normalize(e.mean(0), dim=-1).cpu())
    return torch.stack(out).numpy()


# ------------------------------------------------------------------- metrics


def softmax(logits):
    z = np.exp(logits - logits.max(1, keepdims=True))
    return z / z.sum(1, keepdims=True)


def evaluate(probs, y):
    """y = index of the true class among the columns of probs."""
    pred = probs.argmax(1)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    recall = [(pred[y == c] == c).mean() for c in np.unique(y)]
    return {
        "top1": (pred == y).mean(),
        "top5": (top5 == y[:, None]).any(1).mean(),
        "balanced_acc": np.mean(recall),
        "mean_confidence": probs.max(1).mean(),
        "mean_entropy": entropy(probs).mean(),
    }


def entropy(probs):
    return -(probs * np.log(np.clip(probs, 1e-12, None))).sum(1)


def save_evaluation(probs, y, rows, keys, names, out_dir, tag):
    pred, conf, ent = probs.argmax(1), probs.max(1), entropy(probs)
    top5 = np.argsort(-probs, axis=1)[:, :5]
    label = [names[k] for k in keys]

    write_csv(
        out_dir / f"predictions_{tag}.csv",
        ["path", "true_dataset", "true_class_id", "true_class_name"]
        + ["pred_dataset", "pred_class_id", "pred_class_name"]
        + ["correct", "confidence", "entropy", "top5"],
        [
            [r["path"], r["dataset"], r["class_id"], r["class_name"]]
            + [*keys[pred[i]], label[pred[i]]]
            + [int(pred[i] == y[i]), f"{conf[i]:.6f}", f"{ent[i]:.6f}"]
            + [" | ".join(f"{label[c]}: {probs[i, c]:.3f}" for c in top5[i])]
            for i, r in enumerate(rows)
        ],
    )

    per_class = []
    for c in np.unique(y):
        true, predicted = y == c, pred == c
        hit = (true & predicted).sum()
        wrong = np.bincount(pred[true & ~predicted], minlength=len(keys))
        per_class.append(
            [*keys[c], label[c], true.sum(), f"{hit / true.sum():.4f}"]
            + [f"{hit / predicted.sum():.4f}" if predicted.any() else ""]
            + [f"{conf[true].mean():.4f}", f"{ent[true].mean():.4f}"]
            + [label[wrong.argmax()] if wrong.any() else "", wrong.max()]
        )
    write_csv(
        out_dir / f"per_class_{tag}.csv",
        ["dataset", "class_id", "class_name", "images", "recall", "precision"]
        + ["mean_confidence", "mean_entropy", "most_confused_with", "times"],
        per_class,
    )
    plot_confusion(pred, y, label, out_dir / f"confusion_{tag}.png")


def plot_confusion(pred, y, label, path):
    try:
        import matplotlib
    except ImportError:
        print(f"matplotlib is not installed: {path.name} not drawn", flush=True)
        return
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(label)
    m = np.zeros((n, n))
    np.add.at(m, (y, pred), 1)
    true, used = np.unique(y), np.unique(np.concatenate([y, pred]))
    m = m[np.ix_(true, used)]
    m /= m.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(4 + 0.24 * len(used), 3 + 0.24 * len(true)))
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(used)), [label[c] for c in used], rotation=90, fontsize=7)
    ax.set_yticks(range(len(true)), [label[c] for c in true], fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.colorbar(im, label="Share of the true class")
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------- main


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="weights/clip-vit-base-patch32")
    p.add_argument("--out-dir", default="outputs/clip")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args()

    if not Path(args.model, "config.json").is_file():
        sys.exit(f"No CLIP model in {args.model}. Run from the project root.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.out_dir) / Path(args.model).name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device {device}, args {vars(args)}", flush=True)

    model = CLIPModel.from_pretrained(args.model, local_files_only=True)
    model = model.to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    scale = model.logit_scale.exp().item()

    rows = {s: read_rows(s) for s in ("unseen_val", "unseen_test", "test_seen")}
    names = {row_key(r): r["class_name"] for rs in rows.values() for r in rs}
    unseen = sorted(k for k in names if k[0] == "tsrd")
    seen = sorted(k for k in names if k[0] == "gtsrb")
    candidates = {"unseen26": unseen, "all69": seen + unseen}
    if not Path(rows["test_seen"][0]["path"]).is_file():
        print("SKIPPED test_seen: the GTSRB images are not in data/", flush=True)
        del rows["test_seen"]

    images = {s: image_embeddings(s, model, device, out_dir, args) for s in rows}

    def classify(split, keys, strategy):
        text = text_embeddings(strategy, keys, names, model, tokenizer, device)
        y = np.array([keys.index(row_key(r)) for r in rows[split]])
        return softmax(scale * images[split] @ text.T), y

    print("\nPrompt strategies on unseen_val, 26 classes", flush=True)
    results = {s: evaluate(*classify("unseen_val", unseen, s)) for s in STRATEGIES}
    for s, m in results.items():
        print(f"{s:<22}" + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))
    metric_names = list(results["name"])
    write_csv(
        out_dir / "prompt_comparison.csv",
        ["strategy", *metric_names],
        [[s, *(f"{v:.4f}" for v in m.values())] for s, m in results.items()],
    )
    best = max(results, key=lambda s: results[s]["balanced_acc"])
    print(f"best strategy: {best}")

    print("\nFinal evaluation", flush=True)
    table = []
    for split, cand in (
        ("unseen_test", "unseen26"),
        ("unseen_test", "all69"),
        ("test_seen", "all69"),
    ):
        if split not in rows:
            continue
        keys = candidates[cand]
        probs, y = classify(split, keys, best)
        m = evaluate(probs, y)
        # Share of images given a class from the wrong group (seen/unseen).
        is_seen = np.array([k[0] == "gtsrb" for k in keys])
        m["wrong_group"] = (is_seen[probs.argmax(1)] != is_seen[y]).mean()
        save_evaluation(probs, y, rows[split], keys, names, out_dir, f"{split}_{cand}")
        table.append([split, cand, best, len(y), *(f"{v:.4f}" for v in m.values())])
        print(f"{split} {cand}: " + "  ".join(f"{k} {v:.4f}" for k, v in m.items()))
    write_csv(
        out_dir / "metrics.csv",
        ["split", "candidates", "strategy", "images", *metric_names, "wrong_group"],
        table,
    )
    print(f"\nresults in {out_dir}")


if __name__ == "__main__":
    main()
