"""Evaluate any out-of-distribution (OOD) score with the same protocol.

Works for every OOD method of the project, as long as it writes one CSV per
split with a score per image: autoencoder reconstruction error, Mahalanobis
distance, CLIP, or the classifier's own confidence (baseline).

Protocol (no training image is ever used):
  1. Threshold chosen on the validation splits only
       tpr95   accept 95% of seen val images (needs no unseen data)
       youden  maximise TPR - FPR on val + unseen_val
  2. Metrics on the test splits (test_seen vs unseen_test)
       AUROC, AUPR (unseen = positive), FPR at 95% TPR, and accuracy /
       confusion counts at each threshold, per class as well
  3. Full Approach 1 pipeline on test: images flagged as unseen get a
     warning; every image also gets the base classifier's prediction and
     confidence (for unseen ones, for information only).

Examples:
    # autoencoder reconstruction error (higher = more OOD)
    python -m src.evaluation.evaluate_ood \
        --scores-dir outputs/autoencoder --score recon_error
    # baseline: classifier max softmax (lower confidence = more OOD)
    python -m src.evaluation.evaluate_ood \
        --scores-dir outputs/classifier --prefix predictions \
        --score confidence --lower-is-ood
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TARGET_TPR = 0.95


# --------------------------------------------------------------------- data
def read_scores(path, column, lower_is_ood):
    """Rows of one split, with the OOD score oriented so higher = more OOD."""
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        value = float(r[column])
        label = int(r.get("label", r.get("true_label")))
        out.append(
            {
                "path": r["path"],
                "class_name": r.get("class_name") or r.get("true_class_name"),
                "unseen": label < 0,
                "score": -value if lower_is_ood else value,
                "raw_score": value,
            }
        )
    return out


def read_classifier(path):
    with open(path, newline="") as f:
        return {r["path"]: r for r in csv.DictReader(f)}


# ------------------------------------------------------------------ metrics
def auroc(is_ood, score):
    """Area under the ROC curve (Mann-Whitney U, ties get average ranks)."""
    order = np.argsort(score, kind="mergesort")
    ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inverse, weights=ranks) / counts)[inverse]
    n_pos, n_neg = is_ood.sum(), (~is_ood).sum()
    return float((ranks[is_ood].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(is_ood, score):
    """Area under the precision-recall curve, unseen as the positive class."""
    order = np.argsort(-score, kind="mergesort")
    hits = is_ood[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].mean())


def threshold_tpr(seen_scores, tpr=TARGET_TPR):
    """Score below which a fraction `tpr` of seen images is accepted."""
    return float(np.quantile(seen_scores, tpr))


def threshold_youden(is_ood, score):
    """Threshold maximising TPR + TNR - 1 (seen accepted + unseen rejected)."""
    best_t, best_j = None, -1.0
    for t in np.unique(score):
        tpr = (score[~is_ood] <= t).mean()
        tnr = (score[is_ood] > t).mean()
        if tpr + tnr - 1 > best_j:
            best_t, best_j = float(t), tpr + tnr - 1
    return best_t


def at_threshold(is_ood, score, t):
    flagged = score > t
    return {
        "threshold": t,
        "seen_accepted (TPR)": float((~flagged[~is_ood]).mean()),
        "unseen_rejected (TNR)": float(flagged[is_ood].mean()),
        "accuracy": float((flagged == is_ood).mean()),
        "balanced_accuracy": float(
            ((~flagged[~is_ood]).mean() + flagged[is_ood].mean()) / 2
        ),
        "counts": {
            "seen_as_seen": int((~flagged & ~is_ood).sum()),
            "seen_as_unseen": int((flagged & ~is_ood).sum()),
            "unseen_as_seen": int((~flagged & is_ood).sum()),
            "unseen_as_unseen": int((flagged & is_ood).sum()),
        },
    }


def per_class(rows, t):
    """Share of each class's images flagged as unseen at threshold t."""
    groups = defaultdict(list)
    for r in rows:
        groups[(r["unseen"], r["class_name"])].append(r["score"] > t)
    return [
        {
            "group": "unseen" if unseen else "seen",
            "class_name": name,
            "n": len(flags),
            "flagged_unseen": float(np.mean(flags)),
        }
        for (unseen, name), flags in sorted(groups.items())
    ]


# ----------------------------------------------------------------- pipeline
def pipeline(rows, t, predictions):
    """Approach 1: OOD detector first, then the base classifier."""
    out = []
    for r in rows:
        p = predictions[r["path"]]
        flagged = r["score"] > t
        pred = f"{p['pred_class_name']} ({float(p['confidence']):.1%})"
        out.append(
            {
                "path": r["path"],
                "true_class": r["class_name"],
                "truly_unseen": int(r["unseen"]),
                "ood_score": f"{r['raw_score']:.6f}",
                "decision": "unseen" if flagged else "seen",
                "predicted_class": p["pred_class_name"],
                "confidence": p["confidence"],
                "message": (
                    f"WARNING: unknown sign. Classifier (for information): {pred}"
                    if flagged
                    else f"Known sign: {pred}"
                ),
            }
        )
    return out


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# --------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--scores-dir", required=True)
    p.add_argument("--prefix", default="scores", help="files are <prefix>_<split>.csv")
    p.add_argument("--score", required=True, help="column with the OOD score")
    p.add_argument(
        "--lower-is-ood",
        action="store_true",
        help="lower values mean more OOD (e.g. classifier confidence)",
    )
    p.add_argument("--classifier-dir", default="outputs/classifier")
    p.add_argument("--out-dir", help="default: <scores-dir>/ood_<score>")
    args = p.parse_args()

    src = Path(args.scores_dir)
    out_dir = Path(args.out_dir or src / f"ood_{args.score}")
    out_dir.mkdir(parents=True, exist_ok=True)

    def load(split):
        return read_scores(
            src / f"{args.prefix}_{split}.csv", args.score, args.lower_is_ood
        )

    def arrays(rows):
        return (
            np.array([r["unseen"] for r in rows]),
            np.array([r["score"] for r in rows]),
        )

    # 1. thresholds from validation data only
    val_rows = load("val") + load("unseen_val")
    val_ood, val_score = arrays(val_rows)
    thresholds = {
        "tpr95": threshold_tpr(val_score[~val_ood]),
        "youden": threshold_youden(val_ood, val_score),
    }

    # 2. metrics on test data
    test_rows = load("test_seen") + load("unseen_test")
    is_ood, score = arrays(test_rows)
    metrics = {
        "score": args.score,
        "source": str(src),
        "n_test_seen": int((~is_ood).sum()),
        "n_test_unseen": int(is_ood.sum()),
        "auroc": auroc(is_ood, score),
        "aupr_unseen": average_precision(is_ood, score),
        "fpr_at_95_tpr": float((score[is_ood] <= threshold_tpr(score[~is_ood])).mean()),
        "val_auroc": auroc(val_ood, val_score),
    }
    for name, t in thresholds.items():
        metrics[name] = at_threshold(is_ood, score, t)
        write_csv(per_class(test_rows, t), out_dir / f"per_class_{name}.csv")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # 3. Approach 1 pipeline on test, with the tpr95 threshold
    predictions = read_classifier(
        Path(args.classifier_dir) / "predictions_test_seen.csv"
    )
    predictions.update(
        read_classifier(Path(args.classifier_dir) / "predictions_unseen_test.csv")
    )
    write_csv(
        pipeline(test_rows, thresholds["tpr95"], predictions),
        out_dir / "pipeline_test.csv",
    )

    print(f"OOD score: {args.score}  ({src})")
    print(f"  AUROC {metrics['auroc']:.4f}   AUPR(unseen) {metrics['aupr_unseen']:.4f}")
    print(f"  FPR at 95% TPR {metrics['fpr_at_95_tpr']:.4f}")
    for name in thresholds:
        m = metrics[name]
        print(
            f"  [{name:<6}] seen accepted {m['seen_accepted (TPR)']:.3f}  "
            f"unseen rejected {m['unseen_rejected (TNR)']:.3f}  "
            f"balanced acc {m['balanced_accuracy']:.3f}"
        )
    print(f"outputs in {out_dir}")


if __name__ == "__main__":
    main()
