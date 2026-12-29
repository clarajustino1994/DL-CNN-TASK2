"""Build the seen/unseen splits as CSV files (runs locally, standard library only).

Seen   = the 43 GTSRB classes (German signs), from data/
Unseen = Chinese TSRD classes that have no equivalent in GTSRB, from for_unseen_data/

Output in splits/ (paths are relative to the project root):
    train.csv        GTSRB Train/, 85% of the tracks  -> fit the models
    val.csv          GTSRB Train/, 15% of the tracks  -> model selection, step 2
    test_seen.csv    GTSRB Test/                      -> final evaluation, seen
    unseen_test.csv  all TSRD unseen-class images     -> final evaluation, unseen
    summary.txt      image counts per split and class

Columns: path, dataset, class_id, label, class_name, x1, y1, x2, y2
    label = GTSRB class id (0-42) for seen images, -1 for unseen images
    x1..y2 = sign bounding box (inclusive pixel corners)

GTSRB Train/ contains 30 consecutive frames of each physical sign (a "track").
Val is split by track so that near-identical frames are never in both train
and val. No Test/ image and no TSRD image is used for training.

TSRD images come from the cleaned annotations written by clean_tsrd.py
(duplicated images removed, one correct box per image). All of them form the
unseen test set: Approach 1 never trains or tunes anything on unseen data.

Run from the project root:
    python -m src.data.clean_tsrd          # once, needs Pillow and numpy
    python3 -m src.data.prepare_data
"""

import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

GTSRB_DIR = Path("data")
TSRD_DIR = Path("for_unseen_data")
OUT_DIR = Path("splits")
VAL_FRAC = 0.15
SEED = 42

GTSRB_NAMES = [
    "Speed limit (20km/h)",
    "Speed limit (30km/h)",
    "Speed limit (50km/h)",
    "Speed limit (60km/h)",
    "Speed limit (70km/h)",
    "Speed limit (80km/h)",
    "End of speed limit (80km/h)",
    "Speed limit (100km/h)",
    "Speed limit (120km/h)",
    "No passing",
    "No passing for vehicles over 3.5t",
    "Right-of-way at next intersection",
    "Priority road",
    "Yield",
    "Stop",
    "No vehicles",
    "Vehicles over 3.5t prohibited",
    "No entry",
    "General caution",
    "Dangerous curve left",
    "Dangerous curve right",
    "Double curve",
    "Bumpy road",
    "Slippery road",
    "Road narrows on the right",
    "Road work",
    "Traffic signals",
    "Pedestrians",
    "Children crossing",
    "Bicycles crossing",
    "Beware of ice/snow",
    "Wild animals crossing",
    "End of all speed and passing limits",
    "Turn right ahead",
    "Turn left ahead",
    "Ahead only",
    "Go straight or right",
    "Go straight or left",
    "Keep right",
    "Keep left",
    "Roundabout mandatory",
    "End of no passing",
    "End of no passing for vehicles over 3.5t",
]

# TSRD categories kept as unseen: no GTSRB class has the same meaning.
# Names were assigned by looking at the images.
TSRD_UNSEEN = {
    8: "No straight or left turn",
    9: "No straight or right turn",
    10: "No straight ahead",
    11: "No left turn",
    12: "No left or right turn",
    13: "No right turn",
    15: "No U-turn",
    16: "No motor vehicles",
    17: "No honking",
    23: "Turn left or right",
    28: "Motor vehicles only",
    29: "Honk",
    30: "Bicycle lane",
    31: "U-turn",
    32: "Detour left or right (warning)",
    40: "Steep descent",
    41: "Steep ascent",
    42: "Slow down",
    43: "Side road on the right",
    44: "Side road on the left",
    45: "Village",
    47: "Railway crossing without barrier",
    50: "Railway crossing with barrier",
    51: "Accident-prone area",
    54: "No parking",
    57: "Stop for inspection",
}
# TSRD categories dropped because GTSRB has the same sign (TSRD id: GTSRB id).
# Speed limits (0-7) and end of limit (18, 19) are dropped as "numbers".
TSRD_DROPPED = {
    0: "speed limit 5", 1: "speed limit 15", 2: 1, 3: "speed limit 40", 4: 2, 5: 3,
    6: 4, 7: 5, 14: 9, 18: "end of limit 40", 19: "end of limit 50", 20: 36, 21: 35,
    22: 34, 24: 33, 25: 39, 26: 38, 27: 40, 33: 26, 34: 18, 35: 27, 36: 29, 37: 28,
    38: 20, 39: 19, 46: 21, 48: 25, 49: 21, 52: 14, 53: 15, 55: 17, 56: 13,
}  # fmt: skip

FIELDS = ["path", "dataset", "class_id", "label", "class_name", "x1", "y1", "x2", "y2"]


def gtsrb_rows(csv_name):
    rows = []
    with open(GTSRB_DIR / csv_name, newline="") as f:
        for r in csv.DictReader(f):
            cid = int(r["ClassId"])
            rows.append(
                {
                    "path": (GTSRB_DIR / r["Path"]).as_posix(),
                    "dataset": "gtsrb",
                    "class_id": cid,
                    "label": cid,
                    "class_name": GTSRB_NAMES[cid],
                    "x1": r["Roi.X1"],
                    "y1": r["Roi.Y1"],
                    "x2": r["Roi.X2"],
                    "y2": r["Roi.Y2"],
                }
            )
    return rows


def tsrd_rows():
    """Unseen TSRD images from the cleaned annotations (see clean_tsrd.py).

    The cleaned file already has one correct box per image and no duplicated
    images; ``group`` joins near-identical photos of the same physical sign.
    """
    clean = TSRD_DIR / "annotations_clean.csv"
    if not clean.is_file():
        raise SystemExit(f"{clean} not found: run `python -m src.data.clean_tsrd`")
    rows = []
    with open(clean, newline="") as f:
        for r in csv.DictReader(f):
            cid = int(r["category"])
            if cid not in TSRD_UNSEEN:
                continue
            rows.append(
                {
                    "path": (TSRD_DIR / "images" / r["file_name"]).as_posix(),
                    "dataset": "tsrd",
                    "class_id": cid,
                    "label": -1,
                    "class_name": TSRD_UNSEEN[cid],
                    "x1": r["x1"],
                    "y1": r["y1"],
                    "x2": r["x2"],
                    "y2": r["y2"],
                    "group": r["group"],
                }
            )
    return rows


def split_by_group(rows, frac, key, rng):
    """Per class, send `frac` of the groups (at least one) to the second split."""
    groups = defaultdict(set)
    for r in rows:
        groups[r["class_id"]].add(key(r))
    held = set()
    for cid in sorted(groups):
        g = sorted(groups[cid])
        rng.shuffle(g)
        n = max(1, round(frac * len(g))) if len(g) > 1 else 0
        held.update((cid, x) for x in g[:n])
    a = [r for r in rows if (r["class_id"], key(r)) not in held]
    b = [r for r in rows if (r["class_id"], key(r)) in held]
    return a, b


def main():
    rng = random.Random(SEED)
    OUT_DIR.mkdir(exist_ok=True)

    # Train/20/00020_00007_00012.png -> track "00007"
    track = lambda r: Path(r["path"]).stem.split("_")[1]  # noqa: E731
    train, val = split_by_group(gtsrb_rows("Train.csv"), VAL_FRAC, track, rng)
    # Approach 1 never trains or tunes on unseen data (thresholds come from
    # seen val images only), so every unseen image goes to the test set.
    splits = {
        "train": train,
        "val": val,
        "test_seen": gtsrb_rows("Test.csv"),
        "unseen_test": tsrd_rows(),
    }

    missing = [
        r["path"]
        for rows in splits.values()
        for r in rows
        if not Path(r["path"]).is_file()
    ]
    assert not missing, f"{len(missing)} images not found, e.g. {missing[:3]}"
    assert not {(r["class_id"], track(r)) for r in train} & {
        (r["class_id"], track(r)) for r in val
    }

    for name, rows in splits.items():
        with open(OUT_DIR / f"{name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    lines = [f"{'split':<12}{'images':>8}{'classes':>9}"]
    for name, rows in splits.items():
        lines.append(f"{name:<12}{len(rows):>8}{len({r['class_id'] for r in rows}):>9}")
    for group, names in (
        ("SEEN (GTSRB)", splits["train"]),
        ("UNSEEN (TSRD)", splits["unseen_test"]),
    ):
        keys = (
            ["train", "val", "test_seen"]
            if group.startswith("SEEN")
            else ["unseen_test"]
        )
        counts = {k: Counter(r["class_id"] for r in splits[k]) for k in keys}
        cls = {r["class_id"]: r["class_name"] for k in keys for r in splits[k]}
        lines += [
            "",
            f"{group:<5}",
            f"{'id':>4}  {'name':<42}" + "".join(f"{k:>12}" for k in keys),
        ]
        for cid in sorted(cls):
            lines.append(
                f"{cid:>4}  {cls[cid]:<42}"
                + "".join(f"{counts[k][cid]:>12}" for k in keys)
            )
    summary = "\n".join(lines) + "\n"
    (OUT_DIR / "summary.txt").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
