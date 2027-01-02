"""Group-aware train/val/test split for an object detection image folder.

Companion script for the guide:
https://aivisioninsights.com/train-val-test-split-for-object-detection/

Images are grouped by a key taken from the file name (everything before the
last underscore, e.g. cam2_2026-05-01_000124.jpg -> cam2_2026-05-01), and each
group goes whole into one split, so frames of one clip or camera-day never
sit in two splits. Each group is given to the split that is furthest below its
target size. A second function checks that no key appears in two splits.
Standard library only.

Usage:
    python group_split.py images/ --ratios 0.70 0.15 0.15 --seed 0
    python group_split.py images/ --write-lists splits_out/
"""
import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

NAMES = ("train", "val", "test")


def group_key(p):
    """cam2_2026-05-01_000124.jpg -> cam2_2026-05-01"""
    return Path(p).stem.rsplit("_", 1)[0]


def group_split(image_dir, ratios=(0.70, 0.15, 0.15), seed=0, pattern="*.jpg"):
    """Return {"train": [...], "val": [...], "test": [...]} of image paths."""
    groups = defaultdict(list)
    for p in sorted(Path(image_dir).glob(pattern)):
        groups[group_key(p)].append(p)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    total = sum(len(v) for v in groups.values())
    targets = [r * total for r in ratios]
    splits = {n: [] for n in NAMES}
    for k in keys:  # give each group to the split furthest below its target
        room = [targets[i] - len(splits[n]) for i, n in enumerate(NAMES)]
        splits[NAMES[room.index(max(room))]].extend(groups[k])
    return splits


def shared_keys(splits):
    """Return {(split_a, split_b): {keys in both}} for every leaking pair."""
    keys = {n: {group_key(p) for p in v} for n, v in splits.items()}
    return {(a, b): keys[a] & keys[b]
            for a in keys for b in keys if a < b and keys[a] & keys[b]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image_dir")
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15),
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pattern", default="*.jpg", help="glob, default *.jpg")
    ap.add_argument("--write-lists", metavar="DIR",
                    help="write train.txt / val.txt / test.txt with image paths")
    a = ap.parse_args(argv)
    if not Path(a.image_dir).is_dir():
        print("not a folder: %s" % a.image_dir, file=sys.stderr)
        return 2
    splits = group_split(a.image_dir, tuple(a.ratios), a.seed, a.pattern)
    total = sum(len(v) for v in splits.values())
    for n in NAMES:
        share = 100.0 * len(splits[n]) / total if total else 0.0
        print("%-5s %6d images (%.1f%%), %d groups"
              % (n, len(splits[n]), share, len({group_key(p) for p in splits[n]})))
    leaks = shared_keys(splits)
    print("shared keys:", leaks or "none")
    if a.write_lists:
        out = Path(a.write_lists)
        out.mkdir(parents=True, exist_ok=True)
        for n in NAMES:
            (out / (n + ".txt")).write_text(
                "".join("%s\n" % p for p in splits[n]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
