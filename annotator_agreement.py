"""Measure how well two annotators agree on bounding boxes.

Companion script for the guide:
https://aivisioninsights.com/how-to-measure-inter-annotator-agreement-for-bounding-boxes/

Boxes from annotator A and B are matched one-to-one (Hungarian matching on IoU,
same class only). It reports matched boxes, boxes only A drew, boxes only B drew,
and the mean IoU of matched pairs. Treat disagreement as a gap in the guideline,
not as a weak annotator.

Usage (two folders of YOLO txt files with the same file names):
    python annotator_agreement.py --a labels_a --b labels_b --floor 0.5
"""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def match(A, B, floor=0.3):
    """A, B: lists of (x1, y1, x2, y2, label).

    Returns (pairs, only_a, only_b). pairs holds (index_a, index_b, iou).
    """
    if not A or not B:
        return [], list(range(len(A))), list(range(len(B)))
    m = np.zeros((len(A), len(B)))
    for i, a in enumerate(A):
        for j, b in enumerate(B):
            m[i, j] = iou(a[:4], b[:4]) if a[4] == b[4] else 0.0
    rows, cols = linear_sum_assignment(-m)  # best total IoU
    pairs = [(i, j, m[i, j]) for i, j in zip(rows, cols) if m[i, j] >= floor]
    used_a = {p[0] for p in pairs}
    used_b = {p[1] for p in pairs}
    only_a = [i for i in range(len(A)) if i not in used_a]
    only_b = [j for j in range(len(B)) if j not in used_b]
    return pairs, only_a, only_b


def read_yolo(path):
    """Read one YOLO txt file into (x1, y1, x2, y2, class) tuples (normalised)."""
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c, x, y, w, h = int(float(parts[0])), *map(float, parts[1:5])
        out.append((x - w / 2, y - h / 2, x + w / 2, y + h / 2, c))
    return out


def compare_folders(dir_a, dir_b, floor=0.5):
    dir_a, dir_b = Path(dir_a), Path(dir_b)
    names = sorted({p.name for p in dir_a.glob("*.txt")} | {p.name for p in dir_b.glob("*.txt")})
    matched, only_a, only_b, ious = 0, 0, 0, []
    for n in names:
        pairs, oa, ob = match(read_yolo(dir_a / n), read_yolo(dir_b / n), floor)
        matched += len(pairs)
        only_a += len(oa)
        only_b += len(ob)
        ious += [p[2] for p in pairs]
    total = matched + only_a + only_b
    return {
        "files": len(names),
        "matched": matched,
        "only_a": only_a,
        "only_b": only_b,
        "mean_iou": float(np.mean(ious)) if ious else 0.0,
        "agreement": matched / total if total else 1.0,  # matched / all distinct boxes
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--a", required=True, type=Path)
    p.add_argument("--b", required=True, type=Path)
    p.add_argument("--floor", type=float, default=0.5,
                   help="min IoU for two boxes to count as the same object")
    args = p.parse_args()
    r = compare_folders(args.a, args.b, args.floor)
    print(f"files compared : {r['files']}")
    print(f"matched boxes  : {r['matched']}")
    print(f"only A drew    : {r['only_a']}")
    print(f"only B drew    : {r['only_b']}")
    print(f"mean IoU       : {r['mean_iou']:.3f}")
    print(f"agreement      : {r['agreement']:.1%}")


if __name__ == "__main__":
    main()
