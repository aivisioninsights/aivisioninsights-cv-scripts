"""Flag odd YOLO label files so you can review auto labels without scores.

Companion script for the guide:
https://aivisioninsights.com/how-to-review-auto-labels-without-confidence-scores/

Rules (same as the guide): empty file, crowded image (too many boxes), tiny
box (area below a minimum), duplicate (same class, very high IoU). The cut-offs
are starting values: tune them to your data. A flag is a hint, not proof.

Usage:
    python review_auto_labels.py labels_dir
    python review_auto_labels.py labels_dir --min-area 0.0004 --dup-iou 0.8 --max-boxes 40
"""
import argparse
from pathlib import Path


def iou(a, b):
    """a, b: (cx, cy, w, h) normalised YOLO boxes."""
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw = max(0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0


def read(path):
    """Return rows of (class_id, cx, cy, w, h). Short or blank lines are skipped."""
    rows = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if len(p) >= 5:
            rows.append((int(p[0]), *map(float, p[1:5])))
    return rows


def flags(rows, min_area=0.0004, dup_iou=0.8, max_boxes=40):
    out = []
    if not rows:
        out.append("empty")
    if len(rows) > max_boxes:
        out.append("crowded")
    for i, a in enumerate(rows):
        if a[3] * a[4] < min_area:
            out.append("tiny_box")
        for b in rows[i + 1:]:
            if a[0] == b[0] and iou(a[1:], b[1:]) > dup_iou:
                out.append("duplicate")
    return sorted(set(out))


def scan(folder, **kwargs):
    """Return {file_name: [flags]} for every .txt file that has at least one flag."""
    result = {}
    for f in sorted(Path(folder).glob("*.txt")):
        fl = flags(read(f), **kwargs)
        if fl:
            result[f.name] = fl
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("labels_dir", help="folder of YOLO .txt label files")
    ap.add_argument("--min-area", type=float, default=0.0004)
    ap.add_argument("--dup-iou", type=float, default=0.8)
    ap.add_argument("--max-boxes", type=int, default=40)
    args = ap.parse_args()
    found = scan(args.labels_dir, min_area=args.min_area,
                 dup_iou=args.dup_iou, max_boxes=args.max_boxes)
    for name, fl in found.items():
        print(name, ",".join(fl))


if __name__ == "__main__":
    main()
