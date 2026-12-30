"""Score OCR reading order and split a page into columns with a recursive XY-cut.

Companion script for the guide:
https://aivisioninsights.com/fix-ocr-reading-order-multi-column-pdfs/

Reading order is scored with a normalized edit distance (0 = perfect, 1 = fully
wrong). `xy_cut` orders text boxes by cutting the page at empty gaps, so
columns are read one after the other instead of line by line across the page.

Usage:
    python reading_order_score.py boxes.json
    python reading_order_score.py --demo

boxes.json: {"boxes": [["name", x0, y0, x1, y1], ...], "gold": ["name", ...]}
"""
import argparse
import json
import sys


def edit_distance(a, b):
    """Levenshtein distance between two sequences."""
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def reading_order_score(pred, gold):
    """Normalized edit distance: 0.0 is perfect, 1.0 is fully wrong."""
    return edit_distance(pred, gold) / max(len(pred), len(gold), 1)


def xy_cut(boxes, min_gap=12):
    """Order boxes (name, x0, y0, x1, y1) with a recursive XY-cut.

    Horizontal cuts (empty rows) are tried first, then vertical cuts (empty
    columns). If no gap of at least `min_gap` exists, boxes are sorted by
    top edge, then left edge.
    """
    if len(boxes) <= 1:
        return [b[0] for b in boxes]

    def split(items, lo, hi):
        items = sorted(items, key=lambda b: b[lo])
        edge = items[0][hi]
        for k in range(1, len(items)):
            if items[k][lo] - edge >= min_gap:
                return items[:k], items[k:]
            edge = max(edge, items[k][hi])
        return None

    cut = split(boxes, 2, 4) or split(boxes, 1, 3)
    if cut:
        return xy_cut(cut[0], min_gap) + xy_cut(cut[1], min_gap)
    return [b[0] for b in sorted(boxes, key=lambda b: (b[2], b[1]))]


def top_sort(boxes):
    """The naive order: sort by top edge only (the problem the guide describes)."""
    return [b[0] for b in sorted(boxes, key=lambda b: (b[2], b[1]))]


DEMO_BOXES = [
    ("title", 50, 20, 550, 50),
    ("c1a", 50, 80, 270, 130), ("c2a", 330, 80, 550, 130),
    ("c1b", 50, 140, 270, 190), ("c2b", 330, 140, 550, 190),
    ("c1c", 50, 200, 270, 250), ("c2c", 330, 200, 550, 250),
    ("footer", 50, 280, 550, 300),
]
DEMO_GOLD = ["title", "c1a", "c1b", "c1c", "c2a", "c2b", "c2c", "footer"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input", nargs="?", help="JSON file with boxes and gold order")
    ap.add_argument("--demo", action="store_true", help="use a synthetic two-column page")
    ap.add_argument("--min-gap", type=float, default=12)
    args = ap.parse_args()
    if args.demo:
        boxes, gold = DEMO_BOXES, DEMO_GOLD
    elif args.input:
        with open(args.input) as f:
            data = json.load(f)
        boxes, gold = [tuple(b) for b in data["boxes"]], data["gold"]
    else:
        ap.error("give a JSON file or --demo")
    for label, order in (("top-edge sort", top_sort(boxes)),
                         ("xy-cut", xy_cut(boxes, args.min_gap))):
        print(f"{label:>14}: score={reading_order_score(order, gold):.3f}  {order}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
