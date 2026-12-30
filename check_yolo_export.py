"""Sanity-check a YOLO-format export (images/ + labels/) after a rushed download.

Companion script for the guide:
https://aivisioninsights.com/annotation-vendor-shuts-down/

Reports images with no label file, label files with no image, empty label
files, class ids out of range, boxes outside the 0-1 range, malformed rows and
the number of boxes per class id. Standard library only.

Usage:
    python check_yolo_export.py path/to/export 5
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def check_yolo(root, num_classes):
    """Return a dict of findings for an export folder with images/ and labels/."""
    root = Path(root)
    images = {p.stem for p in (root / "images").rglob("*") if p.suffix.lower() in IMG_EXT}
    labels = {p.stem: p for p in (root / "labels").rglob("*.txt")}
    empty, bad_class, bad_box, malformed = [], [], [], []
    per_class = Counter()
    for stem, path in labels.items():
        rows = [ln.split() for ln in path.read_text().splitlines() if ln.strip()]
        if not rows:
            empty.append(path.name)
        for parts in rows:
            try:
                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:5])
                if len(parts) < 5:
                    raise ValueError("too few columns")
            except ValueError:
                malformed.append(path.name)
                continue
            per_class[cls] += 1
            if not 0 <= cls < num_classes:
                bad_class.append(path.name)
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                bad_box.append(path.name)
    return {
        "n_images": len(images),
        "n_labels": len(labels),
        "images_without_label": sorted(images - labels.keys()),
        "labels_without_image": sorted(labels.keys() - images),
        "empty_labels": sorted(empty),
        "class_out_of_range": sorted(set(bad_class)),
        "box_out_of_range": sorted(set(bad_box)),
        "malformed_rows": sorted(set(malformed)),
        "per_class": dict(sorted(per_class.items())),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", help="export folder containing images/ and labels/")
    ap.add_argument("num_classes", type=int, help="number of classes")
    args = ap.parse_args()
    r = check_yolo(args.root, args.num_classes)
    print(f"images: {r['n_images']}   label files: {r['n_labels']}")
    print("images with no label file:", r["images_without_label"])
    print("label files with no image:", r["labels_without_image"])
    print("empty label files:", r["empty_labels"])
    print("class id out of range:", r["class_out_of_range"])
    print("box outside 0-1 range:", r["box_out_of_range"])
    print("malformed rows:", r["malformed_rows"])
    print("boxes per class id:", r["per_class"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
