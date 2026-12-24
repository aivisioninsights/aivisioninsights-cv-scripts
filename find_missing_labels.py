"""Find boxes a model is confident about but your YOLO labels do not contain.

Companion script for the guide:
https://aivisioninsights.com/find-missing-labels-in-a-yolo-dataset/

It runs a trained YOLO model over a validation folder and lists confident
predictions that have no ground-truth box nearby (IoU below --max-iou).
These are candidates for MISSING labels. They are not proof: a human must
open each image and decide.

Usage:
    python find_missing_labels.py --weights best.pt \
        --images dataset/images/val --labels dataset/labels/val
"""
import argparse
from pathlib import Path

import numpy as np


def read_labels(path):
    """Read a YOLO txt file into an (n, 5) array: class, xc, yc, w, h."""
    path = Path(path)
    if not path.exists():
        return np.zeros((0, 5))
    rows = [r.split() for r in path.read_text().splitlines() if r.strip()]
    return np.array(rows, dtype=float).reshape(-1, 5)


def to_xyxy(b):
    """Convert (n, 4) x_center, y_center, w, h to x1, y1, x2, y2."""
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    x, y, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)


def iou_matrix(a, b):
    """Pairwise IoU between two (n, 4) and (m, 4) arrays of xyxy boxes."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(axis=2)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def suspect_indices(pred_xyxy, gt_xyxy, max_iou=0.1):
    """Indices of predicted boxes that overlap no ground-truth box above max_iou."""
    ious = iou_matrix(pred_xyxy, gt_xyxy)
    out = []
    for i in range(len(pred_xyxy)):
        best = ious[i].max() if ious.shape[1] else 0.0
        if best < max_iou:
            out.append(i)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--weights", required=True, help="YOLO weights, e.g. best.pt")
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--conf", type=float, default=0.5, help="min prediction confidence")
    p.add_argument("--max-iou", type=float, default=0.1,
                   help="no label nearby means IoU below this")
    p.add_argument("--top", type=int, default=50, help="how many suspects to print")
    args = p.parse_args()

    from ultralytics import YOLO  # imported here so the helpers work without it

    model = YOLO(args.weights)  # ideally a model that did NOT train on these images
    suspects = []
    for r in model.predict(source=str(args.images), conf=args.conf,
                           stream=True, verbose=False):
        labels = read_labels(args.labels / (Path(r.path).stem + ".txt"))
        gt = to_xyxy(labels[:, 1:5])
        pred = r.boxes.xyxyn.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        for i in suspect_indices(pred, gt, args.max_iou):
            suspects.append((float(conf[i]), Path(r.path).name, model.names[cls[i]]))

    suspects.sort(reverse=True)
    print(len(suspects), "suspects")
    for c, name, label in suspects[: args.top]:
        print(f"{c:.2f}  {label:<15} {name}")


if __name__ == "__main__":
    main()
