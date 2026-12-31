"""Worked example: box IoU and Cohen's kappa on synthetic annotation data.

Companion script for the guide:
https://aivisioninsights.com/data-annotation-quality-checklist/

It makes 100 random gold boxes, simulates an annotator by adding Gaussian noise
to every box edge, and reports IoU statistics (overall and small vs large
boxes). It then simulates two annotators labeling objects ok/defect and
reports raw agreement, Cohen's kappa, and precision/recall against the gold
labels. All data is synthetic: this shows how the metrics behave, it is not a
benchmark of any real project.

Usage:
    python annotation_quality_demo.py --seed 42 --sigma 6
"""
import argparse

import numpy as np


def iou(a, b):
    """IoU of two boxes given as [x1, y1, x2, y2]."""
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def cohen_kappa(a1, a2):
    """Cohen's kappa for two label arrays (same as sklearn.metrics.cohen_kappa_score)."""
    a1, a2 = np.asarray(a1), np.asarray(a2)
    if a1.shape != a2.shape or a1.size == 0:
        raise ValueError("label arrays must be non-empty and the same length")
    po = float((a1 == a2).mean())
    pe = sum(float((a1 == c).mean()) * float((a2 == c).mean()) for c in np.unique(np.concatenate([a1, a2])))
    if pe == 1.0:
        return 1.0  # both annotators used one identical label everywhere
    return (po - pe) / (1.0 - pe)


def precision_recall(pred, truth):
    """Return (tp, fp, fn, precision, recall); precision/recall are None if undefined."""
    pred, truth = np.asarray(pred).astype(bool), np.asarray(truth).astype(bool)
    tp = int((pred & truth).sum())
    fp = int((pred & ~truth).sum())
    fn = int((~pred & truth).sum())
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    return tp, fp, fn, precision, recall


def make_gold_boxes(rng, n=100, size=1000):
    w = rng.uniform(40, 200, n)
    h = rng.uniform(40, 200, n)
    x1 = rng.uniform(0, size - w)
    y1 = rng.uniform(0, size - h)
    return np.stack([x1, y1, x1 + w, y1 + h], axis=1)


def run(seed=42, n=100, sigma=6.0, defect_rate=0.20, flip=0.06):
    rng = np.random.default_rng(seed)
    gold = make_gold_boxes(rng, n)
    w, h = gold[:, 2] - gold[:, 0], gold[:, 3] - gold[:, 1]
    annot = gold + rng.normal(0, sigma, gold.shape)
    ious = np.array([iou(g, a) for g, a in zip(gold, annot)])
    area = w * h
    small = area < np.median(area)

    truth = rng.random(n) < defect_rate

    def label(truth, flip):
        flips = rng.random(len(truth)) < flip
        return np.where(flips, ~truth, truth).astype(int)

    a1 = label(truth, flip)
    a2 = label(truth, flip)
    return dict(
        n=n, ious=ious, small=small, truth=truth, a1=a1, a2=a2,
        raw_agreement=float((a1 == a2).mean()), kappa=cohen_kappa(a1, a2),
        pr=precision_recall(a1, truth),
    )


def report(r):
    ious, small, n = r["ious"], r["small"], r["n"]
    lines = [f"mean IoU: {ious.mean():.3f}  median: {np.median(ious):.3f}  min: {ious.min():.3f}"]
    for t in (0.5, 0.75, 0.9):
        lines.append(f"boxes with IoU >= {t}: {(ious >= t).sum()} of {n}")
    lines.append(f"mean IoU small half: {ious[small].mean():.3f}  large half: {ious[~small].mean():.3f}")
    lines.append(
        f"IoU>=0.75 small half: {(ious[small] >= 0.75).sum()} of {small.sum()}  "
        f"large half: {(ious[~small] >= 0.75).sum()} of {(~small).sum()}"
    )
    lines.append(f"defects (annotator 1): {r['a1'].sum()}, (annotator 2): {r['a2'].sum()}")
    lines.append(f"raw agreement: {r['raw_agreement']:.2f}")
    lines.append(f"Cohen's kappa: {r['kappa']:.3f}")
    tp, fp, fn, p, rc = r["pr"]
    fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
    lines.append(f"vs gold: TP={tp} FP={fp} FN={fn} precision={fmt(p)} recall={fmt(rc)}")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n", type=int, default=100, help="number of boxes/objects")
    p.add_argument("--sigma", type=float, default=6.0, help="edge noise in pixels")
    p.add_argument("--defect-rate", type=float, default=0.20)
    p.add_argument("--flip", type=float, default=0.06, help="label error rate per annotator")
    a = p.parse_args(argv)
    print(report(run(a.seed, a.n, a.sigma, a.defect_rate, a.flip)))


if __name__ == "__main__":
    main()
