"""Score predicted subtask time spans against human spans with temporal IoU.

Companion script for the guide:
https://aivisioninsights.com/check-lerobot-annotate-subtask-labels/

A gold span counts as a hit when some predicted span overlaps it with IoU of at
least the threshold (0.75 in the guide). The script also prints the margin of
error of a pass rate (95 percent, normal approximation) to size an audit.
It scores timing only: it says nothing about whether a label name is right.

Input JSON: {"episode_1": {"gold": [[0, 6], [6, 13]], "pred": [[0, 5.2], [5.2, 16.5]]}, ...}
Spans are [start_seconds, end_seconds].

Usage:
    python subtask_span_check.py spans.json --thr 0.75
    python subtask_span_check.py --margin-n 50 --margin-p 0.6
"""
import argparse
import json
import math


def tiou(a, b):
    """Temporal IoU of two (start, end) spans in seconds."""
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union else 0.0


def boundary_pass_rate(gold, pred, thr=0.75):
    """Share of gold spans matched by some predicted span (IoU >= thr).

    Unlike the code in the guide, empty gold returns 0.0 instead of raising
    ZeroDivisionError.
    """
    if not gold:
        return 0.0
    hits = sum(1 for g in gold if any(tiou(g, p) >= thr for p in pred))
    return hits / len(gold)


def margin_of_error(n, p=0.5, z=1.96):
    """Half-width of the simple 95 percent interval for a pass rate p over n episodes."""
    if n <= 0:
        raise ValueError("n must be positive")
    return z * math.sqrt(p * (1 - p) / n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("spans", nargs="?", help="JSON file with gold/pred spans per episode")
    ap.add_argument("--thr", type=float, default=0.75, help="IoU threshold (default 0.75)")
    ap.add_argument("--margin-n", type=int, help="print margin of error for n audited episodes")
    ap.add_argument("--margin-p", type=float, default=0.5, help="pass rate for --margin-n (default 0.5, worst case)")
    args = ap.parse_args()
    if args.margin_n:
        print(f"margin of error: {margin_of_error(args.margin_n, args.margin_p) * 100:.1f} points")
    if args.spans:
        with open(args.spans) as f:
            data = json.load(f)
        passed = 0
        for name, ep in data.items():
            rate = boundary_pass_rate(ep["gold"], ep["pred"], args.thr)
            ok = rate == 1.0
            passed += ok
            print(f"{name}: boundary pass rate {rate:.2f} -> {'pass' if ok else 'fail'}")
        print(f"episodes with every boundary inside IoU {args.thr}: {passed}/{len(data)}")
    elif not args.margin_n:
        ap.error("give a spans file or --margin-n")


if __name__ == "__main__":
    main()
