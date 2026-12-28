"""Convert relative depth model output (e.g. Depth Anything V2) to meters.

Companion script for the guide:
https://aivisioninsights.com/convert-depth-anything-v2-output-to-meters/

Fits inverse_meters = s * value + t from a few measured distances, applies it
to the whole raw array, then flips back to meters. If the fit gives a negative
scale it falls back to a scale-only fit (t = 0), as in the guide. The fit is
valid only for the camera view it was measured in.

Usage:
    python depth_to_meters.py raw_depth.npy out_meters.npy \
        --point 120 340 2.1 --point 400 90 4.8 --point 300 500 6.3
(--point is: row column measured_meters; use raw float output, not a saved image)
"""
import argparse

import numpy as np


def fit_scale_shift(model_vals, meters):
    """Least squares fit of inverse meters = s * value + t. Returns (s, t)."""
    v = np.asarray(model_vals, float)
    m = np.asarray(meters, float)
    if v.shape != m.shape or v.size == 0:
        raise ValueError("need the same, non-zero number of values and distances")
    if np.any(m <= 0):
        raise ValueError("measured distances must be positive")
    inv = 1.0 / m
    A = np.stack([v, np.ones_like(v)], axis=1)
    (s, t), *_ = np.linalg.lstsq(A, inv, rcond=None)
    return float(s), float(t)


def fit_scale_only(model_vals, meters):
    v = np.asarray(model_vals, float)
    inv = 1.0 / np.asarray(meters, float)
    return float(v @ inv / (v @ v)), 0.0


def fit_with_guard(model_vals, meters):
    """Scale and shift fit; scale-only fallback if the scale is not positive.

    Returns (s, t, used_fallback). With fewer than 2 points a shift cannot be
    fitted, so the scale-only fit is used (an addition to the guide's code).
    """
    if len(model_vals) < 2:
        s, t = fit_scale_only(model_vals, meters)
        return s, t, True
    s, t = fit_scale_shift(model_vals, meters)
    if s <= 0:
        s, t = fit_scale_only(model_vals, meters)
        return s, t, True
    return s, t, False


def to_meters(raw_map, s, t, min_inv=1e-3):
    """Apply the fit and flip to meters. min_inv=1e-3 caps depth at 1000 m."""
    inv = np.clip(s * np.asarray(raw_map, float) + t, min_inv, None)
    return 1.0 / inv


def patch_median(raw_map, y, x, half=2):
    """Median of a (2*half+1) square patch around (y, x), clipped at the edges."""
    patch = raw_map[max(0, y - half): y + half + 1, max(0, x - half): x + half + 1]
    return float(np.median(patch))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("raw", help=".npy file with the raw float depth map (H x W)")
    ap.add_argument("out", help=".npy file to write the depth in meters")
    ap.add_argument("--point", nargs=3, type=float, action="append", required=True,
                    metavar=("ROW", "COL", "METERS"), help="measured reference point (repeat)")
    ap.add_argument("--min-inv", type=float, default=1e-3)
    args = ap.parse_args()
    raw = np.load(args.raw)
    vals = [patch_median(raw, int(r), int(c)) for r, c, _ in args.point]
    s, t, fallback = fit_with_guard(vals, [m for _, _, m in args.point])
    if fallback:
        print("warning: negative scale or fewer than 2 points, used scale-only fit")
    np.save(args.out, to_meters(raw, s, t, args.min_inv))
    print(f"s={s:.6g} t={t:.6g}; wrote {args.out}")


if __name__ == "__main__":
    main()
