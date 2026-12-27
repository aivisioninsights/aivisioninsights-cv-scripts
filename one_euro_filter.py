"""One Euro filter for smoothing keypoint coordinates in video.

Companion script for the guide:
https://aivisioninsights.com/reduce-keypoint-jitter-video-pose-estimation/

The One Euro filter (Casiez, Roussel and Vogel, CHI 2012) is a low-pass filter
whose cut-off rises with speed: slow joints are smoothed hard, fast joints
lightly. Use one filter per keypoint and per axis, keyed by a tracking ID.

Usage (CSV with one coordinate per row, a header line is allowed):
    python one_euro_filter.py --input x_values.csv --fps 30 \
        --min-cutoff 1.0 --beta 0.01 > smoothed.csv
"""
import argparse
import math
import sys


class LowPass:
    """Exponential smoothing with a per-call alpha."""

    def __init__(self):
        self.y = None

    def __call__(self, x, alpha):
        self.y = x if self.y is None else alpha * x + (1 - alpha) * self.y
        return self.y


class OneEuro:
    def __init__(self, fps=30.0, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
        self.fps, self.min_cutoff = fps, min_cutoff
        self.beta, self.d_cutoff = beta, d_cutoff
        self.x_f, self.dx_f, self.prev = LowPass(), LowPass(), None

    def _alpha(self, cutoff):
        tau = 1.0 / (2 * math.pi * cutoff)
        return 1.0 / (1.0 + tau * self.fps)

    def __call__(self, x):
        dx = 0.0 if self.prev is None else (x - self.prev) * self.fps
        self.prev = x
        dx_hat = self.dx_f(dx, self._alpha(self.d_cutoff))
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        return self.x_f(x, self._alpha(cutoff))


def smooth(values, fps=30.0, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
    """Filter a list of floats frame by frame and return the smoothed list."""
    f = OneEuro(fps=fps, min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
    return [f(float(v)) for v in values]


def jitter_score(values):
    """Average absolute second difference (the score used in the guide)."""
    v = list(values)
    if len(v) < 3:
        return 0.0
    d2 = [abs(v[i + 1] - 2 * v[i] + v[i - 1]) for i in range(1, len(v) - 1)]
    return sum(d2) / len(d2)


def read_values(lines):
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(float(line.split(",")[0]))
        except ValueError:
            continue  # header or non-numeric row
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True, help="CSV/text file, one coordinate per row")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--min-cutoff", type=float, default=1.0, help="must be > 0")
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--d-cutoff", type=float, default=1.0)
    args = ap.parse_args()
    if args.min_cutoff <= 0 or args.d_cutoff <= 0 or args.fps <= 0:
        ap.error("--fps, --min-cutoff and --d-cutoff must be greater than 0")
    with open(args.input) as fh:
        raw = read_values(fh)
    out = smooth(raw, args.fps, args.min_cutoff, args.beta, args.d_cutoff)
    for v in out:
        print(f"{v:.6f}")
    print(f"jitter score raw={jitter_score(raw):.4f} smoothed={jitter_score(out):.4f}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
