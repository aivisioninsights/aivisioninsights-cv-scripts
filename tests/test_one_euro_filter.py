import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import one_euro_filter as oe


def test_empty_input():
    assert oe.smooth([]) == []
    assert oe.jitter_score([]) == 0.0


def test_first_value_passes_through():
    assert oe.smooth([5.0])[0] == 5.0


def test_constant_signal_stays_constant():
    out = oe.smooth([3.0] * 50, min_cutoff=1.0, beta=0.01)
    assert all(abs(v - 3.0) < 1e-9 for v in out)


def test_noise_on_still_signal_is_reduced():
    rnd = random.Random(0)
    raw = [10 + rnd.gauss(0, 0.5) for _ in range(300)]
    out = oe.smooth(raw, fps=30, min_cutoff=1.0, beta=0.0)
    assert oe.jitter_score(out) < oe.jitter_score(raw) * 0.5


def test_higher_beta_reduces_lag_on_fast_step():
    sig = [0.0] * 30 + [100.0] * 30
    slow = oe.smooth(sig, fps=30, min_cutoff=1.0, beta=0.0)
    fast = oe.smooth(sig, fps=30, min_cutoff=1.0, beta=0.5)
    assert fast[35] > slow[35]  # follows the jump sooner


def test_output_stays_within_input_range():
    rnd = random.Random(1)
    raw = [math.sin(i / 10) * 5 + rnd.gauss(0, 0.2) for i in range(200)]
    out = oe.smooth(raw, min_cutoff=1.0, beta=0.01)
    assert min(raw) - 1e-9 <= min(out) and max(out) <= max(raw) + 1e-9


def test_jitter_score_known_value():
    # second differences of [0, 1, 0, 1] are |0-2+1|... = 2 and 2 -> mean 2
    assert oe.jitter_score([0, 1, 0, 1]) == 2.0
    assert oe.jitter_score([1, 2, 3, 4]) == 0.0  # straight line has no jitter
    assert oe.jitter_score([1, 2]) == 0.0


def test_read_values_skips_header_and_blank():
    assert oe.read_values(["x,y", "1.5,2", "", "3"]) == [1.5, 3.0]
