import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

import depth_to_meters as d


def synth(meters, s=0.8, t=0.05):
    """Model output that is exactly an affine function of inverse depth."""
    inv = 1.0 / np.asarray(meters, float)
    return (inv - t) / s


def test_fit_recovers_known_scale_and_shift():
    m = np.array([1.5, 3.0, 5.0, 8.0])
    s, t = d.fit_scale_shift(synth(m), m)
    assert s == pytest.approx(0.8) and t == pytest.approx(0.05)


def test_to_meters_round_trip():
    m = np.array([[1.5, 3.0], [5.0, 8.0]])
    raw = synth(m)
    s, t = d.fit_scale_shift(raw.ravel(), m.ravel())
    assert d.to_meters(raw, s, t) == pytest.approx(m)


def test_to_meters_clips_non_positive_inverse():
    out = d.to_meters(np.array([0.0, -5.0]), 1.0, 0.0, min_inv=1e-3)
    assert np.all(np.isfinite(out)) and np.all(out == 1000.0)


def test_fit_input_errors():
    with pytest.raises(ValueError):
        d.fit_scale_shift([], [])
    with pytest.raises(ValueError):
        d.fit_scale_shift([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        d.fit_scale_shift([1.0, 2.0], [1.0, 0.0])


def test_guard_falls_back_on_negative_scale():
    # larger value at larger distance -> negative scale in inverse space
    vals, meters = [1.0, 2.0], [2.0, 4.0]
    s, t = d.fit_scale_shift(vals, meters)
    assert s < 0
    s2, t2, fb = d.fit_with_guard(vals, meters)
    assert fb and t2 == 0.0 and s2 > 0


def test_guard_no_fallback_for_good_fit_and_single_point_fallback():
    m = [1.5, 8.0]
    s, t, fb = d.fit_with_guard(list(synth(m)), m)
    assert not fb and s == pytest.approx(0.8)
    s1, t1, fb1 = d.fit_with_guard([2.0], [4.0])
    assert fb1 and t1 == 0.0 and s1 * 2.0 == pytest.approx(0.25)


def test_patch_median_ignores_one_noisy_pixel_and_handles_edge():
    a = np.ones((9, 9))
    a[4, 4] = 100.0
    assert d.patch_median(a, 4, 4) == 1.0
    assert d.patch_median(a, 0, 0) == 1.0
