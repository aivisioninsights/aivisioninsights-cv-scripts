import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytest.importorskip("skimage")
import remove_mask_speckle as r


def test_removes_small_island_keeps_big_blob():
    m = np.zeros((50, 50), bool)
    m[5:25, 5:25] = True      # 400 px
    m[40, 40] = True          # 1 px speckle
    m[42:44, 45:47] = True    # 4 px speckle
    out, s = r.clean_mask(m, min_area=10)
    assert out[10, 10] and not out[40, 40] and not out[42, 45]
    assert out.sum() == 400
    assert s == dict(islands_before=3, islands_removed=2, islands_after=1)


def test_fills_small_interior_hole_only():
    m = np.zeros((40, 40), bool)
    m[5:30, 5:30] = True
    m[15, 15] = False                 # 1 px hole inside
    out, _ = r.clean_mask(m, min_area=5)
    assert out[15, 15]
    m2 = m.copy()
    m2[10:20, 10:20] = False          # 100 px hole, bigger than min_area
    out2, _ = r.clean_mask(m2, min_area=5)
    assert not out2[15, 15]


def test_small_background_touching_border_is_not_filled():
    m = np.ones((20, 20), bool)
    m[0, 0] = False                   # corner notch touches the border
    out, _ = r.clean_mask(m, min_area=5)
    assert not out[0, 0]


def test_empty_mask():
    out, s = r.clean_mask(np.zeros((10, 10), bool))
    assert not out.any()
    assert s == dict(islands_before=0, islands_removed=0, islands_after=0)


def test_full_mask_unchanged():
    out, s = r.clean_mask(np.ones((10, 10), bool), min_area=5)
    assert out.all() and s["islands_after"] == 1


def test_clean_mask_is_idempotent_and_input_untouched():
    rng = np.random.default_rng(0)
    m = rng.random((60, 60)) > 0.6
    before = m.copy()
    once, _ = r.clean_mask(m, min_area=8)
    twice, _ = r.clean_mask(once, min_area=8)
    assert (m == before).all()
    assert (once == twice).all()


def test_connectivity_diagonal_pixels():
    m = np.zeros((10, 10), bool)
    m[2, 2] = m[3, 3] = m[4, 4] = True   # diagonal line of 3 px
    out4, _ = r.clean_mask(m, min_area=3, connectivity=1)
    out8, _ = r.clean_mask(m, min_area=3, connectivity=2)
    assert not out4.any()                 # 3 separate 1-px islands
    assert out8.sum() == 3                # one 3-px island


def test_rejects_non_2d():
    with pytest.raises(ValueError):
        r.clean_mask(np.zeros((2, 3, 4)))


def test_cli_roundtrip(tmp_path, capsys):
    m = np.zeros((30, 30), bool)
    m[5:20, 5:20] = True
    m[28, 28] = True
    np.save(tmp_path / "in.npy", m)
    r.main([str(tmp_path / "in.npy"), str(tmp_path / "out.npy"), "--min-area", "10"])
    out = np.load(tmp_path / "out.npy")
    assert out.sum() == 225
    assert "islands_removed': 1" in capsys.readouterr().out
