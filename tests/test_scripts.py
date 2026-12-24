import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import annotator_agreement as aa
import find_missing_labels as fm


def test_iou_matrix_identical_and_disjoint():
    a = np.array([[0, 0, 1, 1]], dtype=float)
    b = np.array([[0, 0, 1, 1], [2, 2, 3, 3]], dtype=float)
    m = fm.iou_matrix(a, b)
    assert abs(m[0, 0] - 1.0) < 1e-6
    assert m[0, 1] == 0.0


def test_to_xyxy():
    out = fm.to_xyxy([[0.5, 0.5, 0.2, 0.4]])
    assert np.allclose(out, [[0.4, 0.3, 0.6, 0.7]])


def test_suspect_indices_flags_unlabelled_box():
    gt = np.array([[0.1, 0.1, 0.3, 0.3]])
    pred = np.array([[0.1, 0.1, 0.3, 0.3], [0.6, 0.6, 0.9, 0.9]])
    assert fm.suspect_indices(pred, gt, 0.1) == [1]


def test_suspect_indices_with_no_labels():
    pred = np.array([[0.1, 0.1, 0.3, 0.3]])
    assert fm.suspect_indices(pred, np.zeros((0, 4)), 0.1) == [0]


def test_match_pairs_same_class_only():
    A = [(0, 0, 1, 1, 0), (2, 2, 3, 3, 1)]
    B = [(0, 0, 1, 1, 0), (2, 2, 3, 3, 0)]  # second box has a different class
    pairs, only_a, only_b = aa.match(A, B, floor=0.5)
    assert len(pairs) == 1 and only_a == [1] and only_b == [1]


def test_match_empty_side():
    pairs, oa, ob = aa.match([], [(0, 0, 1, 1, 0)])
    assert pairs == [] and oa == [] and ob == [0]


def test_compare_folders(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    (a / "img1.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.2 0.2 0.1 0.1\n")
    (b / "img1.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    r = aa.compare_folders(a, b, floor=0.5)
    assert r["matched"] == 1 and r["only_a"] == 1 and r["only_b"] == 0
    assert abs(r["mean_iou"] - 1.0) < 1e-6
