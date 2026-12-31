import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import annotation_quality_demo as q


def test_iou_identical_disjoint_partial_degenerate():
    assert q.iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert q.iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert q.iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert q.iou([0, 0, 0, 0], [0, 0, 0, 0]) == 0.0


def test_kappa_perfect_chance_and_constant():
    a = np.array([0, 1, 0, 1, 1, 0])
    assert q.cohen_kappa(a, a) == 1.0
    assert q.cohen_kappa([0, 0, 0], [0, 0, 0]) == 1.0
    assert q.cohen_kappa([0, 1, 0, 1], [1, 0, 1, 0]) == pytest.approx(-1.0)
    with pytest.raises(ValueError):
        q.cohen_kappa([], [])
    with pytest.raises(ValueError):
        q.cohen_kappa([0, 1], [0])


def test_kappa_matches_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    for _ in range(20):
        a, b = rng.integers(0, 3, 50), rng.integers(0, 3, 50)
        assert q.cohen_kappa(a, b) == pytest.approx(sk.cohen_kappa_score(a, b))


def test_precision_recall_edges():
    assert q.precision_recall([1, 1, 0, 0], [1, 0, 1, 0]) == (1, 1, 1, 0.5, 0.5)
    tp, fp, fn, p, r = q.precision_recall([0, 0], [0, 0])
    assert (tp, fp, fn, p, r) == (0, 0, 0, None, None)
    assert q.precision_recall([1, 1], [1, 1])[3:] == (1.0, 1.0)


def test_zero_noise_gives_iou_one_and_is_reproducible():
    r = q.run(seed=3, sigma=0.0)
    assert np.allclose(r["ious"], 1.0)
    a, b = q.run(seed=5), q.run(seed=5)
    assert (a["ious"] == b["ious"]).all() and a["kappa"] == b["kappa"]


def test_more_noise_lowers_iou():
    low = q.run(seed=7, sigma=2.0)["ious"].mean()
    high = q.run(seed=7, sigma=15.0)["ious"].mean()
    assert high < low


def test_default_run_matches_post_output():
    # Numbers printed in the guide (seed 42, sigma 6) as reproduced in this run.
    out = q.report(q.run())
    assert "mean IoU: 0.824  median: 0.842  min: 0.573" in out
    assert "boxes with IoU >= 0.75: 83 of 100" in out
    assert "Cohen's kappa: 0.746" in out
    assert "TP=15 FP=1 FN=2 precision=0.94 recall=0.88" in out


def test_cli_runs(capsys):
    q.main(["--seed", "1", "--n", "20"])
    assert "Cohen's kappa" in capsys.readouterr().out
