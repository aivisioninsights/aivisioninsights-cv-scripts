import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import subtask_span_check as ssc


def test_tiou_identical_disjoint_zero_length():
    assert ssc.tiou((0, 6), (0, 6)) == 1.0
    assert ssc.tiou((0, 1), (2, 3)) == 0.0
    assert ssc.tiou((1, 1), (1, 1)) == 0.0


def test_guide_worked_examples():
    assert ssc.tiou((0, 6), (0, 5.2)) == pytest.approx(5.2 / 6)
    assert ssc.tiou((19, 30), (24, 30)) == pytest.approx(6 / 11)


def test_guide_example_pass_rate_is_quarter():
    gold = [(0, 6), (6, 13), (13, 19), (19, 30)]
    pred = [(0, 5.2), (5.2, 16.5), (16.5, 24), (24, 30)]
    assert ssc.boundary_pass_rate(gold, pred) == 0.25


def test_pass_rate_edge_cases():
    gold = [(0, 5), (5, 10)]
    assert ssc.boundary_pass_rate(gold, gold) == 1.0
    assert ssc.boundary_pass_rate(gold, []) == 0.0
    assert ssc.boundary_pass_rate(gold, [(20, 30)]) == 0.0
    assert ssc.boundary_pass_rate([], gold) == 0.0  # guide's code would raise


def test_margin_of_error_matches_guide():
    assert ssc.margin_of_error(100) * 100 == pytest.approx(9.8, abs=0.01)
    assert ssc.margin_of_error(385) * 100 == pytest.approx(5.0, abs=0.01)
    assert ssc.margin_of_error(1068) * 100 == pytest.approx(3.0, abs=0.01)
    assert ssc.margin_of_error(50, 0.6) * 100 == pytest.approx(13.6, abs=0.05)
    with pytest.raises(ValueError):
        ssc.margin_of_error(0)
