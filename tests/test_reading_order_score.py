import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import reading_order_score as r


def test_edit_distance_basics():
    assert r.edit_distance([], []) == 0
    assert r.edit_distance("abc", "abc") == 0
    assert r.edit_distance("abc", "") == 3
    assert r.edit_distance("kitten", "sitting") == 3


def test_score_empty_identical_disjoint():
    assert r.reading_order_score([], []) == 0.0
    assert r.reading_order_score(["a", "b"], ["a", "b"]) == 0.0
    assert r.reading_order_score(["a", "b"], ["c", "d"]) == 1.0


def test_demo_page_top_sort_vs_xy_cut():
    top = r.top_sort(r.DEMO_BOXES)
    assert top == ["title", "c1a", "c2a", "c1b", "c2b", "c1c", "c2c", "footer"]
    assert r.reading_order_score(top, r.DEMO_GOLD) == 0.5
    cut = r.xy_cut(r.DEMO_BOXES)
    assert cut == r.DEMO_GOLD
    assert r.reading_order_score(cut, r.DEMO_GOLD) == 0.0


def test_xy_cut_empty_and_single():
    assert r.xy_cut([]) == []
    assert r.xy_cut([("a", 0, 0, 10, 10)]) == ["a"]


def test_xy_cut_no_gap_falls_back_to_top_then_left():
    boxes = [("b", 5, 0, 30, 20), ("a", 0, 0, 30, 20), ("c", 0, 10, 30, 30)]
    assert r.xy_cut(boxes) == ["a", "b", "c"]


def test_xy_cut_small_gap_below_min_gap_is_not_cut():
    boxes = [("l", 0, 0, 100, 10), ("r", 105, 0, 200, 10), ("l2", 0, 12, 100, 22)]
    # gap of 5 < 12, rows overlap by no gap >= 12 either -> plain sort
    assert r.xy_cut(boxes, min_gap=12) == ["l", "r", "l2"]


def test_xy_cut_input_order_does_not_matter():
    shuffled = list(reversed(r.DEMO_BOXES))
    assert r.xy_cut(shuffled) == r.DEMO_GOLD


def test_cli_demo(capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["reading_order_score.py", "--demo"])
    assert r.main() == 0
    out = capsys.readouterr().out
    assert "score=0.500" in out and "score=0.000" in out
