import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import review_auto_labels as ral


def test_iou_identical_and_disjoint():
    assert abs(ral.iou((0.5, 0.5, 0.2, 0.2), (0.5, 0.5, 0.2, 0.2)) - 1.0) < 1e-9
    assert ral.iou((0.1, 0.1, 0.1, 0.1), (0.9, 0.9, 0.1, 0.1)) == 0
    assert ral.iou((0.5, 0.5, 0.0, 0.0), (0.5, 0.5, 0.0, 0.0)) == 0  # zero area


def test_empty_rows_flagged_empty():
    assert ral.flags([]) == ["empty"]


def test_clean_file_has_no_flags():
    rows = [(0, 0.3, 0.3, 0.2, 0.2), (1, 0.7, 0.7, 0.2, 0.2)]
    assert ral.flags(rows) == []


def test_tiny_box_flagged():
    assert ral.flags([(0, 0.5, 0.5, 0.01, 0.01)]) == ["tiny_box"]


def test_duplicate_same_class_flagged_but_not_other_class():
    a = (0, 0.5, 0.5, 0.3, 0.3)
    assert ral.flags([a, a]) == ["duplicate"]
    assert ral.flags([a, (1, 0.5, 0.5, 0.3, 0.3)]) == []


def test_crowded_flagged():
    rows = [(0, 0.01 + i * 0.02, 0.5, 0.01, 0.05) for i in range(41)]
    assert "crowded" in ral.flags(rows)
    assert "crowded" not in ral.flags(rows, max_boxes=100)


def test_read_skips_short_lines_and_ignores_extra_columns(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 0.5 0.5 0.2 0.2\n\n1 0.5\n2 0.1 0.1 0.1 0.1 0.9\n")
    assert ral.read(p) == [(0, 0.5, 0.5, 0.2, 0.2), (2, 0.1, 0.1, 0.1, 0.1)]


def test_scan_folder(tmp_path):
    (tmp_path / "ok.txt").write_text("0 0.3 0.3 0.2 0.2\n")
    (tmp_path / "empty.txt").write_text("")
    (tmp_path / "dup.txt").write_text("0 0.5 0.5 0.3 0.3\n0 0.5 0.5 0.3 0.3\n")
    assert ral.scan(tmp_path) == {"dup.txt": ["duplicate"], "empty.txt": ["empty"]}
    assert ral.scan(tmp_path / "nonexistent") == {}
