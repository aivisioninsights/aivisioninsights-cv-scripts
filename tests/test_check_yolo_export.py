import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import check_yolo_export as c


def make(root, images, labels):
    (root / "images").mkdir(parents=True)
    (root / "labels").mkdir(parents=True)
    for n in images:
        (root / "images" / n).write_bytes(b"x")
    for n, text in labels.items():
        (root / "labels" / n).write_text(text)


def test_clean_export_has_no_findings(tmp_path):
    make(tmp_path, ["a.jpg", "b.PNG"],
         {"a.txt": "0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n", "b.txt": "1 0.5 0.5 1 1\n"})
    r = c.check_yolo(tmp_path, 2)
    assert r["n_images"] == 2 and r["n_labels"] == 2
    assert r["images_without_label"] == [] and r["labels_without_image"] == []
    assert r["empty_labels"] == [] and r["class_out_of_range"] == []
    assert r["box_out_of_range"] == [] and r["malformed_rows"] == []
    assert r["per_class"] == {0: 1, 1: 2}


def test_four_planted_problems(tmp_path):
    make(tmp_path, ["a.jpg", "b.jpg", "c.jpg", "d.jpg"],
         {"b.txt": "", "c.txt": "9 0.5 0.5 0.2 0.2\n", "d.txt": "0 1.5 0.5 0.2 0.2\n",
          "orphan.txt": "0 0.5 0.5 0.2 0.2\n"})
    r = c.check_yolo(tmp_path, 3)
    assert r["images_without_label"] == ["a"]
    assert r["labels_without_image"] == ["orphan"]
    assert r["empty_labels"] == ["b.txt"]
    assert r["class_out_of_range"] == ["c.txt"]
    assert r["box_out_of_range"] == ["d.txt"]


def test_zero_size_box_and_negative_class(tmp_path):
    make(tmp_path, ["a.jpg"], {"a.txt": "-1 0.5 0.5 0.2 0.2\n0 0.5 0.5 0 0.2\n"})
    r = c.check_yolo(tmp_path, 2)
    assert r["class_out_of_range"] == ["a.txt"]
    assert r["box_out_of_range"] == ["a.txt"]


def test_malformed_rows_reported_not_crash(tmp_path):
    make(tmp_path, ["a.jpg"], {"a.txt": "0 0.5 0.5\nx 0.1 0.1 0.1 0.1\n0 a b c d\n"})
    r = c.check_yolo(tmp_path, 2)
    assert r["malformed_rows"] == ["a.txt"]
    assert r["per_class"] == {}


def test_nested_folders_and_empty_export(tmp_path):
    make(tmp_path, [], {})
    r = c.check_yolo(tmp_path, 1)
    assert r["n_images"] == 0 and r["n_labels"] == 0 and r["per_class"] == {}
    (tmp_path / "images" / "train").mkdir()
    (tmp_path / "images" / "train" / "z.jpeg").write_bytes(b"x")
    r = c.check_yolo(tmp_path, 1)
    assert r["images_without_label"] == ["z"]


def test_cli_prints_report(tmp_path, capsys, monkeypatch):
    make(tmp_path, ["a.jpg"], {"a.txt": "0 0.5 0.5 0.2 0.2\n"})
    monkeypatch.setattr(sys, "argv", ["check_yolo_export.py", str(tmp_path), "1"])
    assert c.main() == 0
    assert "boxes per class id: {0: 1}" in capsys.readouterr().out
