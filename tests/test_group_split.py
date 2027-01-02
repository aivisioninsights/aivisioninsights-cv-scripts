import pytest
from group_split import group_key, group_split, shared_keys, main


def make(tmp_path, cams=4, days=2, per=30):
    for c in range(cams):
        for d in range(days):
            for i in range(per):
                (tmp_path / ("cam%d_2026-05-0%d_%06d.jpg" % (c, d + 1, i))).touch()
    return cams * days * per


def test_group_key():
    assert group_key("a/cam2_2026-05-01_000124.jpg") == "cam2_2026-05-01"
    assert group_key("nounderscore.jpg") == "nounderscore"


def test_no_group_in_two_splits_and_nothing_lost(tmp_path):
    total = make(tmp_path)
    s = group_split(tmp_path)
    assert sum(len(v) for v in s.values()) == total
    assert len({p for v in s.values() for p in v}) == total
    assert shared_keys(s) == {}


def test_ratios_roughly_met(tmp_path):
    make(tmp_path, cams=20, days=2, per=10)
    s = group_split(tmp_path, seed=1)
    share = len(s["train"]) / 400
    assert 0.6 <= share <= 0.8
    assert s["val"] and s["test"]


def test_seed_is_deterministic_and_changes_result(tmp_path):
    make(tmp_path, cams=10, days=2, per=5)
    assert group_split(tmp_path, seed=3) == group_split(tmp_path, seed=3)
    assert any(group_split(tmp_path, seed=3) != group_split(tmp_path, seed=n)
               for n in range(4, 12))


def test_empty_folder(tmp_path):
    s = group_split(tmp_path)
    assert s == {"train": [], "val": [], "test": []}
    assert shared_keys(s) == {}


def test_single_group_goes_whole_to_one_split(tmp_path):
    for i in range(5):
        (tmp_path / ("only_clip_%03d.jpg" % i)).touch()
    s = group_split(tmp_path)
    assert sorted(len(v) for v in s.values()) == [0, 0, 5]


def test_shared_keys_detects_leak():
    s = {"train": ["a_1_001.jpg"], "val": ["a_1_002.jpg"], "test": ["b_1_001.jpg"]}
    assert shared_keys(s) == {("train", "val"): {"a_1"}}


def test_shared_keys_disjoint_and_identical():
    assert shared_keys({"train": ["a_1.jpg"], "val": ["b_1.jpg"], "test": []}) == {}
    assert shared_keys({"train": ["a_1.jpg"], "val": ["a_2.jpg"], "test": ["a_3.jpg"]})


def test_pattern_ignores_other_files(tmp_path):
    (tmp_path / "x_1_001.png").touch()
    (tmp_path / "x_1_002.jpg").touch()
    assert sum(len(v) for v in group_split(tmp_path).values()) == 1
    assert sum(len(v) for v in group_split(tmp_path, pattern="*.png").values()) == 1


def test_cli_and_lists(tmp_path, capsys):
    img = tmp_path / "img"
    img.mkdir()
    make(img, cams=3, days=1, per=4)
    out = tmp_path / "out"
    assert main([str(img), "--write-lists", str(out)]) == 0
    assert "shared keys: none" in capsys.readouterr().out
    lines = sum(len((out / (n + ".txt")).read_text().split()) for n in ("train", "val", "test"))
    assert lines == 12


def test_cli_bad_folder(tmp_path):
    assert main([str(tmp_path / "missing")]) == 2
