import json
from check_coco_keypoints import check_annotation, check_coco, main

K = 3


def ann(kp, n=None, aid=1):
    if n is None:
        n = sum(1 for v in kp[2::3] if v > 0)
    return {"id": aid, "keypoints": kp, "num_keypoints": n}


GOOD = [10, 20, 2, 0, 0, 0, 5, 6, 1]


def test_good_annotation():
    assert check_annotation(ann(GOOD), K) == []


def test_wrong_length():
    assert "wrong length" in check_annotation(ann(GOOD[:-1], 2), K)[0]


def test_num_keypoints_mismatch():
    p = check_annotation(ann(GOOD, 3), K)
    assert len(p) == 1 and "num_keypoints" in p[0]


def test_bad_v():
    p = check_annotation(ann([1, 1, 3, 0, 0, 0, 0, 0, 0], 1), K)
    assert any("bad v" in x for x in p)


def test_v0_with_coordinates():
    p = check_annotation(ann([0, 0, 0, 4, 0, 0, 0, 0, 0], 0), K)
    assert p == ["1: v=0 with coordinates at point 1"]


def test_custom_allowed_values():
    a = ann([1, 1, 3, 0, 0, 0, 0, 0, 0], 1)
    assert check_annotation(a, K, allowed=(0, 1, 2, 3)) == []


def test_missing_keypoints_list():
    assert "no keypoints" in check_annotation({"id": 7}, K)[0]


def test_all_problems_collected_not_first_only():
    data = {"annotations": [ann(GOOD, 3, 1), ann(GOOD[:-1], 2, 2),
                            ann([0, 0, 0, 4, 0, 0, 0, 0, 0], 0, 3)]}
    n, problems = check_coco(data, K)
    assert n == 3 and len(problems) == 3


def test_empty_annotations_and_bad_file():
    assert check_coco({"annotations": []}, K) == (0, [])
    try:
        check_coco({}, K)
        assert False
    except ValueError:
        pass


def test_cli_exit_codes(tmp_path, capsys):
    f = tmp_path / "a.json"
    f.write_text(json.dumps({"annotations": [ann(GOOD)]}))
    assert main([str(f), "--k", "3"]) == 0
    assert "ok (1 annotations)" in capsys.readouterr().out
    f.write_text(json.dumps({"annotations": [ann(GOOD, 1)]}))
    assert main([str(f), "--k", "3"]) == 1
    f.write_text("{}")
    assert main([str(f), "--k", "3"]) == 2
