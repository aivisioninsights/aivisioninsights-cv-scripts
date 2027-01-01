import json
import pytest
from coco_preflight_check import preflight, format_report, main


def coco(cats, anns, images):
    return {"categories": [{"id": c} for c in cats], "annotations": anns,
            "images": images}


IM = [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}]


def test_clean_file():
    r = preflight(coco([1, 2, 3], [{"image_id": 1, "bbox": [0, 0, 5, 5]},
                                   {"image_id": 2, "bbox": [1, 1, 2, 2]}], IM))
    assert not r["ids_start_at_zero"] and not r["ids_have_gaps"]
    assert r["iscrowd"] == 0 and r["zero_size_boxes"] == 0
    assert r["images_without_annotation"] == 0 and r["colliding_names"] == []


def test_ids_zero_and_gaps():
    assert preflight(coco([0, 1], [], IM))["ids_start_at_zero"]
    assert preflight(coco([1, 5, 9], [], IM))["ids_have_gaps"]


def test_counts():
    anns = [{"image_id": 1, "bbox": [0, 0, 0, 5], "iscrowd": 1},
            {"image_id": 1, "bbox": [0, 0, 5, -1]},
            {"image_id": 1}]
    r = preflight(coco([1], anns, IM))
    assert r["iscrowd"] == 1 and r["zero_size_boxes"] == 2 and r["no_bbox"] == 1
    assert r["images_without_annotation"] == 1


def test_empty_everything_does_not_crash():
    r = preflight(coco([], [], []))
    assert r["annotations"] == 0 and not r["ids_start_at_zero"]
    assert "annotations: 0" in format_report(r)


def test_name_collision():
    im = [{"id": 1, "file_name": "f.jpg"}, {"id": 2, "file_name": "f.png"}]
    assert preflight(coco([1], [], im))["colliding_names"] == ["f"]


def test_not_coco_raises():
    with pytest.raises(ValueError):
        preflight({"images": []})


def test_cli(tmp_path, capsys):
    p = tmp_path / "c.json"
    p.write_text(json.dumps(coco([0], [], IM)))
    assert main([str(p)]) == 0
    assert "WARNING" in capsys.readouterr().out
    p.write_text("{}")
    assert main([str(p)]) == 1
