"""Pre-flight check for a COCO detection JSON before converting it to YOLO.

Companion script for the guide:
https://aivisioninsights.com/coco-to-yolo-annotation-conversion/

Reports category id range and gaps, crowd annotations, zero-size boxes,
annotations without a bbox, images without annotations, and file names that
collide once the extension is dropped. Standard library only.

Usage:
    python coco_preflight_check.py instances_train.json
"""
import argparse
import json
import sys
from collections import Counter


def preflight(coco):
    """Return a dict of findings for a loaded COCO dict."""
    for key in ("images", "annotations", "categories"):
        if key not in coco:
            raise ValueError("not a COCO instances file: missing '%s'" % key)
    cats = sorted(c["id"] for c in coco["categories"])
    anns = coco["annotations"]
    used = {a.get("image_id") for a in anns}
    names = Counter(im["file_name"].rsplit(".", 1)[0] for im in coco["images"])
    return {
        "category_ids": cats,
        "ids_start_at_zero": bool(cats) and cats[0] == 0,
        "ids_have_gaps": bool(cats) and cats != list(range(cats[0], cats[0] + len(cats))),
        "annotations": len(anns),
        "iscrowd": sum(1 for a in anns if a.get("iscrowd")),
        "zero_size_boxes": sum(
            1 for a in anns
            if "bbox" in a and (a["bbox"][2] <= 0 or a["bbox"][3] <= 0)
        ),
        "no_bbox": sum(1 for a in anns if "bbox" not in a),
        "images_without_annotation": sum(
            1 for im in coco["images"] if im["id"] not in used
        ),
        "colliding_names": sorted(n for n, c in names.items() if c > 1),
    }


def format_report(r):
    lines = ["category_id values: %s" % r["category_ids"]]
    if r["ids_start_at_zero"]:
        lines.append("WARNING: ids start at 0 -> negative YOLO class after 'id - 1'")
    if r["ids_have_gaps"]:
        lines.append("NOTE: ids have gaps -> YOLO class IDs will have gaps too")
    lines += [
        "annotations: %d" % r["annotations"],
        "iscrowd=1: %d" % r["iscrowd"],
        "zero or negative size boxes: %d" % r["zero_size_boxes"],
        "no bbox key: %d" % r["no_bbox"],
        "images with no annotation (no .txt file will be written): %d"
        % r["images_without_annotation"],
        "file names that collide once the extension is dropped: %s"
        % r["colliding_names"],
    ]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("coco_json", help="COCO instances JSON file")
    args = ap.parse_args(argv)
    with open(args.coco_json) as f:
        coco = json.load(f)
    try:
        print(format_report(preflight(coco)))
    except ValueError as e:
        print("error:", e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
