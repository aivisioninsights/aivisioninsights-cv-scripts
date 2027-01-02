"""Check the keypoints of a COCO keypoint JSON for common format slips.

Companion script for the guide:
https://aivisioninsights.com/keypoint-annotation/

For every annotation it checks: the keypoints list has 3 * K numbers,
num_keypoints equals the count of points with v > 0, every v is in the allowed
set (default 0, 1, 2), and points with v = 0 have x = 0 and y = 0. Unlike the
guide's assert version it collects all problems and prints them, then exits
with status 1 if there are any. Standard library only.

Usage:
    python check_coco_keypoints.py annotations.json --k 17
"""
import argparse
import json
import sys


def check_annotation(ann, k, allowed=(0, 1, 2)):
    """Return a list of problem strings for one annotation dict."""
    aid = ann.get("id")
    kp = ann.get("keypoints")
    if not isinstance(kp, list):
        return ["%s: no keypoints list" % aid]
    if len(kp) != 3 * k:
        return ["%s: wrong length (%d, expected %d)" % (aid, len(kp), 3 * k)]
    problems = []
    triples = list(zip(kp[0::3], kp[1::3], kp[2::3]))
    n = sum(1 for _, _, v in triples if v > 0)
    if n != ann.get("num_keypoints"):
        problems.append("%s: num_keypoints off (file %r, counted %d)"
                        % (aid, ann.get("num_keypoints"), n))
    for i, (x, y, v) in enumerate(triples):
        if v not in allowed:
            problems.append("%s: bad v %r at point %d" % (aid, v, i))
        elif v == 0 and (x != 0 or y != 0):
            problems.append("%s: v=0 with coordinates at point %d" % (aid, i))
    return problems


def check_coco(data, k, allowed=(0, 1, 2)):
    """Return (number of annotations checked, list of problems)."""
    if "annotations" not in data:
        raise ValueError("not a COCO file: missing 'annotations'")
    problems = []
    for ann in data["annotations"]:
        problems += check_annotation(ann, k, allowed)
    return len(data["annotations"]), problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("json_file")
    ap.add_argument("--k", type=int, default=17, help="points in the skeleton")
    ap.add_argument("--allowed-v", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args(argv)
    with open(a.json_file) as f:
        data = json.load(f)
    try:
        n, problems = check_coco(data, a.k, tuple(a.allowed_v))
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    for p in problems:
        print(p)
    if problems:
        print("%d problem(s) in %d annotations" % (len(problems), n))
        return 1
    print("ok (%d annotations)" % n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
