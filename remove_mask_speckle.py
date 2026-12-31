"""Remove speckle from an auto-labeled binary mask.

Companion script for the guide:
https://aivisioninsights.com/remove-speckle-from-sam-3-auto-labeled-masks/

Drops foreground islands smaller than --min-area pixels, then fills holes
(background pieces that do not touch the image border) smaller than
--min-area pixels. It works on any 2D binary mask saved as a .npy file.
It does not fix wrong classes and cannot tell a real small object from speckle,
so review the removed islands for small classes.

Usage:
    python remove_mask_speckle.py mask.npy cleaned.npy --min-area 100
"""
import argparse

import numpy as np


def clean_mask(mask, min_area=100, connectivity=1):
    """Drop islands smaller than min_area, then fill holes smaller than min_area.

    Returns (cleaned_bool_mask, stats dict).
    """
    from skimage import measure  # imported here so --help works without it

    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask must be 2D, got shape %r" % (mask.shape,))
    mask = mask.astype(bool)
    # 1) remove small foreground islands
    lab = measure.label(mask, connectivity=connectivity)
    areas = np.bincount(lab.ravel())
    keep = areas >= min_area
    keep[0] = False  # label 0 is background
    out = keep[lab]
    # 2) fill small holes (background pieces that do not touch the image border)
    inv = measure.label(~out, connectivity=connectivity)
    border = set(np.unique(np.concatenate([inv[0], inv[-1], inv[:, 0], inv[:, -1]])))
    hole_areas = np.bincount(inv.ravel())
    fill = hole_areas < min_area
    fill[0] = False
    for b in border:
        fill[b] = False
    out = out | fill[inv]
    stats = dict(
        islands_before=int((areas[1:] > 0).sum()),
        islands_removed=int((areas[1:] < min_area).sum()),
        islands_after=int(measure.label(out, connectivity=connectivity).max()),
    )
    return out, stats


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("input", help="2D mask as .npy (any nonzero value = foreground)")
    p.add_argument("output", help="where to write the cleaned bool mask (.npy)")
    p.add_argument("--min-area", type=int, default=100, help="pixels (default 100)")
    p.add_argument("--connectivity", type=int, choices=(1, 2), default=1)
    args = p.parse_args(argv)
    cleaned, stats = clean_mask(np.load(args.input), args.min_area, args.connectivity)
    np.save(args.output, cleaned)
    print(stats)


if __name__ == "__main__":
    main()
