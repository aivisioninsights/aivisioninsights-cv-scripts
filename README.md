# AI Vision Insights: CV scripts

Small Python scripts for computer vision and data annotation checks. Each one
comes from a guide on [aivisioninsights.com](https://aivisioninsights.com), where
the method is explained step by step.

| Script | What it does | Guide |
|---|---|---|
| `find_missing_labels.py` | Lists confident model predictions that have no label nearby, so you can review possible missing labels in a YOLO dataset. | [Find Missing Labels in a YOLO Dataset](https://aivisioninsights.com/find-missing-labels-in-a-yolo-dataset/) |
| `annotator_agreement.py` | Compares two annotators' YOLO label folders: matched boxes, boxes only one person drew, mean IoU. | [How to Measure Inter-Annotator Agreement for Bounding Boxes](https://aivisioninsights.com/how-to-measure-inter-annotator-agreement-for-bounding-boxes/) |
| `one_euro_filter.py` | Smooths one keypoint coordinate over time with a One Euro filter and prints a jitter score before and after. | [Reduce Keypoint Jitter in Video Pose Estimation](https://aivisioninsights.com/reduce-keypoint-jitter-video-pose-estimation/) |
| `review_auto_labels.py` | Flags YOLO label files that are empty, crowded, have tiny boxes or duplicate boxes, so you know which to review first. | [How to Review Auto Labels Without Confidence Scores](https://aivisioninsights.com/how-to-review-auto-labels-without-confidence-scores/) |
| `subtask_span_check.py` | Scores predicted subtask time spans against human spans with temporal IoU, and prints the margin of error for an audit sample size. | [How to Check lerobot-annotate Subtask Labels Before Training](https://aivisioninsights.com/check-lerobot-annotate-subtask-labels/) |
| `depth_to_meters.py` | Fits scale and shift from a few measured distances and converts a relative depth map (e.g. Depth Anything V2 raw output) to meters. | [Convert Depth Anything V2 Output to Meters: A Practical Fit](https://aivisioninsights.com/convert-depth-anything-v2-output-to-meters/) |
| `reading_order_score.py` | Scores OCR reading order with a normalized edit distance and orders text boxes with a recursive XY-cut so columns are read one after the other. | [Fix OCR Reading Order on Multi-Column PDFs: A Practical Guide](https://aivisioninsights.com/fix-ocr-reading-order-multi-column-pdfs/) |
| `check_yolo_export.py` | Checks a YOLO export folder: images without labels, labels without images, empty files, bad class ids, boxes outside 0-1, malformed rows, boxes per class. | [Annotation Vendor Shuts Down? A 7-Day Data Rescue Plan](https://aivisioninsights.com/annotation-vendor-shuts-down/) |
| `remove_mask_speckle.py` | Removes small foreground islands and fills small interior holes in a binary mask (.npy), and prints how many islands were removed. | [Remove Speckle From SAM 3 Auto-Labeled Masks: A 5-Step Fix](https://aivisioninsights.com/remove-speckle-from-sam-3-auto-labeled-masks/) |
| `annotation_quality_demo.py` | Worked example on synthetic data: box IoU (small vs large boxes), raw agreement, Cohen's kappa and precision/recall against gold labels. | [Data Annotation Quality Checklist for Computer Vision](https://aivisioninsights.com/data-annotation-quality-checklist/) |
| `coco_preflight_check.py` | Pre-flight check of a COCO instances JSON before YOLO conversion: category id start and gaps, crowd boxes, zero-size boxes, missing bbox, images without annotations, file-name collisions. | [COCO to YOLO Annotation Conversion: Fix Class IDs and Box Format](https://aivisioninsights.com/coco-to-yolo-annotation-conversion/) |
| `group_split.py` | Splits an image folder into train/val/test so every group (clip or camera-day, taken from the file name) stays whole in one split, then checks that no group key appears in two splits. | [Train Val Test Split for Object Detection Without Leakage](https://aivisioninsights.com/train-val-test-split-for-object-detection/) |
| `check_coco_keypoints.py` | Checks a COCO keypoints JSON: list length 3*K, num_keypoints, allowed visibility values, coordinates on v=0 points; prints all problems. | [Keypoint Annotation: Skeleton, Visibility and Cost](https://aivisioninsights.com/keypoint-annotation/) |

## Install

```bash
pip install -r requirements.txt
```

`ultralytics` is only needed for `find_missing_labels.py`; `scikit-image` only for `remove_mask_speckle.py`.

## Usage

```bash
# 1. Possible missing labels (use a model that did NOT train on these images)
python find_missing_labels.py --weights best.pt \
    --images dataset/images/val --labels dataset/labels/val

# 2. Agreement between two annotators (YOLO txt folders, same file names)
python annotator_agreement.py --a labels_a --b labels_b --floor 0.5

# 3. Smooth one keypoint coordinate (one value per row)
python one_euro_filter.py --input x_values.csv --fps 30 --min-cutoff 1.0 --beta 0.01

# 4. Flag odd YOLO label files from an auto-labeler
python review_auto_labels.py labels_dir

# 5. Score subtask time spans (JSON with gold/pred spans per episode)
python subtask_span_check.py spans.json --thr 0.75
python subtask_span_check.py --margin-n 50 --margin-p 0.6

# 6. Convert a raw relative depth map (.npy) to meters from measured points
python depth_to_meters.py raw_depth.npy out_meters.npy --point 120 340 2.1 --point 400 90 4.8

# 7. Score OCR reading order on a synthetic two-column page, or your own boxes JSON
python reading_order_score.py --demo

# 8. Check a YOLO export (images/ + labels/) with 5 classes
python check_yolo_export.py path/to/export 5

# 9. Remove speckle from a binary mask saved as .npy
python remove_mask_speckle.py mask.npy cleaned.npy --min-area 100

# 10. Reproduce the guide's synthetic IoU and kappa example
python annotation_quality_demo.py --seed 42

# 11. Group-aware train/val/test split (groups from file names like cam2_2026-05-01_000124.jpg)
python group_split.py images/ --ratios 0.70 0.15 0.15 --seed 0 --write-lists splits_out/

# 12. Check a COCO keypoints JSON (17-point skeleton)
python check_coco_keypoints.py annotations.json --k 17
```

## What is tested

The helper logic (box conversion, IoU, matching, suspect detection, folder
comparison, One Euro filtering, label-file flag rules, temporal IoU and margin of error, depth scale/shift fitting) has unit tests on
synthetic data: `python -m pytest`. The One Euro tests check that noise on a
still signal drops and that a higher `beta` follows a jump sooner; they do not
use real pose-model output. The depth tests use synthetic inverse-depth maps, not real Depth Anything output, and the subtask tests use the guide's simulated spans, not real lerobot-annotate output.
The reading-order tests use a synthetic two-column page (plain top-edge sort scores 0.5, XY-cut 0.0), not real OCR output. The export-check tests use small synthetic folders with planted problems. The PaddleOCR-VL code in the OCR guide is not part of this repo and is untested here.
The speckle tests use small synthetic masks (islands, holes, border notch, connectivity, idempotence), not real SAM 3 output, and the post's "1,188 to 87 pieces" figure is not reproduced here. The quality-demo tests check IoU/kappa/precision-recall edge cases and that seed 42 prints the same numbers as the guide; the data is synthetic, not a benchmark.
The split tests use empty dummy .jpg files with synthetic names (no leaked keys, seed determinism, empty folder, one-group folder); they do not reproduce the guide's 1,716-file example. The keypoint-check tests use tiny synthetic annotations with planted slips. The model inference step in `find_missing_labels.py` calls `ultralytics` and is
not covered by the tests, so run it on a small folder first.

## Notes

- A suspect box is a hint, not proof. Open the image and decide.
- Disagreement between annotators usually points to a gap in the labeling
  guideline, not to a weak annotator.

## License

MIT, see `LICENSE`.
