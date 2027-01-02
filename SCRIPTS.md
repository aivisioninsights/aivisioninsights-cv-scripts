# Script index

Every script comes from a published guide on https://aivisioninsights.com.
Status values: `tested` (unit tests pass), `needs owner test` (code needs
libraries or data we cannot run in the test sandbox), `rejected` (not suitable,
with the reason).

| Post slug | Script | Date added | Status |
|---|---|---|---|
| find-missing-labels-in-a-yolo-dataset | find_missing_labels.py | 2026-12-24 | tested (helper logic; the YOLO inference step needs `ultralytics` and is not covered by tests) |
| how-to-measure-inter-annotator-agreement-for-bounding-boxes | annotator_agreement.py | 2026-12-24 | tested |
| reduce-keypoint-jitter-video-pose-estimation | one_euro_filter.py | 2026-12-27 | tested (synthetic signals only) |
| how-to-review-auto-labels-without-confidence-scores | review_auto_labels.py | 2026-12-27 | tested |
| check-lerobot-annotate-subtask-labels | subtask_span_check.py | 2026-12-28 | tested (synthetic spans; the post's code raised ZeroDivisionError on empty gold, fixed here) |
| convert-depth-anything-v2-output-to-meters | depth_to_meters.py | 2026-12-28 | tested (synthetic maps only; no real model output) |
| fix-ocr-reading-order-multi-column-pdfs | reading_order_score.py | 2026-12-30 | tested (synthetic boxes; the post's PaddleOCR-VL snippet needs `paddleocr` and is not included) |
| annotation-vendor-shuts-down | check_yolo_export.py | 2026-12-30 | tested (synthetic folders; post code crashed on malformed rows, fixed here) |
| remove-speckle-from-sam-3-auto-labeled-masks | remove_mask_speckle.py | 2026-12-31 | tested (synthetic masks only, not real SAM 3 output; needs `scikit-image`; added a 2D-input check) |
| data-annotation-quality-checklist | annotation_quality_demo.py | 2026-12-31 | tested (synthetic data; output identical to the post's code at seed 42; kappa written in numpy and cross-checked against scikit-learn in tests) |
| coco-to-yolo-annotation-conversion | coco_preflight_check.py | 2027-01-01 | tested (synthetic COCO dicts; the post's code crashed on an empty categories list and on a JSON without images/annotations/categories, fixed here; the post's second block, a YOLO label verifier, is covered by check_yolo_export.py and not added again) |
| train-val-test-split-for-object-detection | group_split.py | 2027-01-02 | tested (dummy file names only; added `--pattern`, `--write-lists` and a folder check; the guide's 1,716-file result is not reproduced) |
| keypoint-annotation | check_coco_keypoints.py | 2027-01-02 | tested (synthetic annotations; the post's assert version stops at the first problem, this script lists all of them) |

## Needs owner test

| Post slug | Reason |
|---|---|
| find-near-duplicate-images-dataset-clipstral | The post itself says its code was not run by us. |

## Evaluated, not yet turned into scripts

Posts with a Python block that look suitable (standard library or numpy only).
Not yet processed (limit of 2 scripts per run):
(none pending)

Needs owner test (heavy libraries, no pure logic worth pushing): dinov3-linear-probe-vs-fine-tuning-small-dataset
(torch, transformers; post says not run by us), grounding-dino-false-positives-on-empty-images (transformers),
yolo-object-tracking (ultralytics, cv2).

Rejected 2027-01-02: class-imbalance-in-object-detection (8-line block), how-to-write-class-descriptions-for-auto-labeling (only an iou helper plus comments, the scoring function is not in the post), bounding-box-vs-polygon-for-crack-annotation (text template, not Python), how-to-label-occluded-objects-for-object-detection (8-line Python block, rest is a text template), how-many-images-to-train-yolo and cvat-openh264-video-auto-annotation (short shell blocks), label-studio-project-setup-with-coding-agent (non-Python blocks).

Needs owner test (added 2027-01-02, ultralytics only, no pure logic): yolo-map-explained, small-object-detection-yolo-tiling, yolo-confidence-threshold, sam-3-auto-labeling, google-cloud-object-enrichments-for-pre-labeling, opencv-5-migration. Not yet checked in detail: older posts data-annotation-*, yolo26-vs-yolo11, yolo26-depth-calibration-for-your-camera (5-line block).

Rejected (no code block, checked 2027-01-01): how-many-honeypot-frames-per-job-in-cvat, wearable-sensor-data-labeling-guidelines, annotator-qualification-test-for-bounding-boxes, incomplete-validation-labels-in-object-detection, annotation-pilot-batch-for-object-detection, oriented-bounding-boxes-from-sam-masks; ignore-regions-in-object-detection-annotation (only a text rule, not Python).

Rejected: anomaly-detection-false-alarms-from-lighting-changes (code blocks only 5-9 lines, below the 10-line bar), cvat-iou-threshold-by-object-size (no code block), yolo-obb-map-dropped-after-upgrade (6-line block).

Note 2026-12-31: direct page fetch was again not possible (permission unanswered); guide status checked via the WordPress read API (status publish, same link).

Note 2026-12-30: guide URLs were confirmed published through the WordPress read API (status publish, same link); a direct page fetch was not possible in that run.

Note 2027-01-01: direct page fetch failed again (permission unanswered); guide status checked via the WordPress read API (status publish, same link).

Note 2027-01-02: direct page fetch failed again (permission unanswered); guide status checked via the WordPress read API (status publish, same link).
