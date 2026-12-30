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

## Needs owner test

| Post slug | Reason |
|---|---|
| find-near-duplicate-images-dataset-clipstral | The post itself says its code was not run by us. |

## Evaluated, not yet turned into scripts

Posts with a Python block that look suitable (standard library or numpy only).
Not yet processed (limit of 2 scripts per run):
remove-speckle-from-sam-3-auto-labeled-masks (needs scikit-image, not yet checked for import here).

Needs owner test (heavy libraries, no pure logic worth pushing): dinov3-linear-probe-vs-fine-tuning-small-dataset
(torch, transformers; post says not run by us), grounding-dino-false-positives-on-empty-images (transformers),
yolo-object-tracking (ultralytics, cv2).

Rejected: anomaly-detection-false-alarms-from-lighting-changes (code blocks only 5-9 lines, below the 10-line bar), cvat-iou-threshold-by-object-size (no code block), yolo-obb-map-dropped-after-upgrade (6-line block).

Note 2026-12-30: guide URLs were confirmed published through the WordPress read API (status publish, same link); a direct page fetch was not possible in that run.
