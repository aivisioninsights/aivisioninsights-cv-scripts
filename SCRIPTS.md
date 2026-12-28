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

## Needs owner test

| Post slug | Reason |
|---|---|
| find-near-duplicate-images-dataset-clipstral | The post itself says its code was not run by us. |

## Evaluated, not yet turned into scripts

Posts with a Python block that look suitable (standard library or numpy only).
Not yet processed (limit of 2 scripts per run):
fix-ocr-reading-order-multi-column-pdfs,
annotation-vendor-shuts-down (YOLO export check), anomaly-detection-false-alarms-from-lighting-changes.

Needs owner test (heavy libraries, no pure logic worth pushing): dinov3-linear-probe-vs-fine-tuning-small-dataset
(torch, transformers; post says not run by us), grounding-dino-false-positives-on-empty-images (transformers),
yolo-object-tracking (ultralytics, cv2).
