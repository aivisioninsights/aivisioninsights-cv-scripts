# Script index

Every script comes from a published guide on https://aivisioninsights.com.
Status values: `tested` (unit tests pass), `needs owner test` (code needs
libraries or data we cannot run in the test sandbox), `rejected` (not suitable,
with the reason).

| Post slug | Script | Date added | Status |
|---|---|---|---|
| find-missing-labels-in-a-yolo-dataset | find_missing_labels.py | 2026-12-24 | tested (helper logic; the YOLO inference step needs `ultralytics` and is not covered by tests) |
| how-to-measure-inter-annotator-agreement-for-bounding-boxes | annotator_agreement.py | 2026-12-24 | tested |

## Needs owner test

| Post slug | Reason |
|---|---|
| find-near-duplicate-images-dataset-clipstral | The post itself says its code was not run by us. |
