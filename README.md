# AI Vision Insights: CV scripts

Small Python scripts for computer vision and data annotation checks. Each one
comes from a guide on [aivisioninsights.com](https://aivisioninsights.com), where
the method is explained step by step.

| Script | What it does | Guide |
|---|---|---|
| `find_missing_labels.py` | Lists confident model predictions that have no label nearby, so you can review possible missing labels in a YOLO dataset. | [Find Missing Labels in a YOLO Dataset](https://aivisioninsights.com/find-missing-labels-in-a-yolo-dataset/) |
| `annotator_agreement.py` | Compares two annotators' YOLO label folders: matched boxes, boxes only one person drew, mean IoU. | [How to Measure Inter-Annotator Agreement for Bounding Boxes](https://aivisioninsights.com/how-to-measure-inter-annotator-agreement-for-bounding-boxes/) |

## Install

```bash
pip install -r requirements.txt
```

`ultralytics` is only needed for `find_missing_labels.py`.

## Usage

```bash
# 1. Possible missing labels (use a model that did NOT train on these images)
python find_missing_labels.py --weights best.pt \
    --images dataset/images/val --labels dataset/labels/val

# 2. Agreement between two annotators (YOLO txt folders, same file names)
python annotator_agreement.py --a labels_a --b labels_b --floor 0.5
```

## What is tested

The helper logic (box conversion, IoU, matching, suspect detection, folder
comparison) has unit tests: `python -m pytest`.
The model inference step in `find_missing_labels.py` calls `ultralytics` and is
not covered by the tests, so run it on a small folder first.

## Notes

- A suspect box is a hint, not proof. Open the image and decide.
- Disagreement between annotators usually points to a gap in the labeling
  guideline, not to a weak annotator.

## License

MIT, see `LICENSE`.
