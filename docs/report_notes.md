# Report notes

Use the outputs from this repository to complete the final PDF report.

## Sections

1. Introduction and Objectives
2. Dataset Description and Preprocessing
3. RF-DETR Model Details
4. Training and Optimization
5. Evaluation Results
6. Discussion of Results, Error Analysis, and Limitations
7. Future Work and References

## Required outputs from code

- `final_metrics.csv`
- `ap_per_class.csv`
- `coco_predictions.json`
- Prediction images from `results/predictions/`

## Suggested model description

RF-DETR is a transformer-based object detection model. The training process uses a DETR-style detection pipeline where objects are predicted as a set of class and bounding-box outputs. The final model checkpoint is evaluated using COCO metrics and test image visualizations.
