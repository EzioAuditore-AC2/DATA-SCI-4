"""Evaluate a trained RF-DETR checkpoint on the cacao COCO test set.

This script calculates:
- Official COCO mAP@0.5:0.95, mAP@0.5, and mAP@0.75
- Manual precision, recall, and classification accuracy at IoU 0.50
- AP@0.5 per class

Example:
    python src/evaluate.py \
        --dataset-dir data/cacao-dataset \
        --checkpoint runs/rfdetr_cacao_small/checkpoint_best_total.pth \
        --model-size small \
        --output-dir results/metrics \
        --device cuda
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Type

import numpy as np
import pandas as pd
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from dataset_utils import (
    compute_iou,
    load_categories,
    load_ground_truth_by_image,
    pred_to_category_id,
    verify_coco_dataset,
    xyxy_to_coco_bbox,
)
from utils import ensure_dir, print_section, write_json


def get_rfdetr_class(model_size: str) -> Type:
    """Return the RF-DETR model class based on the requested model size."""
    model_size = model_size.lower()

    if model_size == "nano":
        from rfdetr import RFDETRNano
        return RFDETRNano

    if model_size == "small":
        from rfdetr import RFDETRSmall
        return RFDETRSmall

    if model_size == "medium":
        from rfdetr import RFDETRMedium
        return RFDETRMedium

    if model_size == "base":
        from rfdetr import RFDETRBase
        return RFDETRBase

    if model_size == "large":
        from rfdetr import RFDETRLarge
        return RFDETRLarge

    raise ValueError("model-size must be one of: nano, small, medium, base, large")


def parse_args() -> argparse.Namespace:
    """Parse evaluation arguments."""
    parser = argparse.ArgumentParser(description="Evaluate RF-DETR on COCO test set.")

    parser.add_argument("--dataset-dir", required=True, help="Path to COCO dataset directory.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint_best_total.pth.")
    parser.add_argument("--model-size", default="small", choices=["nano", "small", "medium", "base", "large"])
    parser.add_argument("--output-dir", default="results/metrics", help="Where metric outputs are saved.")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--manual-threshold", type=float, default=0.50, help="Confidence threshold for precision/recall.")
    parser.add_argument("--map-threshold", type=float, default=0.001, help="Low threshold for COCO mAP evaluation.")
    parser.add_argument("--iou-threshold", type=float, default=0.50, help="IoU threshold for manual TP/FP/FN.")
    parser.add_argument(
        "--prediction-class-mode",
        default="zero_based",
        choices=["zero_based", "coco_id", "auto"],
        help="How to convert RF-DETR class IDs to COCO category IDs.",
    )

    return parser.parse_args()


def load_model(model_size: str, checkpoint: str):
    """Load RF-DETR model with the trained checkpoint."""
    RFDETRModel = get_rfdetr_class(model_size)
    return RFDETRModel(pretrain_weights=checkpoint)


def get_detection_arrays(detections):
    """Convert a supervision Detections object into NumPy arrays safely."""
    boxes = np.array(detections.xyxy) if detections.xyxy is not None else np.empty((0, 4))
    classes = np.array(detections.class_id) if detections.class_id is not None else np.array([])
    scores = np.array(detections.confidence) if detections.confidence is not None else np.array([])
    return boxes, classes, scores


def compute_manual_metrics(
    model,
    dataset_dir: str,
    category_ids: List[int],
    confidence_threshold: float,
    iou_threshold: float,
    prediction_class_mode: str,
):
    """Compute TP, FP, FN, precision, recall, classification accuracy, and AP@0.5."""
    _, image_id_to_info, gt_by_image = load_ground_truth_by_image(dataset_dir, split="test")
    test_dir = Path(dataset_dir) / "test"

    total_tp = 0
    total_fp = 0
    total_fn = 0
    correct_class_count = 0
    localized_object_count = 0

    prediction_records: List[Dict[str, float]] = []
    gt_count_per_class = {category_id: 0 for category_id in category_ids}

    for image_id, image_info in tqdm(image_id_to_info.items(), desc="Manual evaluation"):
        image_path = test_dir / image_info["file_name"]
        if not image_path.exists():
            continue

        gt_items = gt_by_image.get(int(image_id), [])
        for gt in gt_items:
            category_id = int(gt["category_id"])
            gt_count_per_class[category_id] = gt_count_per_class.get(category_id, 0) + 1

        detections = model.predict(str(image_path), threshold=confidence_threshold)
        pred_boxes, pred_classes, pred_scores = get_detection_arrays(detections)
        pred_category_ids = np.array([
            pred_to_category_id(pred_class, category_ids, mode=prediction_class_mode)
            for pred_class in pred_classes
        ])

        sorted_indices = np.argsort(-pred_scores) if len(pred_scores) > 0 else []
        used_gt_for_detection = set()
        used_gt_for_classification = set()

        for pred_idx in sorted_indices:
            pred_box = pred_boxes[pred_idx]
            pred_category_id = int(pred_category_ids[pred_idx])
            pred_score = float(pred_scores[pred_idx])

            best_iou_same_class = 0.0
            best_gt_same_class_idx = -1

            # A prediction is a true positive only if class matches and IoU is high enough.
            for gt_idx, gt in enumerate(gt_items):
                if gt_idx in used_gt_for_detection:
                    continue
                if int(gt["category_id"]) != pred_category_id:
                    continue

                iou = compute_iou(pred_box, gt["bbox"])
                if iou > best_iou_same_class:
                    best_iou_same_class = iou
                    best_gt_same_class_idx = gt_idx

            if best_iou_same_class >= iou_threshold and best_gt_same_class_idx != -1:
                total_tp += 1
                used_gt_for_detection.add(best_gt_same_class_idx)
                prediction_records.append({
                    "category_id": pred_category_id,
                    "score": pred_score,
                    "tp": 1,
                })
            else:
                total_fp += 1
                prediction_records.append({
                    "category_id": pred_category_id,
                    "score": pred_score,
                    "tp": 0,
                })

            # Classification accuracy is measured only on localized objects.
            best_iou_any_class = 0.0
            best_gt_any_class_idx = -1
            for gt_idx, gt in enumerate(gt_items):
                if gt_idx in used_gt_for_classification:
                    continue

                iou = compute_iou(pred_box, gt["bbox"])
                if iou > best_iou_any_class:
                    best_iou_any_class = iou
                    best_gt_any_class_idx = gt_idx

            if best_iou_any_class >= iou_threshold and best_gt_any_class_idx != -1:
                localized_object_count += 1
                used_gt_for_classification.add(best_gt_any_class_idx)
                true_category_id = int(gt_items[best_gt_any_class_idx]["category_id"])
                if pred_category_id == true_category_id:
                    correct_class_count += 1

        total_fn += len(gt_items) - len(used_gt_for_detection)

    precision = total_tp / (total_tp + total_fp + 1e-9)
    recall = total_tp / (total_tp + total_fn + 1e-9)
    classification_accuracy = correct_class_count / (localized_object_count + 1e-9)

    ap_results = compute_ap_per_class(prediction_records, gt_count_per_class, category_ids)
    manual_map_50 = float(np.mean(list(ap_results.values()))) if ap_results else 0.0

    manual_results = {
        "true_positive": total_tp,
        "false_positive": total_fp,
        "false_negative": total_fn,
        "precision": precision,
        "recall": recall,
        "classification_accuracy": classification_accuracy,
        "manual_map_50": manual_map_50,
    }

    return manual_results, ap_results


def compute_ap_per_class(prediction_records, gt_count_per_class, category_ids):
    """Compute AP@0.5 per class using an 101-point interpolation approximation."""
    ap_results: Dict[int, float] = {}

    for category_id in category_ids:
        class_predictions = [
            record for record in prediction_records
            if int(record["category_id"]) == int(category_id)
        ]
        class_predictions = sorted(class_predictions, key=lambda record: record["score"], reverse=True)

        total_gt = gt_count_per_class.get(category_id, 0)
        if total_gt == 0:
            ap_results[int(category_id)] = 0.0
            continue

        tp_list = np.array([record["tp"] for record in class_predictions], dtype=float)
        fp_list = 1.0 - tp_list

        cumulative_tp = np.cumsum(tp_list)
        cumulative_fp = np.cumsum(fp_list)

        recalls = cumulative_tp / (total_gt + 1e-9)
        precisions = cumulative_tp / (cumulative_tp + cumulative_fp + 1e-9)

        ap = 0.0
        for threshold in np.linspace(0, 1, 101):
            precision_at_recall = precisions[recalls >= threshold]
            if len(precision_at_recall) > 0:
                ap += float(precision_at_recall.max()) / 101.0

        ap_results[int(category_id)] = ap

    return ap_results


def compute_coco_metrics(
    model,
    dataset_dir: str,
    category_ids: List[int],
    output_dir: str,
    map_threshold: float,
    prediction_class_mode: str,
):
    """Run official COCO evaluation with pycocotools."""
    test_dir = Path(dataset_dir) / "test"
    annotation_path = test_dir / "_annotations.coco.json"
    coco_gt = COCO(str(annotation_path))

    _, image_id_to_info, _ = load_ground_truth_by_image(dataset_dir, split="test")

    coco_predictions = []
    for image_id, image_info in tqdm(image_id_to_info.items(), desc="COCO evaluation"):
        image_path = test_dir / image_info["file_name"]
        if not image_path.exists():
            continue

        detections = model.predict(str(image_path), threshold=map_threshold)
        pred_boxes, pred_classes, pred_scores = get_detection_arrays(detections)

        for box, pred_class, score in zip(pred_boxes, pred_classes, pred_scores):
            category_id = pred_to_category_id(pred_class, category_ids, mode=prediction_class_mode)
            x, y, width, height = xyxy_to_coco_bbox(box)

            if width <= 0 or height <= 0:
                continue

            coco_predictions.append({
                "image_id": int(image_id),
                "category_id": int(category_id),
                "bbox": [float(x), float(y), float(width), float(height)],
                "score": float(score),
            })

    predictions_path = Path(output_dir) / "coco_predictions.json"
    write_json(coco_predictions, predictions_path)

    if len(coco_predictions) == 0:
        return {
            "official_map_50_95": 0.0,
            "official_map_50": 0.0,
            "official_map_75": 0.0,
            "prediction_count": 0,
        }

    coco_dt = coco_gt.loadRes(str(predictions_path))
    coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    return {
        "official_map_50_95": float(coco_eval.stats[0]),
        "official_map_50": float(coco_eval.stats[1]),
        "official_map_75": float(coco_eval.stats[2]),
        "prediction_count": len(coco_predictions),
    }


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)

    print_section("Dataset verification")
    verify_coco_dataset(args.dataset_dir)
    category_ids, category_id_to_name = load_categories(args.dataset_dir, split="train")
    print("Classes:")
    for category_id in category_ids:
        print(f"  {category_id}: {category_id_to_name[category_id]}")

    print_section("Loading model")
    model = load_model(args.model_size, args.checkpoint)

    print_section("Manual metrics")
    manual_results, ap_results = compute_manual_metrics(
        model=model,
        dataset_dir=args.dataset_dir,
        category_ids=category_ids,
        confidence_threshold=args.manual_threshold,
        iou_threshold=args.iou_threshold,
        prediction_class_mode=args.prediction_class_mode,
    )

    print_section("Official COCO metrics")
    coco_results = compute_coco_metrics(
        model=model,
        dataset_dir=args.dataset_dir,
        category_ids=category_ids,
        output_dir=str(output_dir),
        map_threshold=args.map_threshold,
        prediction_class_mode=args.prediction_class_mode,
    )

    final_metrics = {
        **manual_results,
        **coco_results,
        "manual_confidence_threshold": args.manual_threshold,
        "iou_threshold": args.iou_threshold,
    }

    final_metrics_df = pd.DataFrame({
        "metric": list(final_metrics.keys()),
        "value": list(final_metrics.values()),
    })
    final_metrics_path = output_dir / "final_metrics.csv"
    final_metrics_df.to_csv(final_metrics_path, index=False)

    ap_per_class_df = pd.DataFrame({
        "category_id": list(ap_results.keys()),
        "class_name": [category_id_to_name.get(category_id, str(category_id)) for category_id in ap_results.keys()],
        "ap_50": list(ap_results.values()),
    })
    ap_per_class_path = output_dir / "ap_per_class.csv"
    ap_per_class_df.to_csv(ap_per_class_path, index=False)

    print_section("Saved outputs")
    print(final_metrics_path)
    print(ap_per_class_path)
    print(output_dir / "coco_predictions.json")
    print("\nFinal metrics:")
    print(final_metrics_df)


if __name__ == "__main__":
    main()
