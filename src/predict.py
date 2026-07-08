"""Generate RF-DETR prediction visualizations for the cacao test set.

Example:
    python src/predict.py \
        --dataset-dir data/cacao-dataset \
        --checkpoint runs/rfdetr_cacao_small/checkpoint_best_total.pth \
        --model-size small \
        --output-dir results/predictions \
        --num-samples 10 \
        --threshold 0.50
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Type

import numpy as np
from PIL import Image
import supervision as sv

from dataset_utils import load_categories, pred_to_category_id, verify_coco_dataset
from utils import ensure_dir, print_section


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
    """Parse prediction arguments."""
    parser = argparse.ArgumentParser(description="Save RF-DETR prediction visualizations.")

    parser.add_argument("--dataset-dir", required=True, help="Path to COCO dataset directory.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint_best_total.pth.")
    parser.add_argument("--model-size", default="small", choices=["nano", "small", "medium", "base", "large"])
    parser.add_argument("--output-dir", default="results/predictions")
    parser.add_argument("--threshold", type=float, default=0.50, help="Detection confidence threshold.")
    parser.add_argument("--num-samples", type=int, default=10, help="Number of test images to visualize.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for repeatable image sampling.")
    parser.add_argument(
        "--prediction-class-mode",
        default="zero_based",
        choices=["zero_based", "coco_id", "auto"],
        help="How to convert RF-DETR class IDs to COCO category IDs.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    print_section("Dataset verification")
    verify_coco_dataset(args.dataset_dir)
    category_ids, category_id_to_name = load_categories(args.dataset_dir, split="train")

    print_section("Loading model")
    RFDETRModel = get_rfdetr_class(args.model_size)
    model = RFDETRModel(pretrain_weights=args.checkpoint)

    test_dir = Path(args.dataset_dir) / "test"
    image_paths = [
        path for path in test_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]

    if not image_paths:
        raise FileNotFoundError(f"No image files found in: {test_dir}")

    sample_count = min(args.num_samples, len(image_paths))
    sampled_paths = random.sample(image_paths, sample_count)
    output_dir = ensure_dir(args.output_dir)

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    print_section("Saving prediction images")
    for image_path in sampled_paths:
        image = Image.open(image_path).convert("RGB")
        image_array = np.array(image)

        detections = model.predict(str(image_path), threshold=args.threshold)

        labels = []
        for class_id, confidence in zip(detections.class_id, detections.confidence):
            category_id = pred_to_category_id(class_id, category_ids, mode=args.prediction_class_mode)
            class_name = category_id_to_name.get(category_id, str(category_id))
            labels.append(f"{class_name} {float(confidence):.2f}")

        annotated_image = box_annotator.annotate(
            scene=image_array.copy(),
            detections=detections,
        )
        annotated_image = label_annotator.annotate(
            scene=annotated_image,
            detections=detections,
            labels=labels,
        )

        output_path = output_dir / image_path.name
        Image.fromarray(annotated_image).save(output_path)
        print(f"Saved: {output_path}")

    print(f"\nPrediction images saved in: {output_dir}")


if __name__ == "__main__":
    main()
