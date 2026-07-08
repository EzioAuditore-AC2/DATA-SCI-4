"""Dataset and evaluation helper functions for COCO-format object detection data."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from utils import read_json, ensure_dir


def verify_coco_dataset(dataset_dir: str | Path) -> None:
    """Verify that the dataset follows the expected Roboflow COCO structure.

    Expected structure:
        dataset_dir/train/_annotations.coco.json
        dataset_dir/valid/_annotations.coco.json
        dataset_dir/test/_annotations.coco.json
    """
    dataset_dir = Path(dataset_dir)
    required_splits = ["train", "valid", "test"]

    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_dir}")

    for split in required_splits:
        split_dir = dataset_dir / split
        annotation_path = split_dir / "_annotations.coco.json"

        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")

        if not annotation_path.exists():
            raise FileNotFoundError(f"Missing COCO annotation file: {annotation_path}")


def summarize_coco_dataset(dataset_dir: str | Path) -> Dict[str, Dict[str, int]]:
    """Return image and annotation counts for train, valid, and test splits."""
    dataset_dir = Path(dataset_dir)
    summary: Dict[str, Dict[str, int]] = {}

    for split in ["train", "valid", "test"]:
        split_dir = dataset_dir / split
        annotation_path = split_dir / "_annotations.coco.json"
        coco = read_json(annotation_path)

        image_files = [
            file for file in split_dir.iterdir()
            if file.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ]

        summary[split] = {
            "image_files": len(image_files),
            "coco_images": len(coco.get("images", [])),
            "annotations": len(coco.get("annotations", [])),
            "classes": len(coco.get("categories", [])),
        }

    return summary


def load_categories(dataset_dir: str | Path, split: str = "train") -> Tuple[List[int], Dict[int, str]]:
    """Load category IDs and names from the COCO annotation file."""
    annotation_path = Path(dataset_dir) / split / "_annotations.coco.json"
    coco = read_json(annotation_path)

    categories = sorted(coco["categories"], key=lambda item: item["id"])
    category_ids = [int(category["id"]) for category in categories]
    category_id_to_name = {
        int(category["id"]): category["name"] for category in categories
    }

    return category_ids, category_id_to_name


def pred_to_category_id(pred_class_id: int, category_ids: List[int], mode: str = "zero_based") -> int:
    """Map RF-DETR prediction class ID to COCO category ID.

    Some libraries return class IDs as zero-based indices, while COCO annotations may
    use category IDs that start at 1. This function keeps evaluation flexible.

    Args:
        pred_class_id: Class ID returned by the model.
        category_ids: Ordered COCO category IDs.
        mode: "zero_based", "coco_id", or "auto".

    Returns:
        A COCO category ID.
    """
    pred_class_id = int(pred_class_id)

    if mode == "coco_id":
        return pred_class_id

    if mode == "zero_based":
        if 0 <= pred_class_id < len(category_ids):
            return int(category_ids[pred_class_id])
        return pred_class_id

    if mode == "auto":
        # Prefer zero-based mapping because RF-DETR commonly returns zero-based IDs.
        if 0 <= pred_class_id < len(category_ids):
            return int(category_ids[pred_class_id])
        if pred_class_id in category_ids:
            return pred_class_id
        return pred_class_id

    raise ValueError("mode must be one of: zero_based, coco_id, auto")


def coco_bbox_to_xyxy(bbox: List[float]) -> List[float]:
    """Convert COCO bbox format [x, y, width, height] to [x1, y1, x2, y2]."""
    x, y, width, height = bbox
    return [x, y, x + width, y + height]


def xyxy_to_coco_bbox(box: List[float] | np.ndarray) -> List[float]:
    """Convert [x1, y1, x2, y2] box format to COCO [x, y, width, height]."""
    x1, y1, x2, y2 = [float(value) for value in box]
    return [x1, y1, x2 - x1, y2 - y1]


def compute_iou(box1: List[float] | np.ndarray, box2: List[float] | np.ndarray) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))

    intersection_width = max(0.0, x2 - x1)
    intersection_height = max(0.0, y2 - y1)
    intersection = intersection_width * intersection_height

    box1_area = max(0.0, float(box1[2]) - float(box1[0])) * max(0.0, float(box1[3]) - float(box1[1]))
    box2_area = max(0.0, float(box2[2]) - float(box2[0])) * max(0.0, float(box2[3]) - float(box2[1]))

    union = box1_area + box2_area - intersection
    if union <= 0:
        return 0.0

    return float(intersection / union)


def load_ground_truth_by_image(dataset_dir: str | Path, split: str = "test"):
    """Load COCO ground-truth boxes and classes indexed by image ID."""
    split_dir = Path(dataset_dir) / split
    annotation_path = split_dir / "_annotations.coco.json"
    coco = read_json(annotation_path)

    image_id_to_info = {int(image["id"]): image for image in coco["images"]}
    gt_by_image: Dict[int, List[Dict[str, object]]] = {}

    for annotation in coco["annotations"]:
        image_id = int(annotation["image_id"])
        gt_by_image.setdefault(image_id, []).append({
            "bbox": coco_bbox_to_xyxy(annotation["bbox"]),
            "category_id": int(annotation["category_id"]),
        })

    return coco, image_id_to_info, gt_by_image


def save_ground_truth_preview(
    dataset_dir: str | Path,
    output_path: str | Path,
    split: str = "train",
    image_index: int = 0,
) -> Path:
    """Save a single ground-truth preview image with bounding boxes.

    This is useful for final-report screenshots under dataset preprocessing.
    """
    dataset_dir = Path(dataset_dir)
    split_dir = dataset_dir / split
    annotation_path = split_dir / "_annotations.coco.json"
    coco = read_json(annotation_path)
    _, category_id_to_name = load_categories(dataset_dir, split="train")

    image_id_to_info = {int(image["id"]): image for image in coco["images"]}
    annotations_by_image: Dict[int, List[dict]] = {}

    for annotation in coco["annotations"]:
        image_id = int(annotation["image_id"])
        annotations_by_image.setdefault(image_id, []).append(annotation)

    image_ids = list(annotations_by_image.keys())
    if not image_ids:
        raise ValueError(f"No annotated images found in split: {split}")

    selected_image_id = image_ids[min(image_index, len(image_ids) - 1)]
    image_info = image_id_to_info[selected_image_id]
    image_path = split_dir / image_info["file_name"]

    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    for annotation in annotations_by_image[selected_image_id]:
        x, y, width, height = annotation["bbox"]
        category_id = int(annotation["category_id"])
        label = category_id_to_name.get(category_id, str(category_id))

        x2 = x + width
        y2 = y + height
        draw.rectangle([x, y, x2, y2], outline="red", width=3)
        draw.text((x, max(0, y - 14)), label, fill="red")

    output_path = Path(output_path)
    ensure_dir(output_path.parent)
    image.save(output_path)
    return output_path
