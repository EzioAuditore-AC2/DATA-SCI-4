"""Train RF-DETR on a Roboflow COCO cacao dataset.

Example:
    python src/train.py \
        --dataset-dir data/cacao-dataset \
        --output-dir runs/rfdetr_cacao_small \
        --model-size small \
        --epochs 50 \
        --batch-size 16 \
        --grad-accum-steps 1 \
        --lr 1e-4 \
        --device cuda
"""

from __future__ import annotations

import argparse
from typing import Type

from dataset_utils import verify_coco_dataset, summarize_coco_dataset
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
    """Parse training arguments."""
    parser = argparse.ArgumentParser(description="Train RF-DETR on a COCO dataset.")

    parser.add_argument("--dataset-dir", required=True, help="Path to COCO dataset directory.")
    parser.add_argument("--output-dir", default="runs/rfdetr_cacao", help="Directory for checkpoints and logs.")
    parser.add_argument("--model-size", default="small", choices=["nano", "small", "medium", "base", "large"])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--eval-interval", type=int, default=5, help="Run validation every N epochs.")
    parser.add_argument("--checkpoint-interval", type=int, default=10, help="Save checkpoint every N epochs.")
    parser.add_argument("--early-stopping", action="store_true", help="Enable early stopping if supported.")
    parser.add_argument("--early-stopping-patience", type=int, default=10)
    parser.add_argument("--log-per-class-metrics", action="store_true", help="Enable detailed class metrics during training.")
    parser.add_argument("--compute-val-loss", action="store_true", help="Compute validation loss if supported.")
    parser.add_argument("--compute-test-loss", action="store_true", help="Compute test loss if supported.")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    print_section("Dataset verification")
    verify_coco_dataset(args.dataset_dir)
    summary = summarize_coco_dataset(args.dataset_dir)
    for split, stats in summary.items():
        print(f"{split}: {stats}")

    print_section("Model setup")
    ensure_dir(args.output_dir)
    RFDETRModel = get_rfdetr_class(args.model_size)
    model = RFDETRModel()

    print(f"Model size: {args.model_size}")
    print(f"Output directory: {args.output_dir}")
    print(f"Device: {args.device}")

    print_section("Training")
    # RF-DETR's high-level training API accepts these common parameters.
    # If the installed RF-DETR version does not support one optional argument,
    # remove that argument from the command.
    train_kwargs = {
        "dataset_dir": args.dataset_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "lr": args.lr,
        "output_dir": args.output_dir,
        "device": args.device,
        "eval_interval": args.eval_interval,
        "checkpoint_interval": args.checkpoint_interval,
        "log_per_class_metrics": args.log_per_class_metrics,
        "compute_val_loss": args.compute_val_loss,
        "compute_test_loss": args.compute_test_loss,
    }

    if args.early_stopping:
        train_kwargs["early_stopping"] = True
        train_kwargs["early_stopping_patience"] = args.early_stopping_patience

    model.train(**train_kwargs)

    print_section("Training complete")
    print(f"Checkpoints saved in: {args.output_dir}")
    print("Use checkpoint_best_total.pth for evaluation and prediction.")


if __name__ == "__main__":
    main()
