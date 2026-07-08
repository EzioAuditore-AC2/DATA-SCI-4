"""Download a Roboflow cacao dataset in COCO format.

Usage:
    export ROBOFLOW_API_KEY="your_api_key"
    export ROBOFLOW_WORKSPACE="your_workspace"
    export ROBOFLOW_PROJECT="your_project"
    export ROBOFLOW_VERSION="1"

    python src/download_dataset.py --output-dir data
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from roboflow import Roboflow

from utils import get_env_or_raise, print_section
from dataset_utils import verify_coco_dataset, summarize_coco_dataset


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Download Roboflow dataset as COCO.")
    parser.add_argument(
        "--output-dir",
        default="data",
        help="Parent directory where Roboflow will download the dataset.",
    )
    parser.add_argument(
        "--format",
        default="coco",
        choices=["coco"],
        help="Dataset export format. COCO is recommended for RF-DETR.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    api_key = get_env_or_raise("ROBOFLOW_API_KEY")
    workspace_name = get_env_or_raise("ROBOFLOW_WORKSPACE")
    project_name = get_env_or_raise("ROBOFLOW_PROJECT")
    version_number = int(get_env_or_raise("ROBOFLOW_VERSION"))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print_section("Connecting to Roboflow")
    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace_name).project(project_name)

    print_section("Downloading dataset")
    # Roboflow downloads the dataset into the current working directory by default.
    # We temporarily change into output_dir to keep the repo clean.
    original_cwd = Path.cwd()
    os.chdir(output_dir)
    try:
        dataset = project.version(version_number).download(args.format)
    finally:
        os.chdir(original_cwd)

    dataset_dir = Path(dataset.location)
    print(f"Dataset downloaded to: {dataset_dir}")

    print_section("Verifying COCO dataset")
    verify_coco_dataset(dataset_dir)
    summary = summarize_coco_dataset(dataset_dir)

    for split, stats in summary.items():
        print(f"{split}: {stats}")

    print("\nDone. Use this path for training:")
    print(dataset_dir)


if __name__ == "__main__":
    main()
