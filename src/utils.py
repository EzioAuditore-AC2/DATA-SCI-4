"""General utility functions for the RF-DETR cacao detection project."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if it does not exist and return it as a Path object."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def read_json(path: str | Path) -> Dict[str, Any]:
    """Read a JSON file and return its contents as a Python dictionary."""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def write_json(data: Any, path: str | Path) -> None:
    """Write a Python object to a JSON file."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def get_env_or_raise(name: str) -> str:
    """Read an environment variable and raise a clear error if it is missing."""
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(
            f"Missing environment variable: {name}. "
            f"Set it before running this script."
        )
    return value


def print_section(title: str) -> None:
    """Print a readable section header in terminal output."""
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
