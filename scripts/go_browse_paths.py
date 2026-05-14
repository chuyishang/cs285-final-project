"""Shared defaults for local Go-Browse raw data and derived artifacts."""

from __future__ import annotations

import os
from pathlib import Path


DEFAULT_GO_BROWSE_ROOT = Path(
    os.environ.get("GO_BROWSE_RAW_DIR", "/scratch/current/shang/go-browse-wa-raw")
).expanduser()

DEFAULT_GO_BROWSE_DATA_DIR = str(DEFAULT_GO_BROWSE_ROOT / "data")
DEFAULT_PREFERENCE_TREES_DIR = str(DEFAULT_GO_BROWSE_ROOT / "preference_trees")
DEFAULT_GRAPH_FORMAT_DIR = str(DEFAULT_GO_BROWSE_ROOT / "graph_format")
DEFAULT_GRAPH_DATASET_PATH = str(Path(DEFAULT_GRAPH_FORMAT_DIR) / "graph_dataset.jsonl")
DEFAULT_GROUPED_GRAPH_FORMAT_DIR = str(DEFAULT_GO_BROWSE_ROOT / "grouped_graph_format")
DEFAULT_GROUPED_GRAPH_DATASET_PATH = str(
    Path(DEFAULT_GROUPED_GRAPH_FORMAT_DIR) / "grouped_graph_dataset.jsonl"
)

