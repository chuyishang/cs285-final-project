#!/usr/bin/env python3
"""Find cached natural-language Go-Browse world-model generations on Modal volumes."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal


APP_NAME = "go-browse-find-text-caches"
DATA_VOLUME_NAME = os.environ.get("GO_BROWSE_MODAL_DATA_VOLUME", "go-browse-wa-raw-text")
CHECKPOINT_VOLUME_NAME = os.environ.get("GO_BROWSE_RM_CHECKPOINT_VOLUME", "go-browse-rm-checkpoints")

DATA_MOUNT = "/mnt/go-browse-wa-raw-text"
CHECKPOINT_MOUNT = "/scratch/current/shang/checkpoints"

TEXT_FIELD_NAMES = {
    "predicted_state",
    "generated_state",
    "generation",
    "explanation",
    "future_text",
    "world_model_output",
    "raw_output",
    "response",
    "text",
}
NAME_HINTS = ("generation", "explanation", "predicted", "future", "world", "state", "eval")


app = modal.App(APP_NAME)
data_volume = modal.Volume.from_name(DATA_VOLUME_NAME)
checkpoint_volume = modal.Volume.from_name(CHECKPOINT_VOLUME_NAME, create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.12")


def _iter_json_records(path: Path, max_records: int) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    try:
        if path.suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        records.append(obj)
                    if len(records) >= max_records:
                        break
        elif path.suffix == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                if isinstance(obj.get("results"), list):
                    records.extend(item for item in obj["results"][:max_records] if isinstance(item, dict))
                else:
                    records.append(obj)
            elif isinstance(obj, list):
                records.extend(item for item in obj[:max_records] if isinstance(item, dict))
    except Exception as exc:  # noqa: BLE001 - best-effort cache discovery.
        return [{"_read_error": f"{type(exc).__name__}: {exc}"}]
    return records


def _summarize_file(path: Path, root: Path, max_records: int) -> dict[str, Any] | None:
    relative = str(path.relative_to(root))
    name_hit = any(hint in path.name.lower() or hint in relative.lower() for hint in NAME_HINTS)
    if path.suffix not in {".json", ".jsonl"}:
        return {"path": str(path), "relative_path": relative, "size": path.stat().st_size, "name_hit": name_hit} if name_hit else None

    records = _iter_json_records(path, max_records=max_records)
    keys = sorted({key for record in records for key in record.keys()})
    text_keys = [key for key in keys if key in TEXT_FIELD_NAMES or any(hint in key.lower() for hint in NAME_HINTS)]
    long_text_keys = []
    for key in keys:
        for record in records:
            value = record.get(key)
            if isinstance(value, str) and len(value) > 120:
                long_text_keys.append(key)
                break
    if not (name_hit or text_keys or long_text_keys):
        return None
    return {
        "path": str(path),
        "relative_path": relative,
        "size": path.stat().st_size,
        "num_sampled_records": len(records),
        "keys": keys[:80],
        "text_keys": sorted(set(text_keys)),
        "long_text_keys": sorted(set(long_text_keys)),
        "name_hit": name_hit,
    }


@app.function(
    image=image,
    timeout=60 * 20,
    volumes={DATA_MOUNT: data_volume, CHECKPOINT_MOUNT: checkpoint_volume},
)
def find_text_caches(max_files: int = 500, max_records_per_file: int = 3) -> list[dict[str, Any]]:
    matches: list[dict[str, Any]] = []
    for mount in [Path(DATA_MOUNT), Path(CHECKPOINT_MOUNT)]:
        if not mount.exists():
            continue
        for path in mount.rglob("*"):
            if not path.is_file():
                continue
            summary = _summarize_file(path, mount, max_records=max_records_per_file)
            if summary is None:
                continue
            summary["mount"] = str(mount)
            matches.append(summary)
            if len(matches) >= max_files:
                return matches
    return matches


@app.local_entrypoint()
def main(max_files: int = 500, max_records_per_file: int = 3) -> None:
    matches = find_text_caches.remote(max_files=max_files, max_records_per_file=max_records_per_file)
    print(json.dumps(matches, indent=2, sort_keys=True))
