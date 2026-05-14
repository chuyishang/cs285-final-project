#!/usr/bin/env python3
"""Create a common transition-level JSONL view over web-agent datasets.

The Go-Browse graph dataset is already one candidate transition per row.
MolmoWeb rows are full trajectories, so this script flattens each adjacent
step pair into one positive transition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


DEFAULT_GRAPH_JSONL = Path(
    "/scratch/current/shang/go-browse-wa-raw/hf_web_agent_graph_dataset/graph_dataset.jsonl"
)
DEFAULT_MOLMO_DIR = Path("/scratch/current/shang/MolmoWeb-SyntheticTrajs/data")


def stable_id(*parts: Any) -> str:
    text = "\x1f".join(str(part) for part in parts)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def json_loads_maybe(value: Any, default: Any) -> Any:
    if not isinstance(value, str):
        return value if value is not None else default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


def normalize_instruction(value: Any) -> dict[str, Any]:
    parsed = json_loads_maybe(value, value)
    if isinstance(parsed, dict):
        text = (
            parsed.get("low_level")
            or parsed.get("mid_level")
            or parsed.get("high_level")
            or parsed.get("instruction")
            or json.dumps(parsed, ensure_ascii=False)
        )
        return {"text": text, "raw": parsed}
    return {"text": str(parsed), "raw": parsed}


def truncate_text(value: Any, limit: int | None) -> Any:
    if limit is None or not isinstance(value, str) or len(value) <= limit:
        return value
    return value[:limit] + "...[truncated]"


def normalize_action(action: Any) -> dict[str, Any]:
    if isinstance(action, str):
        return {"text": action, "description": "", "thought": "", "raw": action}
    if not isinstance(action, dict):
        return {"text": str(action), "description": "", "thought": "", "raw": action}

    action_output = action.get("action_output") or {}
    if not isinstance(action_output, dict):
        action_output = {}

    text = action.get("action_str") or action_output.get("action") or ""
    return {
        "text": text,
        "description": action.get("action_description", ""),
        "thought": action_output.get("thought", ""),
        "name": action_output.get("action_name", ""),
        "raw": action,
    }


def graph_record_to_unified(row: dict[str, Any], line_number: int, source_path: Path) -> dict[str, Any]:
    graph_data = row.get("graph_data") or {}
    node_data = row.get("node_data") or {}
    step_data = row.get("step_data") or {}
    obs = step_data.get("obs") or {}
    is_positive = bool(step_data.get("is_positive"))

    return {
        "record_id": stable_id("go_browse_graph", source_path, line_number),
        "source": "go_browse_graph",
        "category": graph_data.get("domain", "unknown"),
        "task": {
            "id": stable_id(
                "go_browse_task",
                graph_data.get("domain", ""),
                graph_data.get("root_url", ""),
                graph_data.get("goal", ""),
            ),
            "instruction": graph_data.get("goal", ""),
            "domain": graph_data.get("domain", "unknown"),
            "root_url": graph_data.get("root_url", ""),
        },
        "step_index": step_data.get("step_number"),
        "history": [],
        "current_state": {
            "url": node_data.get("node_url", ""),
            "obs_text": node_data.get("node_obs", ""),
            "screenshot": {
                "kind": "path",
                "path": node_data.get("node_screenshot", ""),
            },
            "raw": node_data,
        },
        "action": normalize_action(step_data.get("action", "")),
        "next_state": {
            "url": obs.get("url", ""),
            "obs_text": obs.get("axtree_txt", ""),
            "screenshot": None,
            "raw": obs,
        },
        "label": "positive" if is_positive else "negative",
        "negative": None
        if is_positive
        else {
            "type": step_data.get("negative_type", "unknown"),
            "reason": step_data.get("negative_reason", ""),
        },
        "metadata": {
            "source_path": str(source_path),
            "line_number": line_number,
            "raw_schema": "graph_dataset",
        },
    }


def iter_graph_records(path: Path, max_records: int | None) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        count = 0
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            yield graph_record_to_unified(json.loads(line), line_number, path)
            count += 1
            if max_records is not None and count >= max_records:
                return


def category_from_parquet(path: Path) -> str:
    stem = path.stem
    if "-" not in stem:
        return stem
    prefix, suffix = stem.rsplit("-", 1)
    return prefix if suffix.isdigit() else stem


def molmo_step_obs(step: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    other_obs = step.get("other_obs") or {}
    if not isinstance(other_obs, dict):
        other_obs = {}
    obs_text = step.get("axtree") or ""
    return obs_text, other_obs


def molmo_screenshot_ref(sample_id: str, source_path: Path, step: dict[str, Any]) -> dict[str, Any] | None:
    filename = step.get("screenshot")
    if not filename:
        return None
    return {
        "kind": "molmoweb_embedded",
        "filename": filename,
        "sample_id": sample_id,
        "source_path": str(source_path),
    }


def molmo_transition_to_unified(
    *,
    row: dict[str, Any],
    source_path: Path,
    row_index: int,
    category: str,
    step_index: int,
    step: dict[str, Any],
    next_step: dict[str, Any],
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    sample_id = row.get("sample_id", f"{source_path.name}:{row_index}")
    instruction = normalize_instruction(row.get("instruction", ""))
    current_obs_text, current_other_obs = molmo_step_obs(step)
    next_obs_text, next_other_obs = molmo_step_obs(next_step)

    return {
        "record_id": stable_id("molmoweb", source_path, row_index, sample_id, step_index),
        "source": "molmoweb",
        "category": category,
        "task": {
            "id": sample_id,
            "instruction": instruction["text"],
            "domain": category,
            "root_url": current_other_obs.get("url", ""),
            "raw_instruction": instruction["raw"],
        },
        "step_index": step_index,
        "history": list(history),
        "current_state": {
            "url": current_other_obs.get("url", ""),
            "obs_text": current_obs_text,
            "screenshot": molmo_screenshot_ref(sample_id, source_path, step),
            "raw": current_other_obs,
        },
        "action": normalize_action(step.get("action", {})),
        "next_state": {
            "url": next_other_obs.get("url", ""),
            "obs_text": next_obs_text,
            "screenshot": molmo_screenshot_ref(sample_id, source_path, next_step),
            "raw": next_other_obs,
        },
        "label": "positive",
        "negative": None,
        "metadata": {
            "source_path": str(source_path),
            "row_index": row_index,
            "raw_schema": "molmoweb_trajectory",
            "image_size": {
                "width": step.get("image_w"),
                "height": step.get("image_h"),
            },
        },
    }


def iter_molmo_records(
    molmo_dir: Path,
    categories: set[str] | None,
    max_samples_per_category: int | None,
) -> Iterable[dict[str, Any]]:
    import pyarrow.parquet as pq

    emitted_samples_by_category: dict[str, int] = {}
    for path in sorted(molmo_dir.glob("*.parquet")):
        category = category_from_parquet(path)
        if categories is not None and category not in categories:
            continue
        if (
            max_samples_per_category is not None
            and emitted_samples_by_category.get(category, 0) >= max_samples_per_category
        ):
            continue

        parquet_file = pq.ParquetFile(path)
        columns = ["sample_id", "instruction", "trajectory"]
        row_index = 0
        for batch in parquet_file.iter_batches(batch_size=64, columns=columns):
            for row in batch.to_pylist():
                if (
                    max_samples_per_category is not None
                    and emitted_samples_by_category.get(category, 0) >= max_samples_per_category
                ):
                    break

                trajectory = json_loads_maybe(row.get("trajectory"), {})
                if not isinstance(trajectory, dict):
                    row_index += 1
                    continue
                try:
                    steps = sorted(trajectory.items(), key=lambda item: int(item[0]))
                except ValueError:
                    steps = sorted(trajectory.items(), key=lambda item: item[0])

                if len(steps) < 2:
                    row_index += 1
                    continue

                history: list[dict[str, Any]] = []
                for i, (_, step) in enumerate(steps[:-1]):
                    _, next_step = steps[i + 1]
                    yield molmo_transition_to_unified(
                        row=row,
                        source_path=path,
                        row_index=row_index,
                        category=category,
                        step_index=i,
                        step=step,
                        next_step=next_step,
                        history=history,
                    )
                    history.append(
                        {
                            "step_index": i,
                            "url": (step.get("other_obs") or {}).get("url", ""),
                            "action": normalize_action(step.get("action", {})),
                            "screenshot": step.get("screenshot", ""),
                        }
                    )

                emitted_samples_by_category[category] = emitted_samples_by_category.get(category, 0) + 1
                row_index += 1


def write_jsonl(records: Iterable[dict[str, Any]], output: Path, text_limit: int | None) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output.open("w", encoding="utf-8") as handle:
        for record in records:
            if text_limit is not None:
                record = limit_large_text_fields(record, text_limit)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def limit_large_text_fields(value: Any, text_limit: int) -> Any:
    if isinstance(value, str):
        return truncate_text(value, text_limit)
    if isinstance(value, list):
        return [limit_large_text_fields(item, text_limit) for item in value]
    if isinstance(value, dict):
        return {key: limit_large_text_fields(item, text_limit) for key, item in value.items()}
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph-jsonl", type=Path, default=DEFAULT_GRAPH_JSONL)
    parser.add_argument("--molmo-dir", type=Path, default=DEFAULT_MOLMO_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--skip-graph", action="store_true")
    parser.add_argument("--skip-molmo", action="store_true")
    parser.add_argument("--max-graph-records", type=int, default=None)
    parser.add_argument("--max-molmo-samples-per-category", type=int, default=None)
    parser.add_argument("--categories", nargs="*", default=None)
    parser.add_argument(
        "--text-limit",
        type=int,
        default=None,
        help="Optional max string length for previews; omit for full text.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    categories = set(args.categories) if args.categories else None

    def records() -> Iterable[dict[str, Any]]:
        if not args.skip_graph:
            yield from iter_graph_records(args.graph_jsonl, args.max_graph_records)
        if not args.skip_molmo:
            yield from iter_molmo_records(
                args.molmo_dir,
                categories,
                args.max_molmo_samples_per_category,
            )

    count = write_jsonl(records(), args.output, args.text_limit)
    print(f"Wrote {count} unified transition records to {args.output}")


if __name__ == "__main__":
    main()
