#!/usr/bin/env python3
"""Build an SFT dataset from Go-Browse grouped graph samples.

Each output sample contains:
  - action_history
  - instruction
  - current_axtree
  - current_action
  - next_axtree

The default source is the safe-noise deduped grouped dataset. Splits are by
task_id, so samples from the same trajectory remain in the same split.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any


DEFAULT_SOURCE = Path(
    "/scratch/current/shang/go-browse-wa-raw/"
    "grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/"
    "grouped_graph_dataset.jsonl"
)
DEFAULT_OUTPUT_DIR = Path(
    "/scratch/current/shang/go-browse-wa-raw/"
    "sft_action_transition_rel_time_safe_dedup"
)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected object on {path}:{line_no}")
            samples.append(obj)
    return samples


def write_jsonl(path: Path, samples: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(json.dumps(sample, ensure_ascii=False, sort_keys=True) + "\n")


def first_present(obj: dict[str, Any], keys: tuple[str, ...], default: Any = "") -> Any:
    for key in keys:
        value = obj.get(key)
        if value is not None:
            return value
    return default


def nested_first(obj: dict[str, Any], paths: tuple[tuple[str, ...], ...], default: Any = "") -> Any:
    for path in paths:
        cur: Any = obj
        for key in path:
            if not isinstance(cur, dict) or key not in cur:
                break
            cur = cur[key]
        else:
            if cur is not None:
                return cur
    return default


def find_gold_candidate(sample: dict[str, Any]) -> dict[str, Any]:
    candidates = sample.get("candidates")
    if isinstance(candidates, dict):
        gold = candidates.get("gold")
        if isinstance(gold, dict):
            return gold
        candidates = list(candidates.values())

    if isinstance(candidates, list):
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            if candidate.get("is_gold") or candidate.get("label") == "gold":
                return candidate
            if candidate.get("type") in {"gold", "positive"}:
                return candidate
            if candidate.get("source") in {"gold", "positive"}:
                return candidate

    gold = sample.get("gold")
    if isinstance(gold, dict):
        return gold

    raise ValueError(
        f"Could not identify gold candidate for sample "
        f"{sample.get('sample_id') or sample.get('id') or '<unknown>'}"
    )


def normalize_action_history(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        actions: list[str] = []
        for item in value:
            if isinstance(item, str):
                action = item
            elif isinstance(item, dict):
                action = item.get("action_to_next") or item.get("action_from_prev") or item.get("action") or ""
            else:
                action = str(item)
            if action and (not actions or action != actions[-1]):
                actions.append(str(action))
        return actions
    if isinstance(value, dict):
        action = value.get("action_to_next") or value.get("action_from_prev") or value.get("action") or ""
        return [str(action)] if action else []
    return [str(value)]


def build_prompt(sample: dict[str, Any], sft_sample: dict[str, Any]) -> str:
    history = sft_sample["action_history"]
    if history:
        history_text = "\n".join(f"{idx + 1}. {action}" for idx, action in enumerate(history))
    else:
        history_text = "(none)"

    return (
        "Given a web-navigation instruction, prior action history, the current "
        "accessibility tree, and the current action, predict the next "
        "accessibility tree.\n\n"
        f"Instruction:\n{sft_sample['instruction']}\n\n"
        f"Action history:\n{history_text}\n\n"
        f"Current accessibility tree:\n{sft_sample['current_axtree']}\n\n"
        f"Current action:\n{sft_sample['current_action']}"
    )


def convert_sample(sample: dict[str, Any]) -> dict[str, Any]:
    current_state = sample.get("current_state")
    if not isinstance(current_state, dict):
        current_state = sample

    gold = find_gold_candidate(sample)

    sft_sample = {
        "sample_id": first_present(sample, ("sample_id", "id"), ""),
        "task_id": first_present(sample, ("task_id", "trajectory_id"), ""),
        "domain": first_present(sample, ("domain", "website"), ""),
        "instruction": first_present(
            sample,
            ("instruction", "goal", "intent", "task"),
            nested_first(current_state, (("instruction",), ("goal",), ("intent",)), ""),
        ),
        "action_history": normalize_action_history(
            first_present(
                sample,
                ("action_history", "history", "previous_actions", "prior_actions"),
                nested_first(
                    current_state,
                    (("action_history",), ("history",), ("previous_actions",), ("prior_actions",)),
                    [],
                ),
            )
        ),
        "current_axtree": nested_first(
            sample,
            (
                ("current_state", "obs"),
                ("current_state", "axtree"),
                ("current_state", "accessibility_tree"),
                ("current_state", "obs_visible"),
                ("obs",),
                ("axtree",),
                ("accessibility_tree",),
            ),
            "",
        ),
        "current_action": first_present(
            gold,
            ("action", "current_action", "gold_action"),
            first_present(sample, ("current_action", "action", "gold_action"), ""),
        ),
        "next_axtree": nested_first(
            gold,
            (
                ("next_obs",),
                ("next_axtree",),
                ("next_accessibility_tree",),
                ("next_state", "obs"),
                ("next_state", "axtree"),
                ("next_state", "accessibility_tree"),
                ("next_obs_visible",),
                ("next_state", "obs_visible"),
            ),
            "",
        ),
    }
    sft_sample["messages"] = [
        {"role": "user", "content": build_prompt(sample, sft_sample)},
        {"role": "assistant", "content": sft_sample["next_axtree"]},
    ]
    return sft_sample


def split_by_task_id(
    samples: list[dict[str, Any]], val_ratio: float, seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    by_task_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, sample in enumerate(samples):
        task_id = str(sample.get("task_id") or f"__missing_task_id_{idx}")
        by_task_id[task_id].append(sample)

    task_ids = list(by_task_id)
    rng = random.Random(seed)
    rng.shuffle(task_ids)
    val_count = round(len(task_ids) * val_ratio)
    val_task_ids = set(task_ids[:val_count])

    train: list[dict[str, Any]] = []
    val: list[dict[str, Any]] = []
    for task_id, task_samples in by_task_id.items():
        if task_id in val_task_ids:
            val.extend(task_samples)
        else:
            train.extend(task_samples)
    return train, val


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--val_ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--require_non_empty",
        action="store_true",
        help="Drop samples missing instruction/action/axtree fields instead of writing empties.",
    )
    args = parser.parse_args()

    raw_samples = read_jsonl(args.input)
    sft_samples = [convert_sample(sample) for sample in raw_samples]
    if args.require_non_empty:
        sft_samples = [
            sample
            for sample in sft_samples
            if sample["instruction"]
            and sample["current_axtree"]
            and sample["current_action"]
            and sample["next_axtree"]
        ]

    train, val = split_by_task_id(sft_samples, args.val_ratio, args.seed)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "dataset.jsonl", sft_samples)
    write_jsonl(args.output_dir / "train.jsonl", train)
    write_jsonl(args.output_dir / "val.jsonl", val)

    manifest = {
        "input": str(args.input),
        "output_dir": str(args.output_dir),
        "total_samples": len(sft_samples),
        "train_samples": len(train),
        "val_samples": len(val),
        "train_trajectories": len({sample["task_id"] for sample in train}),
        "val_trajectories": len({sample["task_id"] for sample in val}),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "format": {
            "fields": [
                "action_history",
                "instruction",
                "current_axtree",
                "current_action",
                "next_axtree",
                "messages",
            ],
            "messages": "OpenAI chat-style SFT messages; assistant target is next_axtree.",
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
