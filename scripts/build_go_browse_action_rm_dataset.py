#!/usr/bin/env python3
"""Build pairwise action reward-model datasets from Go-Browse pairwise samples.

Each output sample asks a model to choose the better next action from two
takeable candidate actions:

  - instruction
  - past_actions
  - current_state accessibility tree
  - candidate_actions A/B
  - label A/B

Soft negatives are excluded by default because they are sampled next states and
often do not have an executable action.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_SPLIT_DIR = Path(
    "/scratch/current/shang/go-browse-wa-raw/"
    "grouped_graph_format_neg2_pairwise_rel_time_safe_dedup/"
    "splits/task_80_20_seed42"
)
DEFAULT_OUTPUT_DIR = Path(
    "/scratch/current/shang/go-browse-wa-raw/"
    "action_rm_pairwise_no_soft_negatives"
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


def first_string(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            if value:
                return value
        else:
            return str(value)
    return ""


def find_candidate(sample: dict[str, Any], label: str) -> dict[str, Any] | None:
    candidates = sample.get("candidates")
    if isinstance(candidates, dict):
        candidate = candidates.get(label)
        return candidate if isinstance(candidate, dict) else None
    if isinstance(candidates, list):
        for candidate in candidates:
            if isinstance(candidate, dict) and candidate.get("label") == label:
                return candidate
    return None


def extract_past_actions(history: Any) -> list[str]:
    if not isinstance(history, list) or len(history) <= 1:
        return []

    actions: list[str] = []
    for state in history[:-1]:
        if not isinstance(state, dict):
            continue
        action = state.get("action_to_next")
        if action:
            actions.append(str(action))

    if actions:
        return actions

    for state in history[1:]:
        if not isinstance(state, dict):
            continue
        action = state.get("action_from_prev")
        if action:
            actions.append(str(action))
    return actions


def current_state_from_sample(sample: dict[str, Any], axtree_field: str) -> dict[str, Any]:
    current = sample.get("current_state")
    if not isinstance(current, dict):
        history = sample.get("history")
        if isinstance(history, list) and history and isinstance(history[-1], dict):
            current = history[-1]
        else:
            current = {}

    obs = first_string(current.get("obs"))
    obs_visible = first_string(current.get("obs_visible"))
    axtree = obs_visible if axtree_field == "obs_visible" else obs

    return {
        "state_id": first_string(current.get("state_id")),
        "url": first_string(current.get("url")),
        "screenshot": first_string(current.get("screenshot")),
        "axtree": axtree,
        "axtree_field": axtree_field,
        "axtree_raw": obs,
        "axtree_visible": obs_visible,
    }


def stable_gold_label(seed: int, sample_id: str) -> str:
    digest = hashlib.sha256(f"{seed}:{sample_id}".encode("utf-8")).digest()
    return "A" if digest[0] % 2 == 0 else "B"


def format_action_history(actions: list[str]) -> str:
    if not actions:
        return "(none)"
    return "\n".join(f"{idx + 1}. {action}" for idx, action in enumerate(actions))


def build_prompt(sample: dict[str, Any]) -> str:
    current_state = sample["current_state"]
    actions = sample["candidate_actions"]
    return (
        "You are evaluating the next action for a web agent. Choose which "
        "candidate action better follows the instruction from the current "
        "state. Reply with only A or B.\n\n"
        f"Instruction:\n{sample['instruction']}\n\n"
        f"Past actions:\n{format_action_history(sample['past_actions'])}\n\n"
        f"Current URL:\n{current_state['url']}\n\n"
        f"Current accessibility tree:\n{current_state['axtree']}\n\n"
        f"Candidate action A:\n{actions['A']}\n\n"
        f"Candidate action B:\n{actions['B']}"
    )


def convert_pairwise_sample(
    sample: dict[str, Any],
    seed: int,
    axtree_field: str,
    include_next_states: bool,
) -> tuple[dict[str, Any] | None, str]:
    gold = find_candidate(sample, "gold")
    negative = find_candidate(sample, "negative")
    if gold is None:
        return None, "missing_gold_candidate"
    if negative is None:
        return None, "missing_negative_candidate"

    negative_type = first_string(negative.get("negative_type"), "unknown")
    if negative.get("soft_negative") or negative_type == "soft_negative":
        return None, "soft_negative"

    gold_action = first_string(gold.get("action"))
    negative_action = first_string(negative.get("action"))
    if not gold_action:
        return None, "missing_gold_action"
    if not negative_action:
        return None, "missing_negative_action"
    if gold_action.strip() == negative_action.strip():
        return None, "same_action"

    sample_id = first_string(sample.get("pair_id"), sample.get("id"), sample.get("sample_id"))
    gold_label = stable_gold_label(seed, sample_id)
    negative_label = "B" if gold_label == "A" else "A"
    candidate_actions = {
        gold_label: gold_action,
        negative_label: negative_action,
    }

    converted = {
        "sample_id": sample_id,
        "source_sample_id": first_string(sample.get("source_sample_id")),
        "task_id": first_string(sample.get("task_id")),
        "domain": first_string(sample.get("domain"), "unknown"),
        "step_index": sample.get("step_index"),
        "raw_step_index": sample.get("raw_step_index"),
        "source_file": first_string(sample.get("source_file")),
        "instruction": first_string(sample.get("instruction"), sample.get("goal")),
        "past_actions": extract_past_actions(sample.get("history")),
        "current_state": current_state_from_sample(sample, axtree_field),
        "candidate_actions": candidate_actions,
        "label": gold_label,
        "gold_action_label": gold_label,
        "negative_action_label": negative_label,
        "negative_type": negative_type,
        "negative_source": first_string(negative.get("negative_source")),
        "negative_reason": first_string(negative.get("reason")),
        "detour_length": negative.get("detour_length"),
        "answer": gold_label,
    }
    converted["messages"] = [
        {"role": "user", "content": build_prompt(converted)},
        {"role": "assistant", "content": gold_label},
    ]

    if include_next_states:
        converted["candidate_next_states"] = {
            gold_label: {
                "state_id": first_string(gold.get("next_state")),
                "url": first_string(gold.get("next_url")),
                "screenshot": first_string(gold.get("next_screenshot")),
                "axtree": first_string(gold.get("next_obs")),
                "axtree_visible": first_string(gold.get("next_obs_visible")),
            },
            negative_label: {
                "state_id": first_string(negative.get("next_state")),
                "url": first_string(negative.get("next_url")),
                "screenshot": first_string(negative.get("next_screenshot")),
                "axtree": first_string(negative.get("next_obs")),
                "axtree_visible": first_string(negative.get("next_obs_visible")),
            },
        }

    return converted, "kept"


def convert_split(
    input_path: Path,
    output_path: Path,
    seed: int,
    axtree_field: str,
    include_next_states: bool,
) -> dict[str, Any]:
    raw_samples = read_jsonl(input_path)
    converted_samples: list[dict[str, Any]] = []
    drop_reasons: Counter[str] = Counter()
    source_negative_types: Counter[str] = Counter()
    kept_negative_types: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    domains: Counter[str] = Counter()

    for sample in raw_samples:
        negative = find_candidate(sample, "negative") or {}
        source_negative_types[first_string(negative.get("negative_type"), "unknown")] += 1
        converted, status = convert_pairwise_sample(
            sample,
            seed=seed,
            axtree_field=axtree_field,
            include_next_states=include_next_states,
        )
        if converted is None:
            drop_reasons[status] += 1
            continue
        converted_samples.append(converted)
        kept_negative_types[converted["negative_type"]] += 1
        label_counts[converted["label"]] += 1
        domains[converted["domain"]] += 1

    write_jsonl(output_path, converted_samples)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "source_samples": len(raw_samples),
        "written_samples": len(converted_samples),
        "dropped_samples": len(raw_samples) - len(converted_samples),
        "drop_reasons": dict(sorted(drop_reasons.items())),
        "source_negative_types": dict(sorted(source_negative_types.items())),
        "kept_negative_types": dict(sorted(kept_negative_types.items())),
        "label_counts": dict(sorted(label_counts.items())),
        "domains": dict(sorted(domains.items())),
        "trajectories": len({sample["task_id"] for sample in converted_samples}),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_input", type=Path, default=DEFAULT_SPLIT_DIR / "train_pairwise.jsonl")
    parser.add_argument("--eval_input", type=Path, default=DEFAULT_SPLIT_DIR / "val_pairwise.jsonl")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--axtree_field",
        choices=("obs", "obs_visible"),
        default="obs",
        help="Current-state accessibility tree field used in prompts.",
    )
    parser.add_argument(
        "--include_next_states",
        action="store_true",
        help="Keep candidate next states as training-only auxiliary fields.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_stats = convert_split(
        args.train_input,
        args.output_dir / "train.jsonl",
        seed=args.seed,
        axtree_field=args.axtree_field,
        include_next_states=args.include_next_states,
    )
    eval_stats = convert_split(
        args.eval_input,
        args.output_dir / "eval.jsonl",
        seed=args.seed,
        axtree_field=args.axtree_field,
        include_next_states=args.include_next_states,
    )

    manifest = {
        "train_input": str(args.train_input),
        "eval_input": str(args.eval_input),
        "output_dir": str(args.output_dir),
        "seed": args.seed,
        "axtree_field": args.axtree_field,
        "include_next_states": args.include_next_states,
        "filtering": {
            "soft_negatives": "excluded",
            "missing_actions": "excluded",
            "same_gold_and_negative_action": "excluded",
        },
        "format": {
            "input_fields": [
                "instruction",
                "past_actions",
                "current_state",
                "candidate_actions",
            ],
            "target_field": "label",
            "label_values": ["A", "B"],
            "messages": "Chat-style prompt with assistant target equal to label.",
        },
        "splits": {
            "train": train_stats,
            "eval": eval_stats,
        },
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
