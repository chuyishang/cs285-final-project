"""
Preprocess WebRM dataset → verl PPO training format.

Input:  webrm/data/*.parquet  (WebRM dataset)
Output: Parquet files saved to output_dir/train.parquet and output_dir/val.parquet

Each source row is exploded into N rows — one per (chosen, rejected[i]) pair.
The output schema contains exactly two columns consumed by WebRMDataset:
  - context_messages: list[dict]  — full chat conversation
  - winner: str                   — "response_1" or "response_2"

Usage:
    python web_rm_preprocessing.py \
        --input_dir  /path/to/webrm/data \
        --output_dir /path/to/webrm_rl
"""

from __future__ import annotations

import argparse
import os
import random
from typing import Any

from datasets import Dataset


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are an expert web navigation evaluator. You will be shown a screenshot of the current browser state and two candidate responses for completing a web task. Each candidate response contains the agent's internal reasoning (THOUGHT) and the concrete operation it would perform (ACTION).

Your response MUST follow this exact structure — do not skip or reorder any section:

<next_state_1>
Describe the web page state that would result from Response 1's action. Include the page title or URL context if inferable, a general summary of the resulting page's content and purpose, and what actions an agent could take from that new state. Be concise but complete (3-5 sentences). Avoid brand-specific details where possible.
</next_state_1>

<next_state_2>
Describe the web page state that would result from Response 2's action. Include the page title or URL context if inferable, a general summary of the resulting page's content and purpose, and what actions an agent could take from that new state. Be concise but complete (3-5 sentences). Avoid brand-specific details where possible.
</next_state_2>

<reasoning>
Compare the two simulated next states. Evaluate the quality of each THOUGHT's reasoning and how well each ACTION advances the task toward completion. Reference specific details from the simulated states above.
</reasoning>

<Answer>Response 1</Answer> or <Answer>Response 2</Answer>\
"""


def build_user_text(row: dict[str, Any], option_1: dict, option_2: dict) -> str:
    intent = row.get("intent", "")
    current_url = row.get("current_url", "")
    checklist = row.get("checklist", "")
    checklist_status = row.get("checklist_target_list", [])
    thought_history = row.get("thought_history") or []
    action_history = row.get("action_history") or []

    def format_trajectory() -> list[str]:
        if not action_history:
            return ["(No prior steps.)"]
        block = []
        for i, (thought, action) in enumerate(zip(thought_history, action_history), start=1):
            block.append(f"Step {i}:")
            if thought:
                block += ["THOUGHT:", str(thought)]
            block += ["ACTION:", str(action)]
            block.append("")
        return block[:-1]  # drop trailing blank

    def format_response(label: str, candidate: dict) -> list[str]:
        thought = candidate.get("thought", "").strip()
        action = candidate.get("action", "").strip()
        block = [f"[Response {label}]"]
        if thought:
            block += ["THOUGHT:", thought]
        block += ["ACTION:", action]
        return block

    lines = [
        f"Task: {intent}",
        "",
        f"Current URL: {current_url}",
        "",
        "#### Trajectory ####",
        "Note: The trajectory contains the sequence of previous actions and their "
        "corresponding thoughts. Each entry reflects the agent's internal reasoning "
        "(THOUGHT) and the concrete operation it performed (ACTION).",
        "",
        *format_trajectory(),
        "",
        "Task progress:",
        checklist,
        "",
        f"Completed steps so far: {checklist_status}",
        "",
        "Compare the following two candidate responses and choose the one that best "
        "advances the task toward completion.",
        "",
        *format_response("1", option_1),
        "",
        *format_response("2", option_2),
    ]
    return "\n".join(lines)


def build_prompt(row: dict[str, Any], option_1: dict, option_2: dict) -> list[dict]:
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": build_user_text(row, option_1, option_2)},
            ],
        },
    ]


# ---------------------------------------------------------------------------
# Row explosion
# ---------------------------------------------------------------------------

def explode_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand one WebRM row into one row per rejected action."""
    chosen = row["chosen"]
    rejected_list = row["rejected"]

    # Normalise: rejected may be a single dict in some rows
    if isinstance(rejected_list, dict):
        rejected_list = [rejected_list]

    derived: list[dict[str, Any]] = []
    for rejected_item in rejected_list:
        # Randomly assign chosen to Response 1 or Response 2 to prevent the
        # model from learning to always output "response_1" as a trivial
        # reward-hacking strategy.
        if random.random() < 0.5:
            option_1, option_2, winner = chosen, rejected_item, "response_1"
        else:
            option_1, option_2, winner = rejected_item, chosen, "response_2"

        derived.append(
            {
                "context_messages": build_prompt(row, option_1, option_2),
                "winner": winner,
            }
        )
    return derived


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert WebRM dataset to verl PPO format.")
    p.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing WebRM .parquet files (e.g. webrm/data).",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where train.parquet and val.parquet will be saved.",
    )
    p.add_argument(
        "--num_proc",
        type=int,
        default=4,
        help="Number of parallel workers for dataset.map().",
    )
    p.add_argument(
        "--val_split",
        type=float,
        default=0.05,
        help="Fraction of data held out for validation (default: 0.05).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ---- load all parquet shards ----
    parquet_files = [
        os.path.join(args.input_dir, f)
        for f in sorted(os.listdir(args.input_dir))
        if f.endswith(".parquet")
    ]
    if not parquet_files:
        raise FileNotFoundError(f"No .parquet files found in {args.input_dir}")

    print(f"Loading {len(parquet_files)} parquet file(s) from {args.input_dir} …")
    from datasets import load_dataset as _load_dataset
    raw_ds = _load_dataset("parquet", data_files=parquet_files, split="train")
    print(f"  Loaded {len(raw_ds):,} source rows.")

    # ---- explode rows ----
    print("Exploding rows (one per chosen/rejected pair) …")
    all_rows: list[dict[str, Any]] = []
    for row in raw_ds:
        all_rows.extend(explode_row(row))
    print(f"  Derived {len(all_rows):,} rows after explosion.")

    # ---- build dataset ----
    ds = Dataset.from_list(all_rows)

    # ---- train/val split ----
    split = ds.train_test_split(test_size=args.val_split, seed=42)
    train_ds = split["train"]
    val_ds = split["test"]

    # ---- save as parquet ----
    os.makedirs(args.output_dir, exist_ok=True)
    train_path = os.path.join(args.output_dir, "train.parquet")
    val_path = os.path.join(args.output_dir, "val.parquet")
    print(f"Saving train split ({len(train_ds):,} rows) to {train_path} …")
    train_ds.to_parquet(train_path)
    print(f"Saving val split ({len(val_ds):,} rows) to {val_path} …")
    val_ds.to_parquet(val_path)
    print("Done.")

    # Quick sanity check — print one example prompt.
    sample = train_ds[0]
    print("\n--- Sample context_messages (row 0) ---")
    for msg in sample["context_messages"]:
        role = msg["role"]
        content = msg["content"]
        for block in content:
            if block["type"] == "text":
                print(f"[{role}/text] {block['text'][:300]}")
            else:
                print(f"[{role}/{block['type']}]")
    print(f"winner: {sample['winner']}")


if __name__ == "__main__":
    main()
