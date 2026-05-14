"""
Preprocess WebPRMCollection → verl PPO training format (multimodal).

Input:  webprm/data/*.parquet  (WebShepherd/WebPRMCollection)
Output: Parquet files saved to output_dir/train.parquet and output_dir/val.parquet

Each source row is exploded into N rows — one per (chosen, rejected[i]) pair.
The output schema contains three columns consumed by WebArbiterDataset:
  - context_messages: list[dict]  — full chat conversation (with {"type": "image"} block)
  - winner:           str         — "response_1" or "response_2"
  - images:           list        — [{"bytes": jpeg_bytes}] or [] if no image

Prompt uses Response 1 / Response 2 labels to match the lm_as_judge reward function
which expects <Answer>Response 1</Answer> or <Answer>Response 2</Answer>.

Usage:
    python web_prm_preprocessing.py \\
        --input_dir  /path/to/webprm/data \\
        --output_dir /path/to/webprm_grpo
"""

from __future__ import annotations

import argparse
import io
import os
import random
from typing import Any

from datasets import Dataset
from PIL import Image as PILImage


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
        "You are shown a screenshot of the current browser state above.",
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
    """Build context_messages list compatible with verl's WebArbiterDataset.

    The user message content list starts with {"type": "image"} so the
    processor knows to expect one image per row when building the prompt.
    """
    return [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": build_user_text(row, option_1, option_2)},
            ],
        },
    ]


# ---------------------------------------------------------------------------
# Row explosion
# ---------------------------------------------------------------------------

def _extract_image_bytes(raw_img: Any) -> bytes | None:
    """Convert any image representation from the parquet to JPEG bytes."""
    pil_img: PILImage.Image | None = None

    if raw_img is None:
        return None
    elif isinstance(raw_img, PILImage.Image):
        pil_img = raw_img.convert("RGB")
    elif isinstance(raw_img, bytes):
        try:
            pil_img = PILImage.open(io.BytesIO(raw_img)).convert("RGB")
        except Exception:
            return None
    elif isinstance(raw_img, dict):
        raw_bytes = raw_img.get("bytes")
        if raw_bytes is not None:
            try:
                pil_img = PILImage.open(io.BytesIO(raw_bytes)).convert("RGB")
            except Exception:
                return None

    if pil_img is None:
        return None

    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def explode_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand one WebPRMCollection row into one row per rejected action."""
    chosen = row["chosen"]
    rejected_list = row["rejected"]

    # Normalise: rejected may be a single dict in some rows
    if isinstance(rejected_list, dict):
        rejected_list = [rejected_list]

    # Extract image as JPEG bytes once per source row
    image_bytes = _extract_image_bytes(row.get("image_observation"))

    derived: list[dict[str, Any]] = []
    for pair_index, rejected_item in enumerate(rejected_list):
        # Randomly assign chosen to Response 1 or Response 2 to prevent the
        # model from learning to always output "response_1" as a trivial
        # reward-hacking strategy.
        if random.random() < 0.5:
            option_1, option_2, winner = chosen, rejected_item, "response_1"
        else:
            option_1, option_2, winner = rejected_item, chosen, "response_2"

        # Store image as {"bytes": ...} list — one element per {"type": "image"}
        # placeholder in the prompt.  Empty list when no image is available.
        images = [{"bytes": image_bytes}] if image_bytes is not None else []

        derived.append(
            {
                "context_messages": build_prompt(row, option_1, option_2),
                "winner": winner,
                "images": images,
                "task_id": str(row.get("task_id", "")),
                "step_id": str(row.get("step_id", "")),
                "pair_index": pair_index,
            }
        )
    return derived


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert WebPRMCollection to verl PPO multimodal format.")
    p.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help="Directory containing WebPRMCollection .parquet files (e.g. webprm/data).",
    )
    p.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="Directory where train.parquet and val.parquet will be saved.",
    )
    p.add_argument(
        "--val_split",
        type=float,
        default=0.05,
        help="Fraction of data held out for validation (default: 0.05).",
    )
    p.add_argument(
        "--split",
        type=str,
        default="train",
        help="Which HuggingFace split to read from the source parquet (default: train).",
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
    # Separate the images column so we can cast it with the Image feature type.
    images_col = [r.pop("images") for r in all_rows]

    ds = Dataset.from_list(all_rows)

    # Add images back and cast to Sequence(Image()) so HuggingFace stores /
    # decodes them as proper image dicts with a "bytes" key.
    ds = ds.add_column("images", images_col)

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

    # Quick sanity check — print one example prompt (no image bytes).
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
    print(f"has_image: {len(sample['images']) > 0}")
    print(f"task_id={sample['task_id']}  step_id={sample['step_id']}  pair_index={sample['pair_index']}")


if __name__ == "__main__":
    main()
