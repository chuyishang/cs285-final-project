"""
Convert world_model_dataset.jsonl → HuggingFace dataset in TRL VLM format.

Input schema (per JSONL line):
  {
    "sample_id": str,
    "instruction": str,
    "current_image_b64": str,      # base64-encoded PNG
    "action_history": list[dict],  # [{step, thought, action_description, action_str}, ...]
    "current_action": dict,        # {thought, action_description, action_str}
    "predicted_next_state": dict   # {task, progress, current_step, description, delta, relevant_actions, blockers}
  }

Output schema (HF dataset saved with save_to_disk):
  {
    "images":   [PIL Image],        # list with one image
    "messages": list[dict]          # TRL VLM chat format
  }

Usage:
  python reward_model/convert_to_trl_format.py \
      --input  ./reward_model/reward_model/anish_world_model_data/world_model_dataset.jsonl \
      --output ./reward_model/reward_model/anish_world_model_data/world_model_trl_dataset

Then pass --dataset_name <output path> to sft_trainer.py.
"""

from __future__ import annotations

import argparse
import base64
import json
from io import BytesIO

from datasets import Dataset, Features, Image, Sequence, Value
from PIL import Image as PILImage
from tqdm import tqdm


def b64_to_pil(b64_str: str) -> PILImage.Image:
    return PILImage.open(BytesIO(base64.b64decode(b64_str))).convert("RGB")


def format_action_history(history: list[dict]) -> str:
    if not history:
        return "None"
    lines = []
    for entry in history:
        step = entry.get("step", "?")
        desc = entry.get("action_description") or entry.get("action_str", "")
        lines.append(f"  Step {step}: {desc}")
    return "\n".join(lines)


def format_predicted_next_state(predicted_next: dict) -> str:
    """
    Format the predicted_next_state dict into a readable string.
    Excludes task and progress (those go in the user prompt).
    """
    lines = []
    
    # Current step (what this page represents)
    lines.append(f"Current Step: {predicted_next.get('current_step', 'N/A')}")
    lines.append("")
    
    # Description
    lines.append(f"Description: {predicted_next.get('description', 'N/A')}")
    lines.append("")
    
    # Delta
    lines.append(f"Delta (what changed): {predicted_next.get('delta', 'N/A')}")
    lines.append("")
    
    # Relevant actions
    relevant_actions = predicted_next.get('relevant_actions', [])
    if relevant_actions:
        lines.append("Relevant Actions:")
        for action_item in relevant_actions:
            action = action_item.get('action', 'N/A')
            relevance = action_item.get('task_relevance', 'N/A')
            lines.append(f"  - {action} [relevance: {relevance}]")
    else:
        lines.append("Relevant Actions: None")
    lines.append("")
    
    # Blockers
    lines.append(f"Blockers: {predicted_next.get('blockers', 'none')}")
    
    return "\n".join(lines)


def build_messages(
    instruction: str,
    action_history: list[dict],
    current_action: dict,
    predicted_next_state: dict
) -> list[dict]:
    """Build TRL VLM chat messages with task/progress in user turn."""
    history_text = format_action_history(action_history)
    action_text = current_action.get("action_description") or current_action.get("action_str", "")
    
    # Task and progress go in the USER prompt (not assistant output)
    task = predicted_next_state.get('task', instruction)
    progress = predicted_next_state.get('progress', 'N/A')

    user_text = (
        f"Task: {task}\n"
        f"Progress: {progress}\n\n"
        f"Action history:\n{history_text}\n\n"
        f"The agent just performed: {action_text}\n\n"
        "Predict the resulting web page state, including current step, description, what changed, relevant actions, and any blockers."
    )

    return [
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": user_text},
            ],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": ""}],  # filled per-record below
        },
    ]


def convert(input_path: str, output_path: str) -> None:
    rows: list[dict] = []

    with open(input_path, encoding="utf-8") as f:
        lines = f.readlines()

    skipped = 0
    for line_num, line in enumerate(tqdm(lines, desc="Converting"), 1):
        line = line.strip()
        if not line:
            continue
        
        try:
            record = json.loads(line)
            
            # Check for required fields
            if "current_image_b64" not in record:
                print(f"  [Warning] Line {line_num}: Missing current_image_b64, skipping")
                skipped += 1
                continue
            
            if "predicted_next_state" not in record:
                print(f"  [Warning] Line {line_num}: Missing predicted_next_state, skipping")
                skipped += 1
                continue
            
            # Decode image
            pil_img = b64_to_pil(record["current_image_b64"])
            
            # Get predicted_next_state
            predicted_next = record["predicted_next_state"]
            
            # Build messages with predicted_next_state passed to user prompt
            messages = build_messages(
                record.get("instruction", ""),
                record.get("action_history", []),
                record.get("current_action", {}),
                predicted_next,
            )
            
            # Fill in the assistant turn with formatted predicted_next_state (without task/progress)
            messages[-1]["content"][0]["text"] = format_predicted_next_state(predicted_next)

            rows.append({"images": [pil_img], "messages": messages})
            
        except Exception as e:
            print(f"  [Error] Line {line_num}: {e}, skipping")
            skipped += 1
            continue

    features = Features(
        {
            "images": Sequence(Image()),
            "messages": [
                {
                    "role": Value("string"),
                    "content": [
                        {
                            "type": Value("string"),
                            "text": Value("string"),
                        }
                    ],
                }
            ],
        }
    )

    ds = Dataset.from_list(rows, features=features)
    ds.save_to_disk(output_path)
    print(f"\nSaved {len(ds)} examples to {output_path}")
    if skipped > 0:
        print(f"Skipped {skipped} records due to errors or missing fields")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to world_model_dataset.jsonl")
    p.add_argument("--output", required=True, help="Output directory for the HF dataset")
    args = p.parse_args()
    convert(args.input, args.output)


if __name__ == "__main__":
    main()
