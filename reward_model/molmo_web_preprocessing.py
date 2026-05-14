import os
import json
import base64
import time
import itertools
from io import BytesIO
from typing import Optional

from datasets import load_dataset
from PIL import Image
from tqdm import tqdm
from openai import OpenAI


# ---------- CONFIG ----------
DATASET_NAME = "./molmoweb-HumanSkills/"
DATASET_SPLIT = "train"

OUTPUT_DIR = "reward_model/anish_world_model_data"
OUTPUT_JSONL = os.path.join(OUTPUT_DIR, "world_model_dataset.jsonl")

# Set to an integer to limit samples processed (useful for testing); None = process all
MAX_SAMPLES: Optional[int] = 3000

# Seconds to wait between GPT API calls to avoid rate limits
API_DELAY_SECONDS = 0.5

# OpenAI config
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GPT_MODEL = "gpt-4o-mini"
# ----------------------------

client = OpenAI(api_key=OPENAI_API_KEY)


def bytes_to_pil(image_bytes: bytes) -> Image.Image:
    return Image.open(BytesIO(image_bytes)).convert("RGB")


def encode_pil_to_base64(img: Image.Image) -> str:
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def predict_next_state(
    current_img: Image.Image,
    next_img: Image.Image,
    action_description: str,
    task_instruction: str,
    step_number: int,
    total_steps: int,
    max_retries: int = 3
) -> dict:
    """
    Call GPT-4o-mini to predict the next state after an action, returning a structured dict.
    """
    current_img_b64 = encode_pil_to_base64(current_img)
    next_img_b64 = encode_pil_to_base64(next_img)
    
    prompt = f"""You are analyzing a web agent's action and its result.

Task: "{task_instruction}"
Action taken: {action_description}
Current step: {step_number + 1} / {total_steps}

You will see TWO images:
1. BEFORE the action (current state)
2. AFTER the action (next state)

Analyze the AFTER image and provide a structured prediction in JSON format with these fields:

{{
  "progress": "{step_number + 1} / {total_steps} steps complete",
  "current_step": "Brief name of what this next page represents",
  "description": "Describe what's visible on the next page (2-3 sentences)",
  "delta": "What changed in the UI from before to after (1-2 sentences)",
  "relevant_actions": [
    {{"action": "click 'Buy Now' button", "task_relevance": "high"}},
    {{"action": "type in search box", "task_relevance": "medium"}},
    {{"action": "scroll down", "task_relevance": "low"}}
  ],
  "blockers": "none or describe any blockers"
}}

For relevant_actions:
- List 3-6 possible actions the agent could take from this next page
- Use plain English descriptions (e.g., "click 'Add to Cart' button")
- Mark task_relevance as "high" (directly advances task), "medium" (somewhat relevant), or "low" (available but not helpful)
- Include at least one low-relevance action if present

Return ONLY valid JSON, no other text."""

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=GPT_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "text", "text": "BEFORE (current state):"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{current_img_b64}",
                                    "detail": "high",
                                },
                            },
                            {"type": "text", "text": "AFTER (next state):"},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{next_img_b64}",
                                    "detail": "high",
                                },
                            },
                        ],
                    }
                ],
                max_tokens=1024,
            )
            content = response.choices[0].message.content
            if content is None:
                content = ""
            # Try to parse as JSON
            try:
                # Remove markdown code blocks if present
                if "```json" in content:
                    content = content.split("```json")[1].split("```")[0].strip()
                elif "```" in content:
                    content = content.split("```")[1].split("```")[0].strip()
                return json.loads(content)
            except json.JSONDecodeError:
                print(f"  [Warning: GPT returned non-JSON, attempt {attempt + 1}]")
                if attempt < max_retries - 1:
                    continue
                # Return error structure
                return {
                    "task": task_instruction,
                    "progress": f"{step_number + 1} / {total_steps} steps complete",
                    "current_step": "Unknown",
                    "description": content[:200] if content else "No description",
                    "delta": "Unable to parse",
                    "relevant_actions": [],
                    "blockers": "none"
                }
        except Exception as e:
            print(f"  [GPT error attempt {attempt + 1}/{max_retries}]: {e}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)

    return {
        "task": task_instruction,
        "progress": f"{step_number + 1} / {total_steps} steps complete",
        "current_step": "Error",
        "description": "[Error: failed to generate prediction]",
        "delta": "[Error]",
        "relevant_actions": [],
        "blockers": "none"
    }


def extract_instruction(instruction_raw: str) -> str:
    """Parse the JSON-encoded instruction and return a human-readable task string."""
    try:
        parsed = json.loads(instruction_raw)
        if isinstance(parsed, dict):
            return parsed.get("low_level") or parsed.get("instruction") or json.dumps(parsed)
        return str(parsed)
    except (json.JSONDecodeError, TypeError):
        return instruction_raw


def extract_action_info(step_data: dict) -> dict:
    """Pull thought, action_description, and action_str from a trajectory step."""
    action = step_data.get("action", {})
    action_output = action.get("action_output", {})
    return {
        "thought": action_output.get("thought", ""),
        "action_description": action.get("action_description", ""),
        "action_str": action.get("action_str", ""),
    }


def build_image_lookup(images, image_paths) -> dict:
    """
    Build a filename → PIL Image lookup from the dataset's images and image_paths columns.
    image_paths entries are full paths; we use the basename to match trajectory screenshot names.
    """
    lookup = {}
    for img_field, img_path in zip(images, image_paths):
        filename = os.path.basename(str(img_path))
        try:
            if isinstance(img_field, Image.Image):
                pil_img = img_field.convert("RGB")
            elif isinstance(img_field, dict) and "bytes" in img_field:
                pil_img = bytes_to_pil(img_field["bytes"])
            elif isinstance(img_field, bytes):
                pil_img = bytes_to_pil(img_field)
            else:
                continue
            lookup[filename] = pil_img
        except Exception:
            continue
    return lookup


def process_sample(sample: dict) -> list:
    """
    Convert one trajectory sample into a list of world-model training records.
    Returns an empty list if the trajectory has fewer than 2 steps.
    
    Maintains original format with new predicted_next_state structure.
    """
    sample_id = sample.get("sample_id", "unknown")
    instruction = extract_instruction(sample.get("instruction", ""))

    try:
        trajectory = json.loads(sample.get("trajectory", "{}"))
    except (json.JSONDecodeError, TypeError):
        return []

    # Sort steps by integer index
    try:
        steps = sorted(trajectory.items(), key=lambda x: int(x[0]))
    except (ValueError, TypeError):
        return []

    if len(steps) < 2:
        return []

    image_lookup = build_image_lookup(
        sample.get("images", []),
        sample.get("image_paths", []),
    )

    records = []
    action_history = []
    total_steps = len(steps)

    for i, (_, step_data) in enumerate(steps[:-1]):  # skip last step (no next state)
        current_screenshot = step_data.get("screenshot", "")
        current_img = image_lookup.get(os.path.basename(current_screenshot))
        if current_img is None:
            # Can't build record without the current image; still advance history
            action_info = extract_action_info(step_data)
            action_history.append({"step": i, **action_info})
            continue

        _, next_step_data = steps[i + 1]
        next_screenshot = next_step_data.get("screenshot", "")
        next_img = image_lookup.get(os.path.basename(next_screenshot))
        if next_img is None:
            action_info = extract_action_info(step_data)
            action_history.append({"step": i, **action_info})
            continue

        current_action = extract_action_info(step_data)
        current_img_b64 = encode_pil_to_base64(current_img)
        action_description = current_action["action_description"] or current_action["action_str"]

        # Get predicted next state with structured information
        predicted_next = predict_next_state(
            current_img,
            next_img,
            action_description,
            instruction,
            i,
            total_steps
        )
        time.sleep(API_DELAY_SECONDS)

        # Build record in original format with new predicted_next_state structure
        records.append(
            {
                "sample_id": f"{sample_id}_step_{i}",
                "instruction": instruction,
                "current_image_b64": current_img_b64,
                "action_history": list(action_history),  # history up to step i-1
                "current_action": current_action,
                "predicted_next_state": {
                    "task": instruction,
                    "progress": predicted_next.get("progress", f"{i + 1} / {total_steps} steps complete"),
                    "current_step": predicted_next.get("current_step", "Unknown"),
                    "description": predicted_next.get("description", ""),
                    "delta": predicted_next.get("delta", ""),
                    "relevant_actions": predicted_next.get("relevant_actions", []),
                    "blockers": predicted_next.get("blockers", "none")
                }
            }
        )

        # Advance history to include current step for subsequent iterations
        action_history.append({"step": i, **current_action})

    return records


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading dataset: {DATASET_NAME} (split={DATASET_SPLIT})")
    ds = load_dataset(DATASET_NAME, split=DATASET_SPLIT, streaming=True)

    total_samples = MAX_SAMPLES  # streaming datasets have no len()
    print(f"Processing {total_samples if total_samples else 'all'} trajectory samples → {OUTPUT_JSONL}")

    stream = itertools.islice(ds, total_samples) if total_samples else ds

    num_records = 0
    with open(OUTPUT_JSONL, "w", encoding="utf-8") as f_out:
        for sample in tqdm(stream, total=total_samples, desc="Trajectories"):
            records = process_sample(sample)
            for record in records:
                f_out.write(json.dumps(record, ensure_ascii=False) + "\n")
                num_records += 1

    print(f"\nDone. Wrote {num_records} world-model training records to {OUTPUT_JSONL}")


if __name__ == "__main__":
    main()
