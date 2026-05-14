import os
import json
from typing import Optional

from datasets import load_dataset
from PIL import Image
from io import BytesIO
from tqdm import tqdm


# ---------- CONFIG ----------
MULTIUI_DATASET = "neulab/MultiUI"   # or your local path / HF repo
SPLIT = "train"                      # adjust if needed

OUT_JSON = "multiui_action_grounding_converted.json"
IMAGE_DIR = "multiui_action_grounding_initial_images"
OUT_IMG_DIR = "multiui_action_grounding_images"
ID_FILTER_SUBSTRING = "action_grounding"
# -----------------------------


def parse_image_field(img_field):
    """
    Handle HF Image columns that may be:
    - a PIL.Image
    - a dict with {'bytes': ...}
    - (or, in some custom setups, already a filepath string)
    """
    if isinstance(img_field, Image.Image):
        return img_field

    if isinstance(img_field, dict) and "bytes" in img_field:
        return Image.open(BytesIO(img_field["bytes"])).convert("RGB")

    if isinstance(img_field, str):
        # If the dataset stores paths instead of raw images, load from disk
        return Image.open(img_field).convert("RGB")

    raise TypeError(f"Unsupported image field type: {type(img_field)}")


def bbox_to_click_action(bbox_str: str) -> Optional[str]:
    """
    MultiUI 'gpt' / answer value is something like: "[0.664, 0.78, 0.722, 0.804]"
    Returns an AGUVIS-style pyautogui click string using the center of the box.
    """
    try:
        bbox = json.loads(bbox_str)
        if not (isinstance(bbox, list) and len(bbox) == 4):
            return None
        left, top, right, bottom = bbox
        x = ((left + right) / 2) * 1000
        y = ((top + bottom) / 2) * 1000
        return f"pyautogui.click(x={x:.4f}, y={y:.4f})"
    except Exception:
        return None


def build_aguvis_entry(example, img_filename: str, action_str: str):
    """
    Build a single AGUVIS-style entry, matching the schema:

    {
      "image": "some_image.jpg",
      "conversations": [
        {"from": "human", "value": "<image>\n..."},
        {"from": "gpt", "value": "pyautogui.click(...)", "recipient": "os", "end_turn": true}
      ]
    }
    """

    # ---- Get the human instruction text ----
    # You said your MultiUI examples look like:
    #   [
    #     { "from": "human", "value": "<image>\nLocate the bounding box..." },
    #     { "from": "gpt", "value": "[0.664, 0.78, 0.722, 0.804]" }
    #   ]
    #
    # We'll assume each example has a "conversations" list like that.
    conversations = example.get("conversations", None)

    if not conversations:
        # Fallback: if your schema is different, adapt this part.
        raise KeyError("Expected 'conversations' key in MultiUI example.")

    msg = conversations[0]["value"].split("instruction: ")[-1]
    human_msg = "Click on the element corresponding to the instruction: " + msg

    # Ensure the human message starts with "<image>\n"
    
    human_msg = "<image>\n" + human_msg

    aguvis_conversations = [
        {
            "from": "human",
            "value": human_msg
        },
        {
            "from": "gpt",
            "value": action_str,
            "recipient": "os",
            "end_turn": True
        }
    ]

    return {
        "image": img_filename,
        "conversations": aguvis_conversations
    }


def main():
    os.makedirs(OUT_IMG_DIR, exist_ok=True)

    # Streaming = no full dataset in RAM
    ds = load_dataset(MULTIUI_DATASET, split=SPLIT)

    num_total = 0
    num_kept = 0

    # Open output JSON and write array incrementally
    with open(OUT_JSON, "w") as f_out:
        f_out.write("[\n")
        first_written = True

        for example in tqdm(ds, desc="Converting MultiUI → AGUVIS"):
            num_total += 1
            ex_id = example.get("id", "")

            # Filter: keep only ids containing "action_grounding"
            if ID_FILTER_SUBSTRING not in ex_id:
                continue

            # Extract the bbox answer.
            # Your earlier snippet showed:
            #   { "from": "gpt", "value": "[0.664, 0.78, 0.722, 0.804]" }
            # We'll take the last message from the conversation.
            convs = example.get("conversations", None)
            if not convs or len(convs) < 2:
                continue

            gpt_msg = convs[-1]["value"]
            action_str = bbox_to_click_action(gpt_msg)
            if action_str is None:
                continue

            # Handle the image
            image_file = IMAGE_DIR + "/" + example["image"]
            try:
                pil_img = parse_image_field(image_file)
            except Exception:
                continue

            # Save image
            img_filename = f"{ex_id}.png"  # stable, human-readable
            img_path = os.path.join(OUT_IMG_DIR, img_filename)
            try:
                pil_img.save(img_path)
            except Exception:
                continue

            # Build AGUVIS-format entry
            aguvis_entry = build_aguvis_entry(example, img_filename, action_str)

            # Write to JSON array incrementally to avoid big in-memory list
            if not first_written:
                f_out.write(",\n")
            else:
                first_written = False

            f_out.write(json.dumps(aguvis_entry, ensure_ascii=False))
            num_kept += 1

        f_out.write("\n]\n")

    print(f"Done. Scanned {num_total} examples, kept {num_kept} with '{ID_FILTER_SUBSTRING}' in id.")
    print(f"JSON written to: {OUT_JSON}")
    print(f"Images saved under: {OUT_IMG_DIR}/")


if __name__ == "__main__":
    main()
