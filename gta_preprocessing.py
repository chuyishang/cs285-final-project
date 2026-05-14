import os
import json
from typing import Optional

from datasets import load_dataset
from PIL import Image
from io import BytesIO
from tqdm import tqdm


# ---------- CONFIG ----------
GTA_DATASET = "HelloKKME/grounding_dataset"   # or your local path / HF repo
SPLIT = "train"                      # adjust if needed

OUT_JSON = "gta_grounding.json"
IMAGE_DIR = "gta_grounding_initial_images"
OUT_IMG_DIR = "gta_grounding_images"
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

    conversations = example.get("conversations", None)

    if not conversations:
        # Fallback: if your schema is different, adapt this part.
        raise KeyError("Expected 'conversations' key in MultiUI example.")

    msg = conversations[0]["value"]

    aguvis_conversations = [
        {
            "from": "human",
            "value": msg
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
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)

    # Streaming = no full dataset in RAM
    ds = load_dataset(GTA_DATASET, split=SPLIT)

    num_total = 0
    num_kept = 0

    # Open output JSON and write array incrementally
    with open(OUT_JSON, "w", encoding="utf-8") as f_out:
        f_out.write("[\n")
        first_written = True

        for example in tqdm(ds, desc="Converting GTA → AGUVIS"):
            num_total += 1
            convs = example.get("conversations", None)
            if not convs or len(convs) < 2:
                continue

            bbox = example.get("bbox", None)
            if len(bbox) != 4 or bbox is None:
                continue
            x_coord = (bbox[0] + bbox[2]) / 2
            y_coord = (bbox[1] + bbox[3]) / 2
            action_str = f"pyautogui.click(x={x_coord:.4f}, y={y_coord:.4f})"

            if action_str is None:
                continue

            # Handle the image
            image_file = IMAGE_DIR + "/" + example["image"]
            try:
                pil_img = parse_image_field(image_file)
            except Exception:
                continue

            # Save image
            img_filename = f"example_{num_total}.png" # stable, human-readable
            img_path = os.path.join(OUT_IMG_DIR, img_filename)
            try:
                pil_img.save(img_path)
            except Exception:
                continue

            # Build AGUVIS-format entry
            img_filename = "dummy"
            aguvis_entry = build_aguvis_entry(example, img_filename, action_str)

            # Write to JSON array incrementally to avoid big in-memory list
            if not first_written:
                f_out.write(",\n")
            else:
                first_written = False

            f_out.write(json.dumps(aguvis_entry, ensure_ascii=False))
            num_kept += 1

        f_out.write("\n]\n")

    print(f"Done. Scanned {num_total} examples, kept {num_kept}")
    print(f"JSON written to: {OUT_JSON}")
    print(f"Images saved under: {OUT_IMG_DIR}/")


if __name__ == "__main__":
    main()