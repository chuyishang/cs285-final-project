import os
import json

from datasets import load_dataset
import datasets
from PIL import Image
from io import BytesIO
from tqdm import tqdm


# ---------- CONFIG ----------
MULTIUI_DATASET = "neulab/MultiUI"   # or your local path / HF repo
SPLIT = "train[:100]"                      # adjust if needed

OUT_JSON = "web_perception_filtered.json"
OUT_IMG_DIR = "web_perception_images"
EXCLUDE_ID_SUBSTRINGS = ["action_grounding", "element_grounding"]
MIN_IMAGE_WIDTH = 1280
MIN_IMAGE_HEIGHT = 720
# -----------------------------


def parse_image_field(img_field):
    """
    Handle HF Image columns (with decode=False) that may be:
    - a PIL.Image
    - a dict with {'bytes': ..., 'path': ...}
    - a raw bytes object
    - a filepath string
    """
    if isinstance(img_field, Image.Image):
        return img_field

    if isinstance(img_field, dict):
        # HF streaming with decode=False gives {'bytes': bytes_or_None, 'path': str_or_None}
        # bytes takes priority; path alone is a dataset-internal path, not a local filesystem path
        raw_bytes = img_field.get("bytes")
        if raw_bytes:
            return Image.open(BytesIO(raw_bytes)).convert("RGB")
        raise ValueError(f"Image dict has no usable bytes (path-only HF entries are not resolvable locally): {img_field}")

    if isinstance(img_field, bytes):
        return Image.open(BytesIO(img_field)).convert("RGB")

    if isinstance(img_field, str):
        # String is a local path resolved by HF after cache download.
        return Image.open(img_field).convert("RGB")

    raise TypeError(f"Unsupported image field type: {type(img_field)}")


def is_high_resolution(pil_img: Image.Image) -> bool:
    """Check if image meets minimum resolution requirements."""
    width, height = pil_img.size
    return width >= MIN_IMAGE_WIDTH and height >= MIN_IMAGE_HEIGHT


def should_exclude_id(ex_id: str) -> bool:
    """Check if example id contains any excluded substrings."""
    return any(substring in ex_id for substring in EXCLUDE_ID_SUBSTRINGS)


def main():
    os.makedirs(OUT_IMG_DIR, exist_ok=True)

    # Non-streaming: HF downloads and extracts all dataset files (including
    # image archives) to its local cache, then resolves image paths correctly.
    # Images are memory-mapped so they are not all loaded into RAM at once.
    ds = load_dataset(MULTIUI_DATASET, split=SPLIT)
    ds = ds.cast_column("image", datasets.Image())

    num_total = 0
    num_kept = 0
    num_excluded_by_id = 0
    num_excluded_by_resolution = 0

    # Open output JSON and write array incrementally
    with open(OUT_JSON, "w") as f_out:
        f_out.write("[\n")
        first_written = True

        for example in tqdm(ds, desc="Filtering MultiUI"):
            num_total += 1
            ex_id = example.get("id", "")

            # Filter: exclude ids containing "action_grounding" or "element_grounding"
            if should_exclude_id(ex_id):
                num_excluded_by_id += 1
                continue

            # Handle the image
            pil_img = parse_image_field(example["image"])

            # Filter: keep only high resolution images
            if not is_high_resolution(pil_img):
                num_excluded_by_resolution += 1
                continue

            # Save image
            img_filename = f"{ex_id}.png"  # stable, human-readable
            img_path = os.path.join(OUT_IMG_DIR, img_filename)
            pil_img.save(img_path)

            # Keep original format, just update the image path
            entry = dict(example)
            entry["image"] = img_filename

            # Write to JSON array incrementally to avoid big in-memory list
            if not first_written:
                f_out.write(",\n")
            else:
                first_written = False

            f_out.write(json.dumps(entry, ensure_ascii=False))
            num_kept += 1

        f_out.write("\n]\n")

    print(f"Done. Scanned {num_total} examples, kept {num_kept}.")
    print(f"  Excluded by id filter: {num_excluded_by_id}")
    print(f"  Excluded by resolution: {num_excluded_by_resolution}")
    print(f"JSON written to: {OUT_JSON}")
    print(f"Images saved under: {OUT_IMG_DIR}/")


if __name__ == "__main__":
    main()
