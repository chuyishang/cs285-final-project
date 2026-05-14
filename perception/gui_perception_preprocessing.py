import os
import json
import base64
from typing import Optional, Tuple, Dict, Any, List

from datasets import load_dataset
from PIL import Image, ImageDraw
from io import BytesIO
from tqdm import tqdm
from openai import OpenAI


# ---------- CONFIG ----------
GTA_DATASET = "HelloKKME/grounding_dataset"   # or your local path / HF repo
SPLIT = "train"                      # adjust if needed

OUT_JSON = "gui_perception.json"
IMAGE_DIR = "gta_grounding_initial_images"
OUT_IMG_DIR = "gui_perception_images"

# High resolution filter thresholds
MIN_WIDTH = 1280
MIN_HEIGHT = 720

# OpenAI API config
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
GPT_MODEL = "gpt-5"  # GPT-5 model

# Bounding box visualization config
BBOX_COLOR = "red"
BBOX_WIDTH = 3

# Seed query types for GPT-5
SEED_QUERY_TYPES = ["detailed_captioning", "ocr", "vqa"]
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


def is_high_resolution(img: Image.Image, min_width: int = MIN_WIDTH, min_height: int = MIN_HEIGHT) -> bool:
    """
    Check if the image meets the minimum resolution requirements.

    Args:
        img: PIL Image object
        min_width: Minimum width threshold (default from config)
        min_height: Minimum height threshold (default from config)

    Returns:
        True if image meets resolution requirements, False otherwise
    """
    width, height = img.size
    return width >= min_width and height >= min_height


def draw_bounding_box(img: Image.Image, bbox: List[float], color: str = BBOX_COLOR, width: int = BBOX_WIDTH) -> Image.Image:
    """
    Draw a bounding box on the image.

    Args:
        img: PIL Image object
        bbox: Bounding box coordinates [x1, y1, x2, y2] (normalized 0-1 or pixel values)
        color: Color of the bounding box
        width: Line width of the bounding box

    Returns:
        New PIL Image with bounding box drawn
    """
    annotated_img = img.copy()
    draw = ImageDraw.Draw(annotated_img)

    img_width, img_height = img.size

    # Check if bbox is normalized (0-1) or pixel values
    if all(0 <= coord <= 1 for coord in bbox):
        # Normalized coordinates - convert to pixels
        x1 = bbox[0] * img_width
        y1 = bbox[1] * img_height
        x2 = bbox[2] * img_width
        y2 = bbox[3] * img_height
    else:
        # Already pixel coordinates
        x1, y1, x2, y2 = bbox

    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)

    return annotated_img


def encode_image_to_base64(img: Image.Image) -> str:
    """
    Encode a PIL Image to base64 string for API calls.

    Args:
        img: PIL Image object

    Returns:
        Base64 encoded string of the image
    """
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    return base64.b64encode(buffer.read()).decode("utf-8")


def call_gpt5_vision(
    img: Image.Image,
    query_type: str,
    custom_question: Optional[str] = None
) -> Tuple[str, str]:
    """
    Call GPT-5 with a vision query based on the seed query type.

    Args:
        img: PIL Image object (annotated with bounding box)
        query_type: One of 'detailed_captioning', 'ocr', 'vqa'
        custom_question: Optional custom question for VQA

    Returns:
        Tuple of (query_string, response_string)
    """
    client = OpenAI(api_key=OPENAI_API_KEY)

    # Define seed queries for each type
    seed_queries = {
        "detailed_captioning": (
            "Provide a detailed caption for this GUI screenshot. "
            "Describe the layout, UI elements, any highlighted regions (shown with red bounding boxes), "
            "and the overall context of what the user interface is showing."
        ),
        "ocr": (
            "Extract and transcribe all visible text from this GUI screenshot. "
            "Pay special attention to any text within or near the highlighted region (red bounding box). "
            "Organize the text by UI sections if applicable."
        ),
        "vqa": custom_question or (
            "What is the purpose of the highlighted element (shown with a red bounding box) in this GUI? "
            "What action would clicking on it likely perform?"
        )
    }

    query = seed_queries.get(query_type, seed_queries["detailed_captioning"])

    # Encode image to base64
    image_base64 = encode_image_to_base64(img)

    try:
        response = client.chat.completions.create(
            model=GPT_MODEL,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": query
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/png;base64,{image_base64}",
                                "detail": "high"
                            }
                        }
                    ]
                }
            ],
            max_tokens=1024
        )

        response_text = response.choices[0].message.content
        return query, response_text

    except Exception as e:
        print(f"Error calling GPT-5 API: {e}")
        return query, f"[Error: {str(e)}]"


def generate_all_query_response_pairs(
    img: Image.Image,
    query_types: List[str] = SEED_QUERY_TYPES
) -> List[Dict[str, Any]]:
    """
    Generate query-response pairs for all specified seed query types.

    Args:
        img: PIL Image object (annotated with bounding box)
        query_types: List of query types to generate

    Returns:
        List of dicts containing query type, query, and response
    """
    pairs = []

    for query_type in query_types:
        query, response = call_gpt5_vision(img, query_type)
        pairs.append({
            "query_type": query_type,
            "query": query,
            "response": response
        })

    return pairs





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


def build_annotated_entry(
    annotated_img_filename: str,
    query_response_pairs: List[Dict[str, Any]],
    original_bbox: List[float]
) -> Dict[str, Any]:
    """
    Build an entry for the annotated image with GPT-5 generated query-response pairs.

    Args:
        annotated_img_filename: Filename of the annotated image
        query_response_pairs: List of query-response pairs from GPT-5
        original_bbox: The original bounding box coordinates

    Returns:
        Dict containing the annotated image entry
    """
    conversations = []

    for pair in query_response_pairs:
        conversations.append({
            "from": "human",
            "value": f"<image>\n{pair['query']}"
        })
        conversations.append({
            "from": "gpt",
            "value": pair["response"],
            "query_type": pair["query_type"],
            "end_turn": True
        })

    return {
        "image": annotated_img_filename,
        "bbox": original_bbox,
        "conversations": conversations
    }

def main():
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    out_dir = os.path.dirname(OUT_JSON)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Streaming = no full dataset in RAM
    ds = load_dataset(GTA_DATASET, split=SPLIT)

    num_total = 0
    num_kept = 0
    num_filtered_resolution = 0

    # Open output JSON and write array incrementally
    with open(OUT_JSON, "w", encoding="utf-8") as f_out:
        f_out.write("[\n")
        first_written = True

        for example in tqdm(ds, desc="Converting GTA → AGUVIS with annotations"):
            num_total += 1
            convs = example.get("conversations", None)
            if not convs or len(convs) < 2:
                continue

            bbox = example.get("bbox", None)
            if bbox is None or len(bbox) != 4:
                continue

            # Handle the image
            image_file = IMAGE_DIR + "/" + example["image"]
            try:
                pil_img = parse_image_field(image_file)
            except Exception:
                continue

            # Step 1: Filter for high resolution images
            if not is_high_resolution(pil_img):
                num_filtered_resolution += 1
                continue

            # Step 2: Draw bounding box on the image
            annotated_img = draw_bounding_box(pil_img, bbox)

            # Save annotated image
            annotated_img_filename = f"annotated_{num_total}.png"
            annotated_img_path = os.path.join(OUT_IMG_DIR, annotated_img_filename)
            try:
                annotated_img.save(annotated_img_path)
            except Exception:
                continue

            # Step 3: Call GPT-5 to generate query-response pairs
            print(f"\nGenerating GPT-5 query-response pairs for example {num_total}...")
            query_response_pairs = generate_all_query_response_pairs(
                annotated_img,
                query_types=SEED_QUERY_TYPES
            )

            # Step 4: Build annotated entry with new query-response pairs
            annotated_entry = build_annotated_entry(
                annotated_img_filename,
                query_response_pairs,
                bbox
            )

            # Write to JSON array incrementally to avoid big in-memory list
            if not first_written:
                f_out.write(",\n")
            else:
                first_written = False

            f_out.write(json.dumps(annotated_entry, ensure_ascii=False, indent=2))
            num_kept += 1

        f_out.write("\n]\n")

    print(f"\nDone. Scanned {num_total} examples")
    print(f"Filtered out {num_filtered_resolution} low-resolution images (min: {MIN_WIDTH}x{MIN_HEIGHT})")
    print(f"Kept {num_kept} annotated examples with GPT-5 generated pairs")
    print(f"JSON written to: {OUT_JSON}")
    print(f"Annotated images saved under: {OUT_IMG_DIR}/")


if __name__ == "__main__":
    main()