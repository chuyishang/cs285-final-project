from __future__ import annotations

import io
import re
from copy import deepcopy
from typing import Optional

import verl.utils.torch_functional as verl_F
from datasets import load_dataset
from PIL import Image as PILImage
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import PreTrainedTokenizer
from transformers import ProcessorMixin
from verl.utils.model import compute_position_id_with_mask


def _pil_from_image_entry(entry) -> Optional[PILImage.Image]:
    """Decode a single entry from the images column into a PIL Image.

    The HuggingFace Image feature stores images as dicts with a 'bytes' key
    when loaded from parquet. This helper handles PIL Images, bytes objects,
    and HF Image dicts uniformly.
    """
    if entry is None:
        return None
    if isinstance(entry, PILImage.Image):
        return entry.convert("RGB")
    if isinstance(entry, bytes):
        try:
            return PILImage.open(io.BytesIO(entry)).convert("RGB")
        except Exception:
            return None
    if isinstance(entry, dict):
        raw = entry.get("bytes")
        if raw is not None:
            try:
                return PILImage.open(io.BytesIO(raw)).convert("RGB")
            except Exception:
                return None
    return None


def _get_rope_index_fn(processor):
    """Return the appropriate get_rope_index function for the given processor.

    Supports Qwen3-VL and Qwen2-VL image processors.  Returns None for other
    processors, which fall back to the standard 1-D position ids.
    """
    if not hasattr(processor, "image_processor"):
        return None

    cls_name = processor.image_processor.__class__.__name__
    if "Qwen3VL" in cls_name:
        from verl.models.transformers.qwen3_vl import get_rope_index
        return get_rope_index
    if "Qwen2VL" in cls_name:
        from verl.models.transformers.qwen2_vl import get_rope_index
        return get_rope_index
    return None


# Matches the "Task progress:\n...\nCompleted steps so far: [...]\n" block
# that web_prm_preprocessing.py injects into the user message text.
_CHECKLIST_RE = re.compile(
    r"Task progress:\n.*?Completed steps so far:.*?\n",
    re.DOTALL,
)


def _strip_checklist_from_messages(messages: list[dict]) -> list[dict]:
    """Return a copy of *messages* with the checklist block removed from all
    text content blocks in user turns."""
    result = []
    for msg in messages:
        if msg.get("role") != "user":
            result.append(msg)
            continue
        new_content = []
        for block in msg.get("content", []):
            if block.get("type") == "text":
                cleaned = _CHECKLIST_RE.sub("", block["text"])
                new_content.append({**block, "text": cleaned})
            else:
                new_content.append(block)
        result.append({**msg, "content": new_content})
    return result


class WebArbiterDataset(Dataset):
    """WebArbiter dataset — multimodal-aware.

    Reads parquet files produced by web_prm_preprocessing.py (or
    web_rm_preprocessing.py) and returns tokenized prompts ready for the
    verl PPO training loop.

    Required parquet columns
    ------------------------
    context_messages : list[dict]   – chat messages (may contain {"type": "image"} blocks)
    winner           : str          – "response_1" or "response_2"
    images           : list         – list of HF Image dicts {"bytes": ...} (may be empty)
    """

    def __init__(
        self,
        files: str | list[str],
        tokenizer: PreTrainedTokenizer,
        processor: ProcessorMixin | None = None,
        prompt_key: str = "prompt",
        image_key: str = "images",
        max_prompt_length: int = 1024,
        return_raw_chat: bool = False,
        truncation: str = "error",
        filter_overlong_prompts: bool = False,
        strip_checklist: bool = False,
    ):
        self.files = files
        self.tokenizer = tokenizer
        self.processor = processor

        self.prompt_key = prompt_key
        self.image_key = image_key
        self.max_prompt_length = max_prompt_length

        self.return_raw_chat = return_raw_chat
        self.truncation = truncation
        self.filter_overlong_prompts = filter_overlong_prompts
        self.strip_checklist = strip_checklist

        self._read_files_and_tokenize()

    def _read_files_and_tokenize(self):
        raw = load_dataset("parquet", data_files=self.files)["train"].to_dict()

        n = len(raw["context_messages"])
        # images column is optional (text-only datasets produced by web_rm_preprocessing.py
        # won't have it); default to an empty list per row.
        images_col = raw.get("images", [[] for _ in range(n)])

        self.dataset = [
            {
                self.prompt_key: (
                    _strip_checklist_from_messages(raw["context_messages"][i])
                    if self.strip_checklist
                    else raw["context_messages"][i]
                ),
                self.image_key: images_col[i],
                "reward_model": {
                    "ground_truth": raw["winner"][i],
                },
                "data_source": self.files,
            }
            for i in range(n)
        ]

        print(f"dataset len: {len(self.dataset)}")

        if self.filter_overlong_prompts:
            valid_dataset = []
            for data_point in tqdm(self.dataset, desc="Filtering Dataset"):
                try:
                    # Use tokenizer.apply_chat_template for a length estimate.
                    # For multimodal prompts this under-counts (image tokens not
                    # expanded), but it avoids loading all images at filter time.
                    ids = self.tokenizer.apply_chat_template(
                        data_point[self.prompt_key],
                        add_generation_prompt=True,
                    )
                    if len(ids) <= self.max_prompt_length:
                        valid_dataset.append(data_point)
                except Exception:
                    # If the chat template can't handle the messages, keep the
                    # sample and let truncation handle it at __getitem__ time.
                    valid_dataset.append(data_point)

            self.dataset = valid_dataset
            print(f"filter dataset len: {len(self.dataset)}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        """Tokenize one prompt, handling both text-only and multimodal rows."""
        row_dict = deepcopy(self.dataset[index])

        chat = row_dict.pop(self.prompt_key)
        raw_images_col = row_dict.pop(self.image_key, None) or []

        # Decode PIL images from the HF Image column entries.
        pil_images = [
            img
            for entry in raw_images_col
            for img in [_pil_from_image_entry(entry)]
            if img is not None
        ]

        if pil_images and self.processor is not None:
            # ----------------------------------------------------------------
            # Multimodal path: use the VLM processor
            # ----------------------------------------------------------------
            raw_prompt = self.processor.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
            )

            model_inputs = self.processor(
                text=[raw_prompt],
                images=pil_images,
                return_tensors="pt",
            )

            input_ids = model_inputs.pop("input_ids")
            attention_mask = model_inputs.pop("attention_mask")
            # second_per_grid_ts is for video; not relevant here
            model_inputs.pop("second_per_grid_ts", None)

            # Pad / truncate to max_prompt_length
            input_ids, attention_mask = verl_F.postprocess_data(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=self.max_prompt_length,
                pad_token_id=self.tokenizer.pad_token_id,
                left_pad=True,
                truncation=self.truncation,
            )

            # Compute 3-D RoPE position ids for Qwen3-VL / Qwen2-VL;
            # fall back to standard 1-D position ids for other processors.
            rope_fn = _get_rope_index_fn(self.processor)
            if rope_fn is not None:
                position_ids = [
                    rope_fn(
                        self.processor,
                        input_ids=input_ids[0],
                        image_grid_thw=model_inputs.get("image_grid_thw"),
                        attention_mask=attention_mask[0],
                    )
                ]
            else:
                position_ids = compute_position_id_with_mask(attention_mask)

            # multi_modal_inputs carries pixel_values + image_grid_thw for the
            # FSDP actor's forward pass (extracted by extract_multi_modal_inputs).
            row_dict["multi_modal_inputs"] = dict(model_inputs)

            # multi_modal_data carries PIL images for the vLLM rollout server.
            row_dict["multi_modal_data"] = {"image": pil_images}

        else:
            # ----------------------------------------------------------------
            # Text-only path (no image, or no processor configured)
            # ----------------------------------------------------------------
            raw_prompt = self.tokenizer.apply_chat_template(
                chat,
                add_generation_prompt=True,
                tokenize=False,
            )

            input_ids, attention_mask = verl_F.tokenize_and_postprocess_data(
                prompt=raw_prompt,
                tokenizer=self.tokenizer,
                max_length=self.max_prompt_length,
                pad_token_id=self.tokenizer.pad_token_id,
                left_pad=True,
                truncation=self.truncation,
            )

            position_ids = compute_position_id_with_mask(attention_mask)

        row_dict["input_ids"] = input_ids[0]
        row_dict["attention_mask"] = attention_mask[0]
        row_dict["position_ids"] = position_ids[0]
        row_dict["raw_prompt_ids"] = self.tokenizer.encode(
            raw_prompt, add_special_tokens=False
        )

        if self.return_raw_chat:
            row_dict["raw_prompt"] = chat

        return row_dict

    def __getstate__(self):
        state = self.__dict__.copy()
        del state["dataset"]
        return state
