"""
RL trainer (GRPO) for Qwen3-VL web agents.

Expects datasets produced by web_prm_preprocessing.py with schema:
  - context_messages : list[dict]  – chat messages (system + user with image block)
  - winner           : str         – "response_1" or "response_2"
  - images           : list        – [{"bytes": jpeg_bytes}] or [] if no image

The trainer renames context_messages → prompt and maps winner → correct_answer
before handing the dataset to GRPOTrainer.
"""

from __future__ import annotations

import argparse
import os
import random
import re
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from datasets import Image as HFImage, Sequence as HFSequence, load_dataset, load_from_disk
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from liger_kernel.transformers import apply_liger_kernel_to_qwen3_vl

from peft import LoraConfig, get_peft_model
from trl import GRPOConfig, GRPOTrainer


# -------------------------
# Reproducibility
# -------------------------
def setup_deterministic_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -------------------------
# Model helpers
# -------------------------
def configure_training_mode(
    training_mode: str,
    model: torch.nn.Module,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
) -> torch.nn.Module:
    """
    training_mode:
      - "full": ViT+bridge frozen; LLM fully trainable
      - "lora": freeze everything; LoRA on LLM attention + MLP
    """
    # Always freeze vision stack
    for p in model.model.visual.parameters():
        p.requires_grad = False

    if training_mode == "full":
        return model

    if training_mode == "lora":
        for p in model.parameters():
            p.requires_grad = False

        targets = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"]
        peft_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=targets,
        )
        model = get_peft_model(model, peft_cfg)
        return model

    raise ValueError(f"Unknown training_mode: {training_mode}")


# -------------------------
# Checklist stripping  (mirrors rl_dataset.py)
# -------------------------

# Matches the "Task progress:\n...\nCompleted steps so far: [...]\n" block
# injected by web_prm_preprocessing.py into the user message text.
_CHECKLIST_RE = re.compile(
    r"Task progress:\n.*?Completed steps so far:.*?\n",
    re.DOTALL,
)


def _strip_checklist_from_messages(messages: list[dict]) -> list[dict]:
    """Return a copy of *messages* with the checklist block removed from user turns."""
    result = []
    for msg in messages:
        if msg.get("role") != "user":
            result.append(msg)
            continue
        new_content = []
        for block in msg.get("content", []):
            if block.get("type") == "text":
                new_content.append({**block, "text": _CHECKLIST_RE.sub("", block["text"])})
            else:
                new_content.append(block)
        result.append({**msg, "content": new_content})
    return result


# -------------------------
# Reward helpers
# -------------------------

# Tags match the system prompt in web_prm_preprocessing.py
_REQUIRED_TAGS = ("next_state_1", "next_state_2", "reasoning", "Answer")


def parse_response(response: str) -> dict[str, str]:
    """
    Parse a model response into its four XML sections.

    Expected format (from the system prompt in web_prm_preprocessing.py):
        <next_state_1>...</next_state_1>
        <next_state_2>...</next_state_2>
        <reasoning>...</reasoning>
        <Answer>Response 1</Answer> or <Answer>Response 2</Answer>

    Raises ValueError if none of the required tags are found.
    """
    parsed: dict[str, str] = {}
    for tag in _REQUIRED_TAGS:
        m = re.search(rf"<{tag}>(.*?)</{tag}>", response, re.DOTALL | re.IGNORECASE)
        parsed[tag] = m.group(1).strip() if m else ""

    if not any(parsed.values()):
        raise ValueError("Response contains none of the required XML tags.")
    return parsed


def extract_format_fields(parsed: dict[str, str]) -> dict[str, bool]:
    """Return which required sections are present and non-empty."""
    return {tag: bool(parsed.get(tag)) for tag in _REQUIRED_TAGS}


def extract_outcome_fields(parsed: dict[str, str]) -> dict[str, str]:
    """Return the normalised answer ('Response 1' or 'Response 2', or '' if missing)."""
    raw = parsed.get("Answer", "").strip()
    # normalise spacing/casing so "response_1" and "Response 1" both match
    normalised = re.sub(r"response[\s_]1", "Response 1", raw, flags=re.IGNORECASE)
    normalised = re.sub(r"response[\s_]2", "Response 2", normalised, flags=re.IGNORECASE)
    return {"answer": normalised}


# -------------------------
# Reward functions  (called by GRPOTrainer per completion)
# -------------------------
# Each reward function receives:
#   completions : list[str]  — the G sampled completions for one prompt
#   **kwargs    : any extra columns from the dataset row (e.g. ground-truth)
# It must return a list[float] of length len(completions).


def _extract_text(completion: Any) -> str:
    """Extract plain text from a completion that may be a string or a list of message dicts."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        # Chat format: [{"role": "assistant", "content": "..."}]
        parts = []
        for msg in completion:
            content = msg.get("content", "") if isinstance(msg, dict) else str(msg)
            if isinstance(content, list):
                # Multimodal content blocks: [{"type": "text", "text": "..."}]
                parts.extend(block.get("text", "") for block in content if isinstance(block, dict) and block.get("type") == "text")
            else:
                parts.append(str(content))
        return "\n".join(parts)
    return str(completion)


def format_reward(completions: list[Any], **_: Any) -> list[float]:
    """
    Structural reward: fraction of required XML sections that are present and
    non-empty.  Sections: next_state_a, next_state_b, reasoning, answer.

    Returns a value in [0, 1] per completion.
    """
    rewards: list[float] = []
    for completion in completions:
        try:
            parsed = parse_response(_extract_text(completion))
            fields = extract_format_fields(parsed)
            score = sum(fields.values()) / len(_REQUIRED_TAGS)
        except ValueError:
            score = 0.0
        rewards.append(score)
    return rewards


def outcome_reward(completions: list[Any], correct_answer: list[str], **_: Any) -> list[float]:
    """
    Outcome reward: 1.0 if the model's answer matches the correct label, else 0.0.

    correct_answer is a per-completion list of "Response 1" or "Response 2" values
    derived from the dataset's winner column by the preprocessing step in main().

    Comparison is case-insensitive and tolerates underscores vs spaces.

    Returns a value in {0.0, 1.0} per completion.
    """
    def _normalise(s: str) -> str:
        return s.lower().replace("_", " ").strip()

    rewards: list[float] = []
    for completion, expected in zip(completions, correct_answer):
        try:
            parsed = parse_response(_extract_text(completion))
            outcome = extract_outcome_fields(parsed)
            score = 1.0 if _normalise(outcome["answer"]) == _normalise(expected) else 0.0
        except ValueError:
            score = 0.0
        rewards.append(score)
    return rewards


REWARD_FUNCTIONS = [format_reward, outcome_reward]


# -------------------------
# Qwen3VL-compatible GRPO trainer
# -------------------------
class Qwen3VLGRPOTrainer(GRPOTrainer):
    """GRPOTrainer subclass that strips mm_token_type_ids from multimodal_fields
    before calling model.generate().

    Qwen3VL's processor emits mm_token_type_ids but the model's generate()
    does not accept it, causing a ValueError in newer transformers versions.
    """

    def _generate_single_turn(self, prompt_ids, images, multimodal_fields):
        multimodal_fields = {k: v for k, v in multimodal_fields.items() if k != "mm_token_type_ids"}
        return super()._generate_single_turn(prompt_ids, images, multimodal_fields)


# -------------------------
# CLI
# -------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    # Data
    p.add_argument("--dataset_name", type=str, required=True)
    p.add_argument("--dataset_split", type=str, default="train")
    p.add_argument("--dataset_subset", type=str, default=None)
    p.add_argument(
        "--system_prompt",
        type=str,
        default=(
            "You are a web agent. You are given a task, a screenshot of the current state, "
            "and the action history. Predict the next action to complete the task."
        ),
        help="System prompt prepended to every example if one is not already present.",
    )

    # Model
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--attn_impl", type=str, choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")

    # Training mode
    p.add_argument("--training_mode", type=str, choices=["full", "lora"], default="lora")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.0)

    # Precision / memory
    p.add_argument("--precision", type=str, choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--grad_checkpointing", action="store_true")

    # GRPO-specific
    p.add_argument("--num_generations", type=int, default=8,
                   help="Number of completions sampled per prompt (G in GRPO).")
    p.add_argument("--max_completion_length", type=int, default=512,
                   help="Maximum new tokens generated per completion.")
    p.add_argument("--max_prompt_length", type=int, default=4096,
                   help="Maximum prompt length in tokens; sets tokenizer.model_max_length.")
    p.add_argument("--temperature", type=float, default=1.0,
                   help="Sampling temperature for completion generation.")
    p.add_argument("--beta", type=float, default=0.01,
                   help="KL penalty coefficient against the reference policy.")

    # Schedule / optimisation
    p.add_argument("--num_train_epochs", type=float, default=1)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)

    p.add_argument("--learning_rate", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_steps", type=int, default=0)
    p.add_argument("--lr_scheduler_type", type=str, default="linear")
    p.add_argument("--optim", type=str, default="adamw_8bit")
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # Logging
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--report_to", type=str, default="none")

    # Checkpointing / saving
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--save_strategy", type=str, choices=["no", "steps", "epoch"], default="no")
    p.add_argument("--save_only_model", action="store_true")
    p.add_argument("--save_safetensors", action="store_true")
    p.add_argument("--resume_from_checkpoint", type=str, default=None)

    # Dataset preprocessing
    p.add_argument(
        "--strip_checklist",
        action="store_true",
        help="Remove the task-progress checklist block from user messages "
             "(mirrors the strip_checklist option in WebArbiterDataset).",
    )

    # vLLM rollout server
    p.add_argument("--use_vllm", action="store_true",
                   help="Use a dedicated vLLM server for rollout generation.")
    p.add_argument("--vllm_server_host", type=str, default="0.0.0.0",
                   help="Host of the vLLM server (must be started externally via the train script).")
    p.add_argument("--vllm_server_port", type=int, default=8000,
                   help="Port of the vLLM server.")
    p.add_argument("--vllm_server_timeout", type=float, default=240.0,
                   help="Seconds to wait for the vLLM server to become ready.")

    # Reproducibility
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_deterministic_seed(args.seed)

    apply_liger_kernel_to_qwen3_vl(
        fused_linear_cross_entropy=True,
    )

    # ---- dataset ----
    if os.path.isdir(args.dataset_name):
        parquet_files = sorted(
            os.path.join(args.dataset_name, f)
            for f in os.listdir(args.dataset_name)
            if f.endswith(".parquet")
        )
        if parquet_files:
            train_dataset = load_dataset("parquet", data_files=parquet_files, split="train")
        else:
            ds = load_from_disk(args.dataset_name)
            train_dataset = ds[args.dataset_split] if hasattr(ds, "keys") else ds
    else:
        train_dataset = load_dataset(
            args.dataset_name,
            args.dataset_subset,
            split=args.dataset_split,
        )

    # ---- adapt web_prm_preprocessing.py schema to TRL GRPOTrainer ----

    # 1. Rename context_messages → prompt (TRL's expected key)
    if "context_messages" in train_dataset.column_names:
        train_dataset = train_dataset.rename_column("context_messages", "prompt")

    # 2. Map winner ("response_1"/"response_2") → correct_answer ("Response 1"/"Response 2")
    #    so it is forwarded to outcome_reward() by GRPOTrainer.
    if "winner" in train_dataset.column_names:
        def _map_winner(example):
            w = example["winner"]
            example["correct_answer"] = "Response 1" if w == "response_1" else "Response 2"
            return example
        train_dataset = train_dataset.map(_map_winner)

    # 3. Strip checklist block from user messages if requested.
    if args.strip_checklist:
        train_dataset = train_dataset.map(
            lambda ex: {**ex, "prompt": _strip_checklist_from_messages(ex["prompt"])}
        )

    # 4. Cast images column to HF Image feature so bytes-dicts are decoded to
    #    PIL images on access (required by GRPOTrainer's processor call).
    if "images" in train_dataset.column_names:
        train_dataset = train_dataset.cast_column("images", HFSequence(HFImage()))

    # ---- inject system prompt ----
    if args.system_prompt:
        system_msg = {"role": "system", "content": [{"type": "text", "text": args.system_prompt}]}

        def _prepend_system(example):
            # GRPO datasets use "prompt" for the conversation up to the
            # assistant turn; adjust if your schema differs.
            for key in ("prompt",):
                if key in example and isinstance(example[key], list) and len(example[key]) > 0:
                    if example[key][0].get("role") != "system":
                        example[key] = [system_msg] + example[key]
            return example

        train_dataset = train_dataset.map(_prepend_system)

    # ---- processor ----
    processor = AutoProcessor.from_pretrained(args.model_name)
    processor.tokenizer.padding_side = "left"  # required for batched generation
    processor.tokenizer.model_max_length = args.max_prompt_length

    # ---- precision ----
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
        bf16 = True
    else:
        torch_dtype = torch.float32
        bf16 = False

    # ---- model ----
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
        attn_implementation=args.attn_impl,
    )

    if hasattr(model, "config"):
        model.config.use_cache = False

    model = configure_training_mode(
        training_mode=args.training_mode,
        model=model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    # ---- GRPO config ----
    grpo_args = GRPOConfig(
        output_dir=args.output_dir,
        remove_unused_columns=False,

        # vLLM rollout acceleration
        use_vllm=args.use_vllm,
        vllm_mode="server",
        vllm_server_host=args.vllm_server_host,
        vllm_server_port=args.vllm_server_port,
        vllm_server_timeout=args.vllm_server_timeout,

        # GRPO-specific
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,

        # Schedule
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps if args.max_steps is not None else -1,

        # Batch
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,

        # Optimiser / scheduler
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        optim=args.optim,

        # Gradient clipping
        max_grad_norm=args.max_grad_norm,

        # Precision
        bf16=bf16,
        fp16=False,

        gradient_checkpointing=args.grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        # Logging
        logging_steps=args.logging_steps,
        log_on_each_node=False,
        report_to=None if args.report_to == "none" else args.report_to,

        # Checkpointing
        save_strategy=args.save_strategy,
        save_only_model=args.save_only_model,

        # Reproducibility
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = Qwen3VLGRPOTrainer(
        model=model,
        args=grpo_args,
        train_dataset=train_dataset,
        processing_class=processor,
        reward_funcs=REWARD_FUNCTIONS,
    )

    train_kwargs = {}
    if args.resume_from_checkpoint:
        train_kwargs["resume_from_checkpoint"] = args.resume_from_checkpoint

    trainer.train(**train_kwargs)

    # ---- final save ----
    trainer.accelerator.wait_for_everyone()

    if trainer.is_world_process_zero():
        processor.save_pretrained(args.output_dir)

        if args.training_mode == "lora":
            if not hasattr(trainer.model, "merge_and_unload"):
                raise RuntimeError("training_mode=lora but model has no merge_and_unload().")
            merged_model = trainer.model.merge_and_unload()
            merged_model.save_pretrained(
                args.output_dir,
                safe_serialization=args.save_safetensors,
            )
        else:
            trainer.save_model(args.output_dir)

    trainer.accelerator.wait_for_everyone()

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

    print("Done.")


if __name__ == "__main__":
    main()
