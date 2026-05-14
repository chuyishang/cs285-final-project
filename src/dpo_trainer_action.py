"""DPO baseline for Go-Browse action-choice preference data.

Input schema matches scripts/build_go_browse_action_rm_dataset.py:
  instruction, past_actions, current_state, candidate_actions: {"A": ..., "B": ...}, label: "A"/"B"

The model learns a minimal single-token response:
  A or B
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from datasets import Dataset, load_dataset, load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


SYSTEM_PROMPT = (
    "You are a web browser action evaluator. Given the current page state, past actions, "
    "task instruction, and two candidate actions (A and B), choose the candidate action "
    "that best advances the task.\n\n"
    "Respond with exactly one token: A or B."
)


def apply_chat_template_no_thinking(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if "enable_thinking" in str(getattr(tokenizer, "chat_template", "")):
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs)


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... truncated ...]"


def _format_past_actions(actions: Any) -> str:
    if not actions:
        return "(none)"
    if isinstance(actions, np.ndarray):
        actions = actions.tolist()
    if not isinstance(actions, list):
        return str(actions)
    values: list[str] = []
    for action in actions:
        if isinstance(action, dict):
            text = action.get("action") or action.get("action_to_next") or str(action)
        else:
            text = str(action)
        if text and (not values or text != values[-1]):
            values.append(text)
    if not values:
        return "(none)"
    return "\n".join(f"{idx + 1}. {action}" for idx, action in enumerate(values))


def build_user_message(raw: dict[str, Any], max_obs_chars: int) -> str | None:
    current_state = raw.get("current_state")
    candidate_actions = raw.get("candidate_actions")
    if not isinstance(current_state, dict) or not isinstance(candidate_actions, dict):
        return None
    action_a = str(candidate_actions.get("A") or "").strip()
    action_b = str(candidate_actions.get("B") or "").strip()
    if not action_a or not action_b:
        return None
    obs = (
        current_state.get("axtree")
        or current_state.get("axtree_visible")
        or current_state.get("axtree_raw")
        or ""
    )
    parts = [
        f"Task instruction:\n{raw.get('instruction') or ''}",
        f"Past actions:\n{_format_past_actions(raw.get('past_actions') or [])}",
    ]
    current_url = current_state.get("url")
    if current_url:
        parts.append(f"Current URL:\n{current_url}")
    if obs:
        parts.append(f"Current page state (accessibility tree):\n{_truncate(str(obs), max_obs_chars)}")
    parts.extend(
        [
            f"Candidate action A: {action_a}",
            f"Candidate action B: {action_b}",
            "Choose the better candidate action. Respond with exactly one token: A or B.",
        ]
    )
    return "\n\n".join(parts)


def format_prompt(tokenizer: Any, user_text: str, use_chat_template: bool) -> str:
    if not use_chat_template:
        return f"{SYSTEM_PROMPT}\n\n{user_text}\n\nAssistant:"
    try:
        return apply_chat_template_no_thinking(
            tokenizer,
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_text},
            ],
            add_generation_prompt=True,
        )
    except Exception:
        return f"{SYSTEM_PROMPT}\n\n{user_text}\n\nAssistant:"


def format_completion(label: str) -> str:
    return label


def convert_row(raw: dict[str, Any], tokenizer: Any, max_obs_chars: int, use_chat_template: bool) -> dict[str, Any] | None:
    label = str(raw.get("label") or raw.get("answer") or "").strip().upper()
    if label not in {"A", "B"}:
        return None
    user_text = build_user_message(raw, max_obs_chars)
    if user_text is None:
        return None
    rejected_label = "B" if label == "A" else "A"
    return {
        "prompt": format_prompt(tokenizer, user_text, use_chat_template),
        "chosen": format_completion(label),
        "rejected": format_completion(rejected_label),
        "sample_id": str(raw.get("sample_id", "")),
        "task_id": str(raw.get("task_id", "")),
        "negative_type": str(raw.get("negative_type", "unknown")),
    }


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def load_raw_dataset(path_or_name: str, split: str, subset: str | None) -> Dataset:
    path = Path(path_or_name)
    if path.is_file() and path.suffix == ".jsonl":
        return Dataset.from_list(read_jsonl([path]))
    if path.is_dir():
        jsonl_files = sorted(path.glob("*.jsonl"))
        if jsonl_files:
            return Dataset.from_list(read_jsonl(jsonl_files))
        ds = load_from_disk(str(path))
        return ds[split] if hasattr(ds, "keys") else ds
    return load_dataset(path_or_name, subset, split=split)


def make_dpo_dataset(
    path_or_name: str,
    split: str,
    subset: str | None,
    tokenizer: Any,
    max_obs_chars: int,
    use_chat_template: bool,
    limit_samples: int | None,
) -> Dataset:
    raw_dataset = load_raw_dataset(path_or_name, split, subset)
    rows: list[dict[str, Any]] = []
    for raw in raw_dataset:
        row = convert_row(dict(raw), tokenizer, max_obs_chars, use_chat_template)
        if row is None:
            continue
        rows.append(row)
        if limit_samples is not None and len(rows) >= limit_samples:
            break
    if not rows:
        raise ValueError(f"No usable DPO samples found in {path_or_name}")
    return Dataset.from_list(rows)


def configure_training_mode(
    model: torch.nn.Module,
    training_mode: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
) -> torch.nn.Module:
    if training_mode == "full":
        return model
    if training_mode != "lora":
        raise ValueError(f"Unknown training_mode: {training_mode}")
    for param in model.parameters():
        param.requires_grad = False
    peft_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
    )
    return get_peft_model(model, peft_cfg)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DPO baseline for Go-Browse action-choice data.")
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--dataset_split", default="train")
    parser.add_argument("--dataset_subset", default=None)
    parser.add_argument("--eval_dataset_name", default=None)
    parser.add_argument("--eval_dataset_split", default="train")
    parser.add_argument("--eval_dataset_subset", default=None)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--attn_impl", choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")
    parser.add_argument("--training_mode", choices=["full", "lora"], default="lora")
    parser.add_argument("--lora_r", type=int, default=64)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--grad_checkpointing", action="store_true")
    parser.add_argument("--max_obs_chars", type=int, default=6000)
    parser.add_argument("--max_prompt_length", type=int, default=8192)
    parser.add_argument("--max_length", type=int, default=8448)
    parser.add_argument("--use_chat_template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--lr_scheduler_type", default="cosine")
    parser.add_argument("--optim", default="adamw_8bit")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_strategy", choices=["no", "steps", "epoch"], default="no")
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--save_strategy", choices=["no", "steps", "epoch"], default="epoch")
    parser.add_argument("--save_safetensors", action="store_true")
    parser.add_argument("--save_only_model", action="store_true")
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit_train_samples", type=int, default=None)
    parser.add_argument("--limit_eval_samples", type=int, default=None)
    parser.add_argument("--skip_final_save", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    setup_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "left"
    tokenizer.model_max_length = args.max_prompt_length
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = make_dpo_dataset(
        args.dataset_name,
        args.dataset_split,
        args.dataset_subset,
        tokenizer,
        args.max_obs_chars,
        args.use_chat_template,
        args.limit_train_samples,
    )
    eval_dataset = None
    if args.eval_dataset_name:
        eval_dataset = make_dpo_dataset(
            args.eval_dataset_name,
            args.eval_dataset_split,
            args.eval_dataset_subset,
            tokenizer,
            args.max_obs_chars,
            args.use_chat_template,
            args.limit_eval_samples,
        )
    print(f"Training DPO on {len(train_dataset)} samples.")
    if eval_dataset is not None:
        print(f"Evaluating on {len(eval_dataset)} samples.")

    torch_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
        attn_implementation=args.attn_impl,
    )
    if hasattr(model, "config"):
        model.config.use_cache = False
    model = configure_training_mode(model, args.training_mode, args.lora_r, args.lora_alpha, args.lora_dropout)
    if args.grad_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    dpo_kwargs = {
        "output_dir": args.output_dir,
        "remove_unused_columns": False,
        "beta": args.beta,
        "max_length": args.max_length,
        "max_prompt_length": args.max_prompt_length,
        "num_train_epochs": args.num_train_epochs,
        "max_steps": args.max_steps if args.max_steps is not None else -1,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "per_device_eval_batch_size": args.per_device_eval_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": args.lr_scheduler_type,
        "optim": args.optim,
        "max_grad_norm": args.max_grad_norm,
        "bf16": args.precision == "bf16",
        "fp16": False,
        "gradient_checkpointing": args.grad_checkpointing,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "logging_steps": args.logging_steps,
        "report_to": "none" if args.report_to == "none" else args.report_to,
        "eval_strategy": args.eval_strategy,
        "eval_steps": args.eval_steps,
        "save_strategy": args.save_strategy,
        "save_safetensors": args.save_safetensors,
        "save_only_model": args.save_only_model,
        "seed": args.seed,
        "data_seed": args.seed,
    }
    supported_dpo_args = set(inspect.signature(DPOConfig.__init__).parameters)
    unsupported_dpo_args = sorted(k for k in dpo_kwargs if k not in supported_dpo_args)
    if unsupported_dpo_args:
        print(f"Dropping unsupported DPOConfig args for installed TRL: {unsupported_dpo_args}")
        dpo_kwargs = {k: v for k, v in dpo_kwargs.items() if k in supported_dpo_args}
    dpo_args = DPOConfig(**dpo_kwargs)

    trainer_kwargs = {
        "model": model,
        "ref_model": None,
        "args": dpo_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
    }
    trainer_params = set(inspect.signature(DPOTrainer.__init__).parameters)
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
    trainer = DPOTrainer(**trainer_kwargs)

    train_kwargs: dict[str, Any] = {}
    if args.resume_from_checkpoint:
        train_kwargs["resume_from_checkpoint"] = args.resume_from_checkpoint
    trainer.train(**train_kwargs)

    trainer.accelerator.wait_for_everyone()
    if trainer.is_world_process_zero() and not args.skip_final_save:
        tokenizer.save_pretrained(args.output_dir)
        if args.training_mode == "lora":
            if not hasattr(trainer.model, "merge_and_unload"):
                raise RuntimeError("training_mode=lora but model has no merge_and_unload().")
            merged_model = trainer.model.merge_and_unload()
            merged_model.save_pretrained(args.output_dir, safe_serialization=args.save_safetensors)
        else:
            trainer.save_model(args.output_dir)
    trainer.accelerator.wait_for_everyone()

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    print("Done.")


if __name__ == "__main__":
    main()
