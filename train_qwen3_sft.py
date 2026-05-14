"""
Generic TRL SFTTrainer script for text-only Qwen3.

Assumptions about dataset:
- It already has a TRL-compatible text schema, e.g.:
  - "messages" as list[{"role", "content"}]
  - or "prompt" + "completion"
- or it is a Go-Browse pairwise JSONL sample with:
  - current_state
  - candidates: {"gold": ..., "negative": ...}

For conversational datasets, this script enables TRL's assistant-only loss.
Qwen3 chat templates are supported by TRL for assistant-token masking, so no
manual label masking is needed here.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import random
import re
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import SFTConfig, SFTTrainer


def patch_peft_tensor_parallel_compat() -> None:
    """Work around PEFT/Transformers TP symbol skew when not using tensor parallelism."""
    try:
        import transformers.integrations.tensor_parallel as tensor_parallel
    except Exception as exc:
        if os.environ.get("RANK", "0") == "0":
            print(f"[warning] could not inspect Transformers tensor_parallel module: {exc}")
        return

    if hasattr(tensor_parallel, "EmbeddingParallel"):
        return

    # PEFT 0.19 imports EmbeddingParallel unconditionally while Transformers
    # 4.57 handles embeddings through RowwiseParallel. We do not enable TP for
    # this DDP+LoRA run; this alias only lets PEFT's checkpoint loader import.
    if hasattr(tensor_parallel, "RowwiseParallel"):
        tensor_parallel.EmbeddingParallel = tensor_parallel.RowwiseParallel
        if os.environ.get("RANK", "0") == "0":
            print("[compat] aliased tensor_parallel.EmbeddingParallel to RowwiseParallel for PEFT checkpoint loading")


# -------------------------
# Save merged full models per checkpoint save (LoRA)
# -------------------------
class SaveMergedPerSaveCallback(TrainerCallback):
    """
    After Trainer saves a checkpoint, load base+adapter checkpoint on CPU,
    merge LoRA into base, and save a standalone full model.

    Output:
      {output_dir}/merged_checkpoints/epoch-XXX/   (plus tokenizer files for standalone use)
    """

    def __init__(
        self,
        base_model_name: str,
        torch_dtype: torch.dtype,
        save_safetensors: bool,
        tokenizer,
        training_mode: str,
        attn_implementation: str,
    ):
        self.base_model_name = base_model_name
        self.torch_dtype = torch_dtype
        self.save_safetensors = save_safetensors
        self.tokenizer = tokenizer
        self.training_mode = training_mode
        self.attn_implementation = attn_implementation

    def on_save(self, args, state, control, **kwargs):
        # Only run on global rank 0.
        if getattr(args, "process_index", 0) != 0:
            return control

        # Only needed for LoRA. Full FT already saves full weights.
        if self.training_mode != "lora":
            return control

        ckpt_dir = os.path.join(args.output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            return control

        if state.epoch is not None:
            ep = int(round(state.epoch))
            tag = f"epoch-{ep:03d}"
        else:
            tag = f"step-{state.global_step}"

        merged_root = os.path.join(args.output_dir, "merged_checkpoints")
        merged_dir = os.path.join(merged_root, tag)
        if os.path.isfile(os.path.join(merged_dir, "config.json")):
            return control

        os.makedirs(merged_dir, exist_ok=True)

        try:
            base = AutoModelForCausalLM.from_pretrained(
                self.base_model_name,
                torch_dtype=self.torch_dtype,
                attn_implementation=self.attn_implementation,
                device_map="cpu",
                low_cpu_mem_usage=True,
            )
            peft_model = PeftModel.from_pretrained(
                base,
                ckpt_dir,
                device_map="cpu",
            )

            peft_model.eval()
            with torch.no_grad():
                merged = peft_model.merge_and_unload()

            merged.save_pretrained(merged_dir, safe_serialization=self.save_safetensors)
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(merged_dir)

            del merged, peft_model, base
        except Exception as exc:
            print(
                "[warning] failed to save merged LoRA checkpoint "
                f"for {ckpt_dir}: {type(exc).__name__}: {exc}"
            )
        return control


# -------------------------
# Reproducibility
# -------------------------
def setup_deterministic_seed(seed: int = 42) -> None:
    """Set up deterministic training environment for reproducible results."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True, warn_only=True)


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
      - "full": all model weights trainable
      - "lora": freeze base model; train LoRA on attention + MLP
    """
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
        return get_peft_model(model, peft_cfg)

    raise ValueError(f"Unknown training_mode: {training_mode}")


# -------------------------
# Dataset helpers
# -------------------------
PAIRWISE_SYSTEM_PROMPT = (
    "You are evaluating a web browser state transition. Given the user task, "
    "past actions, current accessibility tree, and action that was taken, "
    "choose which candidate accessibility tree is the correct next state. "
    "Respond with only A or B."
)


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... truncated ...]"


def _history_actions(history: list[dict], history_turns: int) -> str:
    actions = []
    for item in history:
        action = item.get("action_to_next") or ""
        if not action:
            action = item.get("action_from_prev") or ""
        if action and (not actions or str(action) != actions[-1]):
            actions.append(str(action))

    if history_turns >= 0:
        actions = actions[-history_turns:]

    if not actions:
        return "None"

    return "\n".join(f"{idx}. {action}" for idx, action in enumerate(actions, start=1))


def _gold_position(pair_id: str) -> str:
    digest = int(hashlib.md5(pair_id.encode()).hexdigest(), 16)
    return "A" if digest % 2 == 0 else "B"


def _extract_choice(text: str) -> str | None:
    stripped = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    match = re.search(r"\b([AB])\b", stripped, flags=re.IGNORECASE)
    if match:
        return match.group(1).upper()
    for char in stripped:
        if char.upper() in {"A", "B"}:
            return char.upper()
    return None


def _pairwise_prompt_and_label(
    raw: dict[str, Any],
    *,
    history_turns: int,
    max_obs_chars: int,
    shuffle_candidate_order: bool,
) -> dict[str, Any] | None:
    try:
        current_state = raw["current_state"]
        candidates = raw["candidates"]
        gold = candidates["gold"]
        negative = candidates["negative"]
    except (KeyError, TypeError):
        return None

    current_obs = current_state.get("obs") or ""
    gold_next_obs = gold.get("next_obs") or ""
    negative_next_obs = negative.get("next_obs") or ""
    if not current_obs or not gold_next_obs or not negative_next_obs:
        return None

    gold_label = _gold_position(str(raw.get("pair_id", ""))) if shuffle_candidate_order else "A"
    if gold_label == "A":
        next_obs_a, next_obs_b = gold_next_obs, negative_next_obs
    else:
        next_obs_a, next_obs_b = negative_next_obs, gold_next_obs

    user_text = "\n\n".join(
        [
            f"User instruction/task:\n{raw.get('goal') or ''}",
            f"History of past actions:\n{_history_actions(raw.get('history') or [], history_turns)}",
            "Current state (full accessibility tree):\n"
            f"{_truncate(current_obs, max_obs_chars)}",
            f"Current taken action:\n{gold.get('action') or ''}",
            "Next states:\n"
            f"A.\n{_truncate(next_obs_a, max_obs_chars)}\n\n"
            f"B.\n{_truncate(next_obs_b, max_obs_chars)}",
            "Which next state is correct given the current taken action? "
            "Answer with only A or B.",
        ]
    )

    prompt_messages = [
        {"role": "system", "content": PAIRWISE_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]

    return {
        "messages": [*prompt_messages, {"role": "assistant", "content": gold_label}],
        "prompt_messages": prompt_messages,
        "correct_answer": gold_label,
        "pair_id": str(raw.get("pair_id", "")),
        "task_id": str(raw.get("task_id", "")),
        "negative_type": negative.get("negative_type") or "unknown",
        "soft_negative": bool(negative.get("soft_negative", False)),
    }


def _looks_like_pairwise_dataset(dataset) -> bool:
    return {"current_state", "candidates"}.issubset(set(dataset.column_names))


def _format_pairwise_dataset(dataset, args):
    def convert(raw):
        row = _pairwise_prompt_and_label(
            raw,
            history_turns=args.history_turns,
            max_obs_chars=args.max_obs_chars,
            shuffle_candidate_order=args.shuffle_candidate_order,
        )
        if row is None:
            return {
                "messages": None,
                "prompt_messages": None,
                "correct_answer": None,
                "pair_id": None,
                "task_id": None,
                "negative_type": None,
                "soft_negative": None,
            }
        return row

    formatted = dataset.map(convert, remove_columns=dataset.column_names)
    return formatted.filter(lambda row: row["messages"] is not None)


def load_dataset_for_split(dataset_name: str, dataset_subset: str | None, dataset_split: str):
    # If dataset_name is a local JSON/JSONL file, load via the json loader.
    if os.path.isfile(dataset_name) and dataset_name.endswith((".jsonl", ".json")):
        return load_dataset(
            "json",
            data_files={"train": dataset_name},
            split=dataset_split,
        )

    return load_dataset(
        dataset_name,
        dataset_subset,
        split=dataset_split,
    )


def prepare_dataset(dataset_name: str, dataset_subset: str | None, dataset_split: str, args):
    dataset = load_dataset_for_split(dataset_name, dataset_subset, dataset_split)

    if args.pairwise_format == "never":
        return dataset, False

    if args.pairwise_format == "always" or _looks_like_pairwise_dataset(dataset):
        return _format_pairwise_dataset(dataset, args), True

    return dataset, False


@torch.no_grad()
def run_choice_eval(model, tokenizer, eval_dataset, args, max_samples: int | None = None) -> dict[str, float]:
    model.eval()
    total = len(eval_dataset) if max_samples is None else min(len(eval_dataset), max_samples)
    correct = 0
    valid = 0

    for idx in range(total):
        row = eval_dataset[idx]
        prompt_messages = row.get("prompt_messages")
        expected = row.get("correct_answer")
        if not prompt_messages or expected not in {"A", "B"}:
            continue

        prompt_text = tokenizer.apply_chat_template(
            prompt_messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        tokenize_kwargs = {"return_tensors": "pt"}
        if args.eval_max_prompt_tokens is not None:
            tokenize_kwargs.update(
                {
                    "truncation": True,
                    "max_length": args.eval_max_prompt_tokens,
                }
            )
        inputs = tokenizer(prompt_text, **tokenize_kwargs).to(model.device)
        prompt_len = inputs["input_ids"].shape[-1]

        generated = model.generate(
            **inputs,
            max_new_tokens=args.eval_max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        completion_ids = generated[0, prompt_len:]
        completion = tokenizer.decode(completion_ids, skip_special_tokens=True)
        predicted = _extract_choice(completion)

        valid += 1
        if predicted == expected:
            correct += 1

    accuracy = correct / valid if valid else 0.0
    return {"accuracy": accuracy, "correct": correct, "total": valid}


# -------------------------
# CLI
# -------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()

    # Data
    p.add_argument("--dataset_name", type=str, required=True)
    p.add_argument("--dataset_split", type=str, default="train")
    p.add_argument("--dataset_subset", type=str, default=None)
    p.add_argument("--eval_dataset_name", type=str, default=None)
    p.add_argument("--eval_dataset_split", type=str, default="train")
    p.add_argument("--eval_dataset_subset", type=str, default=None)
    p.add_argument("--pairwise_format", type=str, choices=["auto", "always", "never"], default="auto")
    p.add_argument(
        "--history_turns",
        type=int,
        default=-1,
        help="Number of past actions to include; -1 includes all available past actions.",
    )
    p.add_argument(
        "--max_obs_chars",
        type=int,
        default=0,
        help="Character cap per accessibility tree in pairwise prompts; 0 keeps the full tree.",
    )
    p.add_argument(
        "--shuffle_candidate_order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Deterministically place gold in A or B by pair_id. Disable only for debugging.",
    )

    # Model
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--attn_impl", type=str, choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")

    # Training mode
    p.add_argument("--training_mode", type=str, choices=["full", "lora"], default="lora")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.0)

    # Precision / memory-speed toggles
    p.add_argument("--precision", type=str, choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--grad_checkpointing", action="store_true")
    p.add_argument(
        "--liger",
        action="store_true",
        help="Apply Liger fused kernels, including fused linear cross entropy for long-context memory savings.",
    )

    # Schedule / optimization
    p.add_argument("--num_train_epochs", type=float, default=1)
    p.add_argument("--max_steps", type=int, default=-1)  # -1 means "disabled"
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)

    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--lr_scheduler_type", type=str, default="cosine")
    p.add_argument("--optim", type=str, default="adamw_8bit")
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # Sequence / loss handling
    p.add_argument("--max_length", type=int, default=None)
    p.add_argument(
        "--assistant_only_loss",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute loss only on assistant turns for conversational datasets.",
    )

    # Logging
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--report_to", type=str, default="none")  # "wandb", "tensorboard", "none"
    p.add_argument("--eval_strategy", type=str, choices=["no", "steps", "epoch"], default="no")
    p.add_argument("--eval_steps", type=int, default=None)
    p.add_argument("--per_device_eval_batch_size", type=int, default=None)
    p.add_argument(
        "--choice_eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Run exact-match A/B generation eval after training when an eval pairwise dataset is provided.",
    )
    p.add_argument("--choice_eval_max_samples", type=int, default=None)
    p.add_argument("--eval_max_new_tokens", type=int, default=2)
    p.add_argument(
        "--eval_max_prompt_tokens",
        type=int,
        default=None,
        help="Optional token cap for exact-match generation eval prompts.",
    )

    # Checkpointing / saving
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--save_strategy", type=str, choices=["no", "steps", "epoch"], default="no")
    p.add_argument("--save_steps", type=int, default=None)
    p.add_argument("--save_total_limit", type=int, default=None)
    p.add_argument("--save_only_model", action="store_true")
    p.add_argument("--save_safetensors", action="store_true")
    p.add_argument(
        "--merge_lora_checkpoints_on_save",
        action="store_true",
        help="Also write full merged LoRA checkpoints on each save. Disabled by default because it is slow and optional.",
    )
    p.add_argument("--resume_from_checkpoint", type=str, default=None)

    # Reproducibility
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    patch_peft_tensor_parallel_compat()
    setup_deterministic_seed(args.seed)

    train_dataset, train_is_pairwise = prepare_dataset(
        args.dataset_name,
        args.dataset_subset,
        args.dataset_split,
        args,
    )
    eval_dataset = None
    eval_is_pairwise = False
    if args.eval_dataset_name:
        eval_dataset, eval_is_pairwise = prepare_dataset(
            args.eval_dataset_name,
            args.eval_dataset_subset,
            args.eval_dataset_split,
            args,
        )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
        bf16 = True
    else:
        torch_dtype = torch.float32
        bf16 = False

    # Important for Accelerate/DDP: do not use device_map="auto" here.
    model = AutoModelForCausalLM.from_pretrained(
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

    sft_args = SFTConfig(
        output_dir=args.output_dir,
        remove_unused_columns=True,
        # schedule
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,  # takes precedence over num_train_epochs
        # batch / accumulation
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        # optimizer / scheduler
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        optim=args.optim,
        # grad clipping
        max_grad_norm=args.max_grad_norm,
        # mixed precision
        bf16=bf16,
        fp16=False,
        gradient_checkpointing=args.grad_checkpointing,
        # text sequence handling
        max_length=args.max_length,
        assistant_only_loss=args.assistant_only_loss,
        use_liger_kernel=args.liger,
        liger_kernel_config={"fused_linear_cross_entropy": True} if args.liger else None,
        disable_tqdm=False,
        # logging
        logging_steps=args.logging_steps,
        report_to="none" if args.report_to == "none" else args.report_to,
        eval_strategy=args.eval_strategy,
        eval_steps=args.eval_steps,
        per_device_eval_batch_size=args.per_device_eval_batch_size or args.per_device_train_batch_size,
        # checkpointing
        save_strategy=args.save_strategy,
        save_steps=args.save_steps if args.save_steps is not None else 500,
        save_total_limit=args.save_total_limit,
        save_only_model=args.save_only_model,
        save_safetensors=args.save_safetensors,
        # reproducibility
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    if args.merge_lora_checkpoints_on_save:
        trainer.add_callback(
            SaveMergedPerSaveCallback(
                base_model_name=args.model_name,
                torch_dtype=torch_dtype,
                save_safetensors=args.save_safetensors,
                tokenizer=tokenizer,
                training_mode=args.training_mode,
                attn_implementation=args.attn_impl,
            )
        )

    if trainer.is_world_process_zero():
        print(f"[config] train_pairwise_format={train_is_pairwise}")
        print(f"[config] eval_pairwise_format={eval_is_pairwise}")
        print(f"[config] shuffle_candidate_order={args.shuffle_candidate_order}")
        print(f"[config] assistant_only_loss={args.assistant_only_loss}")
        print(f"[config] lr_scheduler_type={args.lr_scheduler_type}, warmup_ratio={args.warmup_ratio}")
        if args.merge_lora_checkpoints_on_save:
            print(f"[config] merged full checkpoints -> {os.path.join(args.output_dir, 'merged_checkpoints')}")
        else:
            print("[config] merged full checkpoints disabled; saving LoRA/trainer checkpoints only")

    train_kwargs = {}
    if args.resume_from_checkpoint:
        train_kwargs["resume_from_checkpoint"] = args.resume_from_checkpoint

    trainer.train(**train_kwargs)
    trainer.accelerator.wait_for_everyone()

    if (
        args.choice_eval
        and eval_dataset is not None
        and eval_is_pairwise
        and trainer.is_world_process_zero()
    ):
        unwrapped_model = trainer.accelerator.unwrap_model(trainer.model)
        metrics = run_choice_eval(
            unwrapped_model,
            tokenizer,
            eval_dataset,
            args,
            max_samples=args.choice_eval_max_samples,
        )
        print(
            "[choice_eval] "
            f"accuracy={metrics['accuracy']:.4f} "
            f"correct={int(metrics['correct'])} total={int(metrics['total'])}"
        )

    # Final save remains disabled because this script is set up to save per checkpoint.
    # Use --save_strategy epoch or --save_strategy steps to emit checkpoints.
    print("Done.")


if __name__ == "__main__":
    main()
