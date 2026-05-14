"""
Generic TRL SFTTrainer script for Qwen3-VL (assumes dataset already in TRL VLM format).

Assumptions about dataset:
- It already has the correct TRL schema, e.g.:
  - "images": list of images (PIL or datasets Image feature)
  - and either:
      - ("prompt" + "completion") as list[{"role","content"}]
    or - "messages" as list[{"role","content"}]
"""

from __future__ import annotations

import argparse
import os
import random
from typing import List, Optional

import numpy as np
import torch
import torch.distributed as dist
from datasets import load_dataset, load_from_disk
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from liger_kernel.transformers import apply_liger_kernel_to_qwen3_vl


from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer


# -------------------------
# Reproducibility
# -------------------------
def setup_deterministic_seed(seed: int = 42) -> None:
    """
    Set up deterministic training environment for reproducible results.
    """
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
      - "full": ViT+bridge frozen; LLM fully trainable
      - "lora": freeze everything; LoRA on LLM attention + MLP
    """
    # Always freeze vision stack
    for p in model.model.visual.parameters():
        p.requires_grad = False

    if training_mode == "full":
        # Leave LLM trainable (default). Nothing else to do.
        #model.gradient_checkpointing_enable() # to debug
        return model

    if training_mode == "lora":
        #model.gradient_checkpointing_disable() # to debug
        # Freeze everything first
        for p in model.parameters():
            p.requires_grad = False

        # LoRA on attention + MLP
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
        default="You are a web agent world model. You are given a task of predicting a general description of the next state"
                " given the current state, user instruction, past actions, and the current action.",
        help="System prompt to prepend to every example if one is not already present. "
             "Example: 'You are a GUI agent. You are given a task and a screenshot of the screen. "
             "You need to perform a series of pyautogui actions to complete the task.'",
    ),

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

    # Schedule / optimization
    p.add_argument("--num_train_epochs", type=float, default=1)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--per_device_train_batch_size", type=int, default=2)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)

    p.add_argument("--learning_rate", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.0)
    p.add_argument("--warmup_steps", type=int, default=0)
    p.add_argument("--lr_scheduler_type", type=str, default="linear")
    p.add_argument("--optim", type=str, default="adamw_8bit")
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    # Logging
    p.add_argument("--logging_steps", type=int, default=10)
    p.add_argument("--report_to", type=str, default="none")  # "wandb", "tensorboard", "none"

    # Checkpointing / saving
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--save_strategy", type=str, choices=["no", "steps", "epoch"], default="no")
    p.add_argument("--save_only_model", action="store_true")
    p.add_argument("--save_safetensors", action="store_true")
    p.add_argument("--resume_from_checkpoint", type=str, default=None)

    # Reproducibility
    p.add_argument("--seed", type=int, default=42)

    return p.parse_args()

def mask_non_assistant_labels(
    input_ids: torch.Tensor, labels: torch.Tensor, processor
) -> torch.Tensor:
    """
    Set labels to -100 for every token that is NOT part of an assistant turn.
    Detects assistant turns by scanning for the pattern:
        <|im_start|> assistant\\n ... <|im_end|>
    All system/user tokens (and image placeholder tokens) are masked out so
    the loss is only computed over the model's own generated text.
    """
    tokenizer = processor.tokenizer
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id   = tokenizer.convert_tokens_to_ids("<|im_end|>")
    # Encode "assistant\n" without adding BOS/EOS so we get the bare sub-tokens
    assistant_header = tokenizer.encode("assistant\n", add_special_tokens=False)

    masked = labels.clone()

    for b in range(input_ids.shape[0]):
        ids = input_ids[b].tolist()
        # Start by masking the entire sequence
        keep = torch.zeros(len(ids), dtype=torch.bool, device=labels.device)

        i = 0
        while i < len(ids):
            if ids[i] == im_start_id:
                # Check whether the tokens immediately after spell "assistant\n"
                nxt = ids[i + 1 : i + 1 + len(assistant_header)]
                if nxt == assistant_header:
                    # The assistant's actual content starts after the header
                    content_start = i + 1 + len(assistant_header)
                    # Scan forward to the matching <|im_end|>
                    content_end = content_start
                    while content_end < len(ids) and ids[content_end] != im_end_id:
                        content_end += 1
                    keep[content_start:content_end] = True
                    i = content_end + 1
                    continue
            i += 1

        # Overwrite labels: non-assistant positions → -100
        masked[b][~keep] = -100

    return masked


class LigerCompatibleSFTTrainer(SFTTrainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        # Mask non-assistant tokens before computing loss so the model only
        # learns from its own generated text (system/user turns → -100).
        # We do this manually because TRL's assistant_only_loss=True is not
        # supported for VLMs.
        if "labels" in inputs and "input_ids" in inputs:
            inputs = dict(inputs)  # shallow copy so we don't mutate the original
            inputs["labels"] = mask_non_assistant_labels(
                inputs["input_ids"], inputs["labels"], self.processing_class
            )

        # Call grandparent (Trainer.compute_loss) directly, skipping TRL's
        # entropy_from_logits call which breaks when liger sets logits=None
        from transformers import Trainer
        return Trainer.compute_loss(
            self, model, inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch
        )

def main() -> None:
    args = parse_args()
    setup_deterministic_seed(args.seed)
    
    apply_liger_kernel_to_qwen3_vl(
        fused_linear_cross_entropy=True,  # this is the key fix for your OOM
    )

    # ---- dataset (assumes already in correct TRL format) ----
    # Support both HF Hub datasets and local DatasetDict saved with save_to_disk()
    if os.path.isdir(args.dataset_name):
        ds = load_from_disk(args.dataset_name)
        # Check if it's a DatasetDict or a plain Dataset
        if hasattr(ds, 'keys'):  # It's a DatasetDict
            train_dataset = ds[args.dataset_split]
        else:  # It's a plain Dataset
            train_dataset = ds
    else:
        train_dataset = load_dataset(
            args.dataset_name,
            args.dataset_subset,
            split=args.dataset_split,
        )

    # ---- inject system prompt if requested ----
    if args.system_prompt:
        system_msg = {"role": "system", "content": [{"type": "text", "text": args.system_prompt}]}

        def _prepend_system(example):
            # Support both "messages" and "prompt"+"completion" TRL schemas
            for key in ("messages", "prompt"):
                if key in example and isinstance(example[key], list) and len(example[key]) > 0:
                    if example[key][0].get("role") != "system":
                        example[key] = [system_msg] + example[key]
            return example

        train_dataset = train_dataset.map(_prepend_system)

    # ---- processor (explicit for robustness) ----
    processor = AutoProcessor.from_pretrained(args.model_name)
    processor.tokenizer.padding_side = "right"

    # ---- precision ----
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
        bf16 = True
    else:
        torch_dtype = torch.float32
        bf16 = False

    # ---- model ----
    # Important for Accelerate/DDP: do NOT use device_map="auto" here.
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=torch_dtype,
        attn_implementation=args.attn_impl,
    )

    # No need to enable cache; training only
    if hasattr(model, "config"):
        model.config.use_cache = False

    # ---- training mode (full vs lora) ----
    model = configure_training_mode(
        training_mode=args.training_mode,
        model=model,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    # ---- grad checkpointing ---- # to debug
    # if not args.grad_checkpointing:
    #     model.gradient_checkpointing_disable()

    # ---- trainer args ----
    sft_args = SFTConfig(
        output_dir=args.output_dir,
        remove_unused_columns=False,

        # schedule
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps if args.max_steps is not None else -1,  # -1 means use num_train_epochs

        # batch / accumulation; Effective global batch ≈ batch_per_gpu * num_gpus * grad_accum
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,

        # optimizer / scheduler
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        optim=args.optim,

        # grad clipping
        max_grad_norm=args.max_grad_norm,

        # mixed precision
        bf16=bf16,
        fp16=False,

        gradient_checkpointing=args.grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        # VLM sequence handling
        max_length=None,
        packing=False,

        # Disable entropy logging (incompatible with Liger Kernel's fused cross-entropy)
        # Liger sets outputs.logits=None to save memory, but TRL tries to compute entropy from logits
        log_on_each_node=False,  # Reduce logging overhead
        disable_tqdm=False,

        # logging once every effective global batch
        logging_steps=args.logging_steps,
        report_to=None if args.report_to == "none" else args.report_to,

        # checkpointing
        save_strategy=args.save_strategy,
        save_only_model=args.save_only_model,

        # reproducibility
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = LigerCompatibleSFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_dataset,
        processing_class=processor,
    )

    train_kwargs = {}
    if args.resume_from_checkpoint:
        train_kwargs["resume_from_checkpoint"] = args.resume_from_checkpoint

    trainer.train(**train_kwargs)

    # ---- final save (single output_dir for both full and lora) ----
    # Make sure all processes finished training before saving
    trainer.accelerator.wait_for_everyone()

    if trainer.is_world_process_zero():
        # Always save processor/tokenizer config
        processor.save_pretrained(args.output_dir)

        if args.training_mode == "lora":
            # Merge LoRA into base model weights and save a standalone checkpoint to output_dir
            if not hasattr(trainer.model, "merge_and_unload"):
                raise RuntimeError("training_mode=lora but model has no merge_and_unload().")

            merged_model = trainer.model.merge_and_unload()
            merged_model.save_pretrained(
                args.output_dir,
                safe_serialization=args.save_safetensors,
            )
        else:
            # Full fine-tune: standard Trainer save (main-process-only internally)
            trainer.save_model(args.output_dir)

    trainer.accelerator.wait_for_everyone()

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()

    print("Done.")


if __name__ == "__main__":
    main()