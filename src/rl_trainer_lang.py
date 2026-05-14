"""
rl_trainer_lang.py — GRPO trainer for language-only world-model next-state prediction.

Dataset: .jsonl files with schema:
  pair_id, task_id, goal, domain, step_index, history, current_state,
  candidates: { gold: { action, next_obs, ... },
                negative: { action, next_obs, ... } }

Training pipeline (mirrors eval_world_model.py generative mode):
  1. Model sees ONLY the current state and action (no candidates).
  2. Model predicts the next page state:
       <predicted_state>...</predicted_state>
  3. GPT-4o judge compares the prediction against both candidates and
     selects which one better matches — reward = 1.0 if it picks gold.

Rewards:
  - format_reward:     1.0 if <predicted_state> is present and non-empty
  - gpt_judge_reward:  1.0 if GPT-4o judge selects the gold candidate

Note on API concurrency: with distributed training across N GPUs, each process
runs reward functions independently, multiplying API calls by N. Use
--judge_max_concurrent to tune per-process concurrency against your OpenAI tier.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import pyarrow.parquet as pq
import pyarrow as pa
from datasets import Dataset, load_dataset, load_from_disk
from openai import APIError, OpenAI, RateLimitError
from transformers import AutoModelForCausalLM, AutoTokenizer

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
# System prompts  (copied verbatim from eval_world_model.py)
# -------------------------
SYSTEM_PROMPT_GENERATIVE = (
    "You are a web browser world model. "
    "Given the current page state (as an accessibility tree), prior action history "
    "(when provided), and an action that was performed, predict what the next page "
    "state would look like. Use the history to understand the broader context of "
    "the task, but focus on the effect of the most recent action. "
    "Do not hedge — commit to a specific prediction.\n\n"
    "Respond in this exact format:\n"
    "<predicted_state>Your prediction of the next page state</predicted_state>"
)

SYSTEM_PROMPT_GPT_JUDGE = (
    "You are evaluating web browser state predictions. "
    "You will be shown a predicted next page state and two candidate actual next "
    "states (as accessibility trees). Determine which candidate better matches "
    "the predicted state.\n\n"
    "Respond in this exact format:\n"
    "<answer>A or B</answer>"
)

_REQUIRED_TAGS = ("predicted_state",)


# -------------------------
# Prompt helpers  (copied verbatim from eval_world_model.py)
# -------------------------
def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... truncated ...]"


def _history_block(history: list[dict], history_turns: int) -> str | None:
    if not history or history_turns <= 0:
        return None
    lines = []
    for h in history[-history_turns:]:
        action = h.get("action_to_next") or h.get("action_from_prev") or ""
        entry = f"  URL: {h.get('url', '')}"
        if action:
            entry += f"\n  Action: {action}"
        lines.append(entry)
    return "Action history (most recent last):\n" + "\n---\n".join(lines)


def build_generative_user_message(
    action: str,
    current_obs: str | None,
    goal: str | None,
    history: list[dict] | None,
    history_turns: int,
    max_obs_chars: int,
) -> str:
    """Stage-1 prompt: current state + action only, no candidates."""
    parts: list[str] = []

    if goal:
        parts.append(f"Task goal: {goal}")

    hist = _history_block(history or [], history_turns)
    if hist:
        parts.append(hist)

    if current_obs:
        parts.append(
            f"Current page state (accessibility tree):\n"
            f"{_truncate(current_obs, max_obs_chars)}"
        )

    parts.append(f"Action performed: {action}")
    parts.append("Predict the next page state after this action.")

    return "\n\n".join(parts)


def build_judge_user_message(
    predicted_state: str,
    next_obs_a: str,
    next_obs_b: str,
    max_obs_chars: int,
) -> str:
    """Stage-2 prompt: GPT-4o compares prediction against both candidates."""
    parts = [
        f"Predicted next state:\n{_truncate(predicted_state, max_obs_chars)}",
        f"Candidate A (next state accessibility tree):\n{_truncate(next_obs_a, max_obs_chars)}",
        f"Candidate B (next state accessibility tree):\n{_truncate(next_obs_b, max_obs_chars)}",
        "Which candidate (A or B) better matches the predicted state?",
    ]
    return "\n\n".join(parts)


# -------------------------
# Gold position assignment  (mirrors eval_world_model.py)
# -------------------------
def gold_position(pair_id: str) -> str:
    digest = int(hashlib.md5(pair_id.encode()).hexdigest(), 16)
    return "A" if digest % 2 == 0 else "B"


# -------------------------
# Example extraction  (mirrors eval_world_model.py)
# -------------------------
def extract_example(raw: dict) -> dict | None:
    try:
        candidates = raw["candidates"]
        gold = candidates["gold"]
        negative = candidates["negative"]
        current_state = raw["current_state"]
    except (KeyError, TypeError):
        return None

    action = gold.get("action") or ""
    gold_next_obs = gold.get("next_obs") or ""
    neg_next_obs = negative.get("next_obs") or ""

    if not gold_next_obs or not neg_next_obs:
        return None

    pos = gold_position(str(raw.get("pair_id", "")))
    if pos == "A":
        next_obs_a, next_obs_b, label = gold_next_obs, neg_next_obs, "A"
    else:
        next_obs_a, next_obs_b, label = neg_next_obs, gold_next_obs, "B"

    return {
        "pair_id": raw.get("pair_id", ""),
        "task_id": raw.get("task_id", ""),
        "goal": raw.get("goal") or None,
        "domain": raw.get("domain") or None,
        "step_index": raw.get("step_index"),
        "action": action,
        "current_obs": current_state.get("obs") or None,
        "history": raw.get("history") or [],
        "next_obs_a": next_obs_a,
        "next_obs_b": next_obs_b,
        "label": label,
        "negative_type": negative.get("negative_type") or "unknown",
        "soft_negative": bool(negative.get("soft_negative", False)),
    }


# -------------------------
# Dataset → GRPO format
# -------------------------
_GRPO_SENTINEL = {
    "prompt": None, "correct_answer": None, "next_obs_a": None,
    "next_obs_b": None, "pair_id": None, "negative_type": None, "soft_negative": None,
}


def build_grpo_row(
    raw: dict,
    history_turns: int,
    max_obs_chars: int,
) -> dict | None:
    ex = extract_example(raw)
    if ex is None:
        return None

    user_text = build_generative_user_message(
        action=ex["action"],
        current_obs=ex["current_obs"],
        goal=ex["goal"],
        history=ex["history"],
        history_turns=history_turns,
        max_obs_chars=max_obs_chars,
    )

    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT_GENERATIVE},
            {"role": "user", "content": user_text},
        ],
        "correct_answer": ex["label"],
        # Kept as dataset columns so TRL passes them to reward functions as kwargs.
        # Candidates are NOT shown to the model during generation.
        "next_obs_a": ex["next_obs_a"],
        "next_obs_b": ex["next_obs_b"],
        "pair_id": ex["pair_id"],
        "negative_type": ex["negative_type"],
        "soft_negative": ex["soft_negative"],
    }


# -------------------------
# Response parsing
# -------------------------
def _extract_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = []
        for msg in completion:
            content = msg.get("content", "") if isinstance(msg, dict) else str(msg)
            if isinstance(content, list):
                parts.extend(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict) and block.get("type") == "text"
                )
            else:
                parts.append(str(content))
        return "\n".join(parts)
    return str(completion)


def _parse_response(response: str) -> dict[str, str]:
    text = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL).strip()
    if not text:
        text = response.strip()
    parsed: dict[str, str] = {}
    for tag in _REQUIRED_TAGS:
        m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
        parsed[tag] = m.group(1).strip() if m else ""
    return parsed


# -------------------------
# Reward functions
# -------------------------
def format_reward(completions: list[Any], **_: Any) -> list[float]:
    """1.0 if <predicted_state> tag is present and non-empty, else 0.0."""
    rewards: list[float] = []
    for completion in completions:
        parsed = _parse_response(_extract_text(completion))
        score = sum(bool(v) for v in parsed.values()) / len(_REQUIRED_TAGS)
        rewards.append(score)
    return rewards


def _call_judge_with_retry(
    client: OpenAI,
    predicted_state: str,
    obs_a: str,
    obs_b: str,
    judge_model: str,
    max_obs_chars: int,
    max_retries: int = 6,
) -> str | None:
    """Call GPT-4o judge; return 'A', 'B', or None on parse/API failure."""
    if not predicted_state:
        return None

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_GPT_JUDGE},
        {"role": "user", "content": build_judge_user_message(
            predicted_state=predicted_state,
            next_obs_a=obs_a,
            next_obs_b=obs_b,
            max_obs_chars=max_obs_chars,
        )},
    ]

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=judge_model,
                messages=messages,
                max_tokens=64,
                temperature=0.0,
            )
            raw = response.choices[0].message.content or ""
            m = re.search(r"<answer>(.*?)</answer>", raw, re.DOTALL | re.IGNORECASE)
            raw_answer = m.group(1).strip() if m else ""
            m2 = re.search(r"\b([AB])\b", raw_answer, re.IGNORECASE)
            return m2.group(1).upper() if m2 else None
        except RateLimitError:
            time.sleep(2 ** attempt)
        except APIError as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)
            else:
                print(f"[judge] APIError after {max_retries} attempts: {e}")
                return None

    return None


def make_gpt_judge_reward(
    client: OpenAI,
    judge_model: str,
    max_obs_chars: int,
    max_concurrent: int,
) -> Any:
    """
    Return a TRL-compatible reward function that uses GPT-4o as a matching judge.

    The returned callable is closed over the OpenAI client and config so it can
    be passed directly to GRPOTrainer.reward_funcs.

    TRL passes each non-prompt dataset column as a kwarg whose value is a list
    of length (batch_size * num_generations). next_obs_a / next_obs_b arrive
    this way and are forwarded to the judge for each completion.

    Concurrency: judge calls for a batch are dispatched in parallel up to
    max_concurrent. RateLimitError is retried with exponential back-off.
    With N GPU processes, total concurrent calls = N * max_concurrent.
    """
    semaphore = threading.Semaphore(max_concurrent)
    pool = ThreadPoolExecutor(max_workers=max_concurrent)

    def _bounded_call(predicted_state: str, obs_a: str, obs_b: str) -> str | None:
        with semaphore:
            return _call_judge_with_retry(
                client, predicted_state, obs_a, obs_b, judge_model, max_obs_chars
            )

    def gpt_judge_reward(
        completions: list[Any],
        correct_answer: list[str],
        next_obs_a: list[str],
        next_obs_b: list[str],
        **_: Any,
    ) -> list[float]:
        predicted_states = [
            _parse_response(_extract_text(c)).get("predicted_state", "")
            for c in completions
        ]

        futures = [
            pool.submit(_bounded_call, ps, oa, ob)
            for ps, oa, ob in zip(predicted_states, next_obs_a, next_obs_b)
        ]
        predictions = [f.result() for f in futures]

        return [
            1.0 if pred == expected.upper() else 0.0
            for pred, expected in zip(predictions, correct_answer)
        ]

    gpt_judge_reward.__name__ = "gpt_judge_reward"
    return gpt_judge_reward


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
# CLI
# -------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GRPO language-only trainer for world-model next-state prediction."
    )

    # Data
    p.add_argument("--dataset_name", type=str, required=True,
                   help="Path to a .jsonl file, dir of .jsonl files, or HF dataset name.")
    p.add_argument("--dataset_split", type=str, default="train")
    p.add_argument("--dataset_subset", type=str, default=None)

    # Prompt construction
    p.add_argument("--history_turns", type=int, default=0,
                   help="Number of history steps to include in the prompt (0 = none).")
    p.add_argument("--max_obs_chars", type=int, default=4000,
                   help="Max characters per accessibility tree string.")
    p.add_argument("--exclude_soft_negatives", action="store_true",
                   help="Skip training examples where negative.soft_negative is True.")

    # Model
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--attn_impl", type=str,
                   choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")

    # Training mode
    p.add_argument("--training_mode", type=str, choices=["full", "lora"], default="lora")
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.0)

    # Precision / memory
    p.add_argument("--precision", type=str, choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--grad_checkpointing", action="store_true")

    # GRPO-specific
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_completion_length", type=int, default=1024)
    p.add_argument("--max_prompt_length", type=int, default=8192)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=0.01)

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
    p.add_argument("--save_strategy", type=str,
                   choices=["no", "steps", "epoch"], default="no")
    p.add_argument("--save_only_model", action="store_true")
    p.add_argument("--save_safetensors", action="store_true")
    p.add_argument("--resume_from_checkpoint", type=str, default=None)

    # vLLM rollout server
    p.add_argument("--use_vllm", action="store_true")
    p.add_argument("--vllm_server_host", type=str, default="0.0.0.0")
    p.add_argument("--vllm_server_port", type=int, default=8000)
    p.add_argument("--vllm_server_timeout", type=float, default=240.0)

    # GPT-4o judge
    p.add_argument("--judge_model", type=str, default="gpt-4o",
                   help="OpenAI model used as the matching judge.")
    p.add_argument("--openai_api_key", type=str, default=None,
                   help="OpenAI API key (falls back to OPENAI_API_KEY env var).")
    p.add_argument("--judge_max_concurrent", type=int, default=4,
                   help=(
                       "Max concurrent GPT judge calls per GPU process. "
                       "Total calls = judge_max_concurrent * num_gpus. "
                       "Lower this if you hit OpenAI rate limits."
                   ))

    # Reproducibility
    p.add_argument("--seed", type=int, default=42)

    # Smoke test
    p.add_argument(
        "--smoke_test", action="store_true",
        help=(
            "Quick sanity check: truncate dataset to 16 rows, run 2 steps, "
            "skip model save."
        ),
    )

    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_deterministic_seed(args.seed)

    if args.smoke_test:
        print("=" * 60)
        print("SMOKE TEST MODE — 16 examples, 2 steps, no model save")
        print("=" * 60)

    # ---- OpenAI client (required — judge provides all outcome rewards) ----
    api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "A GPT-4o judge is required for reward signals. "
            "Pass --openai_api_key or set the OPENAI_API_KEY environment variable."
        )
    gpt_client = OpenAI(api_key=api_key)
    print(f"Judge model   : {args.judge_model}  (max_concurrent={args.judge_max_concurrent})")

    # ---- dataset ----
    def _read_jsonl(paths: list[str]) -> Dataset:
        rows = []
        for path in paths:
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        rows.append(json.loads(line))
        return Dataset.from_list(rows)

    if os.path.isfile(args.dataset_name) and args.dataset_name.endswith(".jsonl"):
        raw_dataset = _read_jsonl([args.dataset_name])
    elif os.path.isdir(args.dataset_name):
        jsonl_files = sorted(
            os.path.join(args.dataset_name, f)
            for f in os.listdir(args.dataset_name)
            if f.endswith(".jsonl")
        )
        if jsonl_files:
            raw_dataset = _read_jsonl(jsonl_files)
        else:
            parquet_files = sorted(
                os.path.join(args.dataset_name, f)
                for f in os.listdir(args.dataset_name)
                if f.endswith(".parquet")
            )
            if parquet_files:
                # Unify schemas across files to handle new fields in newer data
                tables = [pq.read_table(f) for f in parquet_files]
                unified_schema = pa.unify_schemas([t.schema for t in tables])
                raw_dataset = Dataset(pa.concat_tables([t.cast(unified_schema) for t in tables]))
            else:
                ds = load_from_disk(args.dataset_name)
                raw_dataset = ds[args.dataset_split] if hasattr(ds, "keys") else ds
    else:
        raw_dataset = load_dataset(
            args.dataset_name, args.dataset_subset, split=args.dataset_split
        )

    # ---- convert JSONL rows → GRPO format ----
    history_turns = args.history_turns
    max_obs_chars = args.max_obs_chars
    exclude_soft = args.exclude_soft_negatives

    def _convert(raw):
        row = build_grpo_row(raw, history_turns, max_obs_chars)
        return row if row is not None else _GRPO_SENTINEL

    train_dataset = raw_dataset.map(_convert, remove_columns=raw_dataset.column_names, num_proc=os.cpu_count())
    train_dataset = train_dataset.filter(lambda x: x["prompt"] is not None)

    if exclude_soft:
        train_dataset = train_dataset.filter(lambda x: not x["soft_negative"])

    if args.smoke_test:
        train_dataset = train_dataset.select(range(min(16, len(train_dataset))))
        args.max_steps = 2
        args.num_generations = 2
        args.max_completion_length = 128
        args.report_to = "none"
        print(f"[smoke test] dataset truncated to {len(train_dataset)} examples, max_steps=2")

    print(f"Training on {len(train_dataset)} examples.")

    # ---- tokenizer ----
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "left"
    tokenizer.model_max_length = args.max_prompt_length

    # ---- precision ----
    if args.precision == "bf16":
        torch_dtype = torch.bfloat16
        bf16 = True
    else:
        torch_dtype = torch.float32
        bf16 = False

    # ---- model ----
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

    # ---- reward functions ----
    judge_reward = make_gpt_judge_reward(
        client=gpt_client,
        judge_model=args.judge_model,
        max_obs_chars=args.max_obs_chars,
        max_concurrent=args.judge_max_concurrent,
    )
    reward_funcs = [format_reward, judge_reward]

    # ---- GRPO config ----
    grpo_args = GRPOConfig(
        output_dir=args.output_dir,
        remove_unused_columns=False,

        use_vllm=args.use_vllm,
        vllm_mode="server",
        vllm_server_host=args.vllm_server_host,
        vllm_server_port=args.vllm_server_port,
        vllm_server_timeout=args.vllm_server_timeout,

        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        beta=args.beta,

        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps if args.max_steps is not None else -1,

        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,

        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        optim=args.optim,
        max_grad_norm=args.max_grad_norm,

        bf16=bf16,
        fp16=False,

        gradient_checkpointing=args.grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},

        logging_steps=args.logging_steps,
        log_on_each_node=False,
        report_to=None if args.report_to == "none" else args.report_to,

        save_strategy=args.save_strategy,
        save_only_model=args.save_only_model,

        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = GRPOTrainer(
        model=model,
        args=grpo_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        reward_funcs=reward_funcs,
    )

    train_kwargs = {}
    if args.resume_from_checkpoint:
        train_kwargs["resume_from_checkpoint"] = args.resume_from_checkpoint

    trainer.train(**train_kwargs)

    # ---- final save ----
    if not args.smoke_test:
        trainer.accelerator.wait_for_everyone()

        if trainer.is_world_process_zero():
            tokenizer.save_pretrained(args.output_dir)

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
