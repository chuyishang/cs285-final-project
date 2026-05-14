"""DPO baseline for Go-Browse generative next-state prediction.

Input schema is the pairwise grouped graph JSONL:
  pair_id, task_id, goal, domain, step_index, history, current_state,
  candidates: {"gold": {"action", "next_obs", ...},
               "negative": {"action", "next_obs", ...}}

The model sees only the current state and the action, then learns to prefer
the gold next-state completion over the negative next-state completion.
"""

from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
import inspect
import json
from math import lcm
import os
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from datasets import Dataset, load_dataset, load_from_disk
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


SYSTEM_PROMPT_GENERATIVE = (
    "You are a web browser world model. "
    "Given the current page state (as an accessibility tree), prior action history "
    "(when provided), and an action that was performed, predict what the next page "
    "state would look like. Use the history to understand the broader context of "
    "the task, but focus on the effect of the most recent action. "
    "Do not hedge; commit to a specific prediction.\n\n"
    "Respond in this exact format:\n"
    "<predicted_state>Your prediction of the next page state</predicted_state>"
)


def patch_peft_tensor_parallel_compat() -> None:
    """Work around PEFT/Transformers TP symbol skew when not using TP."""
    try:
        import transformers.integrations.tensor_parallel as tensor_parallel
    except Exception as exc:
        if os.environ.get("RANK", "0") == "0":
            print(f"[warning] could not inspect Transformers tensor_parallel module: {exc}")
        return

    if hasattr(tensor_parallel, "EmbeddingParallel"):
        return
    if hasattr(tensor_parallel, "RowwiseParallel"):
        tensor_parallel.EmbeddingParallel = tensor_parallel.RowwiseParallel
        if os.environ.get("RANK", "0") == "0":
            print("[compat] aliased tensor_parallel.EmbeddingParallel to RowwiseParallel")


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... truncated ...]"


ROLE_LINE_RE = re.compile(
    r"\b("
    r"alert|button|checkbox|combobox|dialog|document|form|grid|heading|"
    r"link|listbox|menu|menuitem|navigation|option|radio|searchbox|"
    r"tab|tabpanel|textbox|treeitem"
    r")\b",
    re.IGNORECASE,
)

ACTION_STOPWORDS = {
    "action",
    "button",
    "click",
    "clicked",
    "enter",
    "entered",
    "input",
    "press",
    "pressed",
    "select",
    "selected",
    "type",
    "typed",
    "with",
}


def _action_keywords(action: str) -> set[str]:
    quoted = re.findall(r"['\"]([^'\"]{3,80})['\"]", action)
    words = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9_-]{2,}", action.lower())
    keywords = {word for word in words if word not in ACTION_STOPWORDS}
    for item in quoted:
        item = item.strip().lower()
        if item:
            keywords.add(item)
    return set(list(keywords)[:16])


def _compact_accessibility_tree(text: str, max_chars: int, action: str = "") -> str:
    if not text or max_chars <= 0:
        return text
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    if not lines:
        return text

    keywords = _action_keywords(action)
    keep: set[int] = set(range(min(8, len(lines))))
    for idx, line in enumerate(lines):
        lower = line.lower()
        role_hit = ROLE_LINE_RE.search(line) is not None
        keyword_hit = bool(keywords and any(keyword in lower for keyword in keywords))
        if role_hit or keyword_hit:
            keep.add(idx)
        if keyword_hit:
            keep.update(range(max(0, idx - 2), min(len(lines), idx + 3)))

    selected = [lines[idx] for idx in sorted(keep)]
    compact = "\n".join(selected)
    if len(compact) <= max_chars:
        omitted = len(lines) - len(selected)
        if omitted > 0:
            return compact + f"\n[... compacted: omitted {omitted} low-signal lines ...]"
        return compact
    return _truncate(compact, max_chars)


def _prepare_state_text(text: str, max_chars: int, state_repr: str, action: str = "") -> str:
    if state_repr == "compact":
        return _compact_accessibility_tree(text, max_chars, action)
    return _truncate(text, max_chars)


def _select_state_obs(state: dict[str, Any], source: str) -> str:
    raw = state.get("obs") or ""
    visible = state.get("obs_visible") or ""
    if source == "visible":
        return str(visible or raw)
    if source == "prefer_visible":
        return str(visible or raw)
    return str(raw or visible)


def _select_candidate_obs(candidate: dict[str, Any], source: str) -> str:
    raw = candidate.get("next_obs") or ""
    visible = candidate.get("next_obs_visible") or ""
    if source == "visible":
        return str(visible or raw)
    if source == "prefer_visible":
        return str(visible or raw)
    return str(raw or visible)


def _history_block(history: list[dict[str, Any]], history_turns: int) -> str | None:
    if not history or history_turns == 0:
        return None
    items = history if history_turns < 0 else history[-history_turns:]
    lines: list[str] = []
    for item in items:
        action = item.get("action_to_next") or item.get("action_from_prev") or ""
        entry = f"  URL: {item.get('url', '')}"
        if action:
            entry += f"\n  Action: {action}"
        lines.append(entry)
    return "Action history (most recent last):\n" + "\n---\n".join(lines)


def build_user_message(
    *,
    action: str,
    current_obs: str | None,
    goal: str | None,
    history: list[dict[str, Any]] | None,
    history_turns: int,
    max_obs_chars: int,
    state_repr: str,
) -> str:
    parts: list[str] = []
    if goal:
        parts.append(f"Task goal: {goal}")
    hist = _history_block(history or [], history_turns)
    if hist:
        parts.append(hist)
    if current_obs:
        state_label = "compact accessibility tree" if state_repr == "compact" else "accessibility tree"
        parts.append(
            f"Current page state ({state_label}):\n"
            f"{_prepare_state_text(current_obs, max_obs_chars, state_repr, action)}"
        )
    parts.append(f"Action performed: {action}")
    parts.append("Predict the next page state after this action.")
    return "\n\n".join(parts)


def _get_gold_and_negative(candidates: Any) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if isinstance(candidates, dict):
        gold = candidates.get("gold")
        negative = candidates.get("negative")
        if isinstance(gold, dict) and isinstance(negative, dict):
            return gold, negative
        return None
    if isinstance(candidates, list):
        gold = next((c for c in candidates if isinstance(c, dict) and c.get("label") == "gold"), None)
        negative = next((c for c in candidates if isinstance(c, dict) and c.get("label") != "gold"), None)
        if isinstance(gold, dict) and isinstance(negative, dict):
            return gold, negative
    return None


def _format_prompt(tokenizer: Any, user_text: str, use_chat_template: bool) -> str:
    if not use_chat_template:
        return f"{SYSTEM_PROMPT_GENERATIVE}\n\n{user_text}\n\nAssistant:"
    try:
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT_GENERATIVE},
                {"role": "user", "content": user_text},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": SYSTEM_PROMPT_GENERATIVE},
                {"role": "user", "content": user_text},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        return f"{SYSTEM_PROMPT_GENERATIVE}\n\n{user_text}\n\nAssistant:"


def _format_completion(next_obs: str, max_next_obs_chars: int, state_repr: str, action: str) -> str:
    obs = _prepare_state_text(next_obs, max_next_obs_chars, state_repr, action).strip()
    return f"<predicted_state>\n{obs}\n</predicted_state>"


def convert_row(
    raw: dict[str, Any],
    tokenizer: Any,
    *,
    history_turns: int,
    state_source: str,
    state_repr: str,
    max_obs_chars: int,
    max_next_obs_chars: int,
    use_chat_template: bool,
    exclude_soft_negatives: bool,
    negative_types: set[str] | None,
) -> dict[str, Any] | None:
    current_state = raw.get("current_state")
    if not isinstance(current_state, dict):
        return None
    pair = _get_gold_and_negative(raw.get("candidates"))
    if pair is None:
        return None
    gold, negative = pair

    neg_type = str(negative.get("negative_type") or negative.get("label") or "unknown")
    is_soft = bool(negative.get("soft_negative", False))
    if exclude_soft_negatives and is_soft:
        return None
    if negative_types is not None and neg_type not in negative_types:
        return None

    current_obs = _select_state_obs(current_state, state_source)
    gold_next_obs = _select_candidate_obs(gold, state_source)
    neg_next_obs = _select_candidate_obs(negative, state_source)
    if not current_obs or not gold_next_obs or not neg_next_obs:
        return None

    user_text = build_user_message(
        action=str(gold.get("action") or ""),
        current_obs=str(current_obs),
        goal=raw.get("goal") or None,
        history=raw.get("history") or [],
        history_turns=history_turns,
        max_obs_chars=max_obs_chars,
        state_repr=state_repr,
    )

    return {
        "prompt": _format_prompt(tokenizer, user_text, use_chat_template),
        "chosen": _format_completion(
            str(gold_next_obs),
            max_next_obs_chars,
            state_repr,
            str(gold.get("action") or ""),
        ),
        "rejected": _format_completion(
            str(neg_next_obs),
            max_next_obs_chars,
            state_repr,
            str(gold.get("action") or ""),
        ),
        "pair_id": str(raw.get("pair_id", "")),
        "task_id": str(raw.get("task_id", "")),
        "domain": str(raw.get("domain", "")),
        "negative_type": neg_type,
        "soft_negative": is_soft,
    }


def _read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    return rows


def _parse_negative_type_weights(spec: str | None) -> tuple[dict[str, int], int]:
    if not spec:
        return {}, 1
    weights: dict[str, Fraction] = {}
    for part in re.split(r"[,\s]+", spec.strip()):
        if not part:
            continue
        if "=" not in part:
            raise ValueError(
                "--negative_type_weights entries must be type=weight, "
                f"got {part!r}"
            )
        neg_type, value = part.split("=", 1)
        neg_type = neg_type.strip()
        if not neg_type:
            raise ValueError(f"Empty negative type in --negative_type_weights entry {part!r}")
        weight = Fraction(value.strip()).limit_denominator(16)
        if weight <= 0:
            raise ValueError(f"Negative type weights must be positive, got {part!r}")
        weights[neg_type] = weight

    scale = 1
    for weight in weights.values():
        scale = lcm(scale, weight.denominator)
    repeat_counts = {
        neg_type: max(1, int(weight * scale))
        for neg_type, weight in weights.items()
    }
    return repeat_counts, scale


def load_raw_dataset(path_or_name: str, split: str, subset: str | None) -> Dataset:
    path = Path(path_or_name)
    if path.is_file() and path.suffix == ".jsonl":
        return Dataset.from_list(_read_jsonl([path]))
    if path.is_dir():
        jsonl_files = sorted(path.glob("*.jsonl"))
        if jsonl_files:
            return Dataset.from_list(_read_jsonl(jsonl_files))
        ds = load_from_disk(str(path))
        return ds[split] if hasattr(ds, "keys") else ds
    return load_dataset(path_or_name, subset, split=split)


def make_dpo_dataset(
    path_or_name: str,
    split: str,
    subset: str | None,
    tokenizer: Any,
    args: argparse.Namespace,
    limit_samples: int | None,
) -> Dataset:
    raw_dataset = load_raw_dataset(path_or_name, split, subset)
    negative_types = set(args.negative_types) if args.negative_types else None
    negative_type_repeats, default_repeat = _parse_negative_type_weights(args.negative_type_weights)
    rows: list[dict[str, Any]] = []
    usable_samples = 0
    repeat_hist: Counter[int] = Counter()
    negative_type_hist: Counter[str] = Counter()
    for raw in raw_dataset:
        row = convert_row(
            dict(raw),
            tokenizer,
            history_turns=args.history_turns,
            state_source=args.state_source,
            state_repr=args.state_repr,
            max_obs_chars=args.max_obs_chars,
            max_next_obs_chars=args.max_next_obs_chars,
            use_chat_template=args.use_chat_template,
            exclude_soft_negatives=args.exclude_soft_negatives,
            negative_types=negative_types,
        )
        if row is None:
            continue
        usable_samples += 1
        neg_type = row["negative_type"]
        repeat = negative_type_repeats.get(neg_type, default_repeat)
        negative_type_hist[neg_type] += 1
        repeat_hist[repeat] += 1
        for _ in range(repeat):
            rows.append(dict(row))
        if limit_samples is not None and len(rows) >= limit_samples:
            rows = rows[:limit_samples]
            break
    if not rows:
        raise ValueError(f"No usable DPO samples found in {path_or_name}")
    if negative_type_repeats:
        print(
            "[negative_type_weights] "
            f"source_samples={usable_samples} expanded_samples={len(rows)} "
            f"default_repeat={default_repeat} repeats={negative_type_repeats} "
            f"negative_types={dict(sorted(negative_type_hist.items()))} "
            f"repeat_hist={dict(sorted(repeat_hist.items()))}"
        )
    return Dataset.from_list(rows)


def _has_adapter_config(model_name: str) -> bool:
    path = Path(model_name)
    return path.is_dir() and (path / "adapter_config.json").is_file()


def _is_peft_model(model_name: str) -> bool:
    if _has_adapter_config(model_name):
        return True
    try:
        PeftConfig.from_pretrained(model_name)
        return True
    except Exception:
        return False


def _load_peft_model(
    adapter_name_or_path: str,
    *,
    torch_dtype: torch.dtype,
    attn_impl: str,
    is_trainable: bool,
) -> PeftModel:
    peft_config = PeftConfig.from_pretrained(adapter_name_or_path)
    base_model = AutoModelForCausalLM.from_pretrained(
        peft_config.base_model_name_or_path,
        torch_dtype=torch_dtype,
        attn_implementation=attn_impl,
    )
    if hasattr(base_model, "config"):
        base_model.config.use_cache = False
    return PeftModel.from_pretrained(
        base_model,
        adapter_name_or_path,
        is_trainable=is_trainable,
    )


def load_policy_and_ref_models(
    model_name: str,
    reference_model_name: str | None,
    *,
    torch_dtype: torch.dtype,
    attn_impl: str,
) -> tuple[torch.nn.Module, torch.nn.Module | None]:
    model_is_peft = _is_peft_model(model_name)
    if model_is_peft:
        model = _load_peft_model(
            model_name,
            torch_dtype=torch_dtype,
            attn_impl=attn_impl,
            is_trainable=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            attn_implementation=attn_impl,
        )
    if hasattr(model, "config"):
        model.config.use_cache = False

    if model_is_peft and reference_model_name is None:
        return model, None

    ref_name = reference_model_name or model_name
    if _is_peft_model(ref_name):
        ref_model = _load_peft_model(
            ref_name,
            torch_dtype=torch_dtype,
            attn_impl=attn_impl,
            is_trainable=False,
        )
    else:
        ref_model = AutoModelForCausalLM.from_pretrained(
            ref_name,
            torch_dtype=torch_dtype,
            attn_implementation=attn_impl,
        )
    if hasattr(ref_model, "config"):
        ref_model.config.use_cache = False
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False
    return model, ref_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DPO baseline for Go-Browse next-state prediction.")
    parser.add_argument("--dataset_name", required=True)
    parser.add_argument("--dataset_split", default="train")
    parser.add_argument("--dataset_subset", default=None)
    parser.add_argument("--eval_dataset_name", default=None)
    parser.add_argument("--eval_dataset_split", default="train")
    parser.add_argument("--eval_dataset_subset", default=None)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--reference_model_name", default=None)
    parser.add_argument("--attn_impl", choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--grad_checkpointing", action="store_true")
    parser.add_argument("--history_turns", type=int, default=4)
    parser.add_argument(
        "--state_source",
        choices=["raw", "visible", "prefer_visible"],
        default="raw",
        help="Accessibility-tree field to use for current and next states.",
    )
    parser.add_argument(
        "--state_repr",
        choices=["full", "compact"],
        default="full",
        help="Use full text or a compact role/action-focused accessibility-tree representation.",
    )
    parser.add_argument("--max_obs_chars", type=int, default=8000)
    parser.add_argument("--max_next_obs_chars", type=int, default=8000)
    parser.add_argument("--negative_types", nargs="+", default=None)
    parser.add_argument(
        "--negative_type_weights",
        default=None,
        help=(
            "Optional comma/space-separated type=weight spec. Implemented as "
            "deterministic oversampling using the least common denominator, e.g. "
            "hard_negative=1.5,detour_negative=1.5,easy_negative=1.0,soft_negative=0.5."
        ),
    )
    parser.add_argument("--exclude_soft_negatives", action="store_true")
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
    parser.add_argument("--max_prompt_length", type=int, default=8192)
    parser.add_argument("--max_completion_length", type=int, default=8192)
    parser.add_argument("--max_length", type=int, default=16384)
    parser.add_argument("--precompute_ref_log_probs", action="store_true")
    parser.add_argument("--precompute_ref_batch_size", type=int, default=None)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--eval_strategy", choices=["no", "steps", "epoch"], default="no")
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--save_strategy", choices=["no", "steps", "epoch"], default="epoch")
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--save_total_limit", type=int, default=None)
    parser.add_argument("--save_safetensors", action="store_true")
    parser.add_argument("--save_only_model", action="store_true")
    parser.add_argument("--report_to", default="none")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--resume_from_checkpoint", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit_train_samples", type=int, default=None)
    parser.add_argument("--limit_eval_samples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    patch_peft_tensor_parallel_compat()
    setup_seed(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "left"
    tokenizer.model_max_length = args.max_length
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = make_dpo_dataset(
        args.dataset_name,
        args.dataset_split,
        args.dataset_subset,
        tokenizer,
        args,
        args.limit_train_samples,
    )
    eval_dataset = None
    if args.eval_dataset_name:
        eval_dataset = make_dpo_dataset(
            args.eval_dataset_name,
            args.eval_dataset_split,
            args.eval_dataset_subset,
            tokenizer,
            args,
            args.limit_eval_samples,
        )

    print(f"Training next-state DPO on {len(train_dataset)} samples.")
    if eval_dataset is not None:
        print(f"Evaluating on {len(eval_dataset)} samples.")
    print(f"Policy model: {args.model_name}")
    if args.reference_model_name:
        print(f"Reference model: {args.reference_model_name}")
    elif _is_peft_model(args.model_name):
        print("Reference model: PEFT ref adapter copied from initial policy adapter")
    else:
        print(f"Reference model: {args.model_name}")

    torch_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    model, ref_model = load_policy_and_ref_models(
        args.model_name,
        args.reference_model_name,
        torch_dtype=torch_dtype,
        attn_impl=args.attn_impl,
    )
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
        "max_completion_length": args.max_completion_length,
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
        "report_to": None if args.report_to == "none" else args.report_to,
        "eval_strategy": args.eval_strategy,
        "eval_steps": args.eval_steps,
        "save_strategy": args.save_strategy,
        "save_steps": args.save_steps,
        "save_total_limit": args.save_total_limit,
        "save_safetensors": args.save_safetensors,
        "save_only_model": args.save_only_model,
        "seed": args.seed,
        "data_seed": args.seed,
        "precompute_ref_log_probs": args.precompute_ref_log_probs,
        "precompute_ref_batch_size": args.precompute_ref_batch_size,
    }
    supported_dpo_args = set(inspect.signature(DPOConfig.__init__).parameters)
    unsupported = sorted(k for k in dpo_kwargs if k not in supported_dpo_args)
    if unsupported:
        print(f"Dropping unsupported DPOConfig args for installed TRL: {unsupported}")
        dpo_kwargs = {k: v for k, v in dpo_kwargs.items() if k in supported_dpo_args}
    dpo_args = DPOConfig(**dpo_kwargs)

    trainer_kwargs = {
        "model": model,
        "ref_model": ref_model,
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
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output_dir)
        trainer.save_model(args.output_dir)
    trainer.accelerator.wait_for_everyone()

    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
    print("Done.")


if __name__ == "__main__":
    main()
