#!/usr/bin/env python3
"""Evaluate a generative Go-Browse action policy on pairwise action-choice samples."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from peft import PeftConfig, PeftModel
except Exception:  # pragma: no cover - peft is optional for merged checkpoints.
    PeftConfig = None
    PeftModel = None


DEFAULT_EVAL_PATH = Path(
    "/scratch/2026_04/shang/go-browse-wa-raw/"
    "action_rm_pairwise_neg4_safe_no_soft/eval.jsonl"
)
DEFAULT_OUTPUT_DIR = Path("eval_results/go_browse_action_policy")

DPO_SYSTEM_PROMPT = (
    "You are a web browser action evaluator. Given the current page state, past actions, "
    "task instruction, and two candidate actions (A and B), choose the candidate action "
    "that best advances the task.\n\n"
    "Respond with exactly one token: A or B."
)

GRPO_SHORT_SYSTEM_PROMPT = (
    "You are a web browser action evaluator. Given the current page state, past actions, "
    "task instruction, and two candidate actions (A and B), choose the candidate action "
    "that best advances the task. Keep reasoning concise.\n\n"
    "Respond in this exact format:\n"
    "<reasoning>One short sentence explaining the choice</reasoning>\n"
    "<answer>A or B</answer>"
)

SYSTEM_PROMPTS = {
    "dpo_answer": DPO_SYSTEM_PROMPT,
    "grpo_short_answer": GRPO_SHORT_SYSTEM_PROMPT,
}


def apply_chat_template_no_thinking(tokenizer: Any, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if "enable_thinking" in str(getattr(tokenizer, "chat_template", "")):
        kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(messages, **kwargs)

ANSWER_TAG_RE = re.compile(r"<answer>\s*([AB])\s*</answer>", re.IGNORECASE)
TOKEN_RE = re.compile(r"\b([AB])\b", re.IGNORECASE)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on {path}:{line_no}: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"Expected JSON object on {path}:{line_no}")
            samples.append(obj)
    return samples


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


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


def build_user_message(raw: dict[str, Any], max_obs_chars: int, prompt_mode: str) -> str | None:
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

    parts.append(f"Candidate action A: {action_a}")
    parts.append(f"Candidate action B: {action_b}")
    if prompt_mode == "dpo_answer":
        parts.append("Choose the better candidate action. Respond with exactly one token: A or B.")
    elif prompt_mode == "grpo_short_answer":
        parts.append(
            "Choose the better candidate action. Use at most one short sentence of reasoning, "
            "then output <answer>A</answer> or <answer>B</answer>."
        )
    else:
        raise ValueError(f"Unknown prompt_mode: {prompt_mode}")
    return "\n\n".join(parts)


def format_prompt(tokenizer: Any, user_text: str, prompt_mode: str, use_chat_template: bool) -> str:
    system_prompt = SYSTEM_PROMPTS[prompt_mode]
    if not use_chat_template:
        return f"{system_prompt}\n\n{user_text}\n\nAssistant:"
    try:
        return apply_chat_template_no_thinking(
            tokenizer,
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_text},
            ],
            add_generation_prompt=True,
        )
    except Exception:
        return f"{system_prompt}\n\n{user_text}\n\nAssistant:"


def parse_prediction(text: str, prompt_mode: str) -> str | None:
    stripped = text.strip()
    if prompt_mode == "grpo_short_answer":
        match = ANSWER_TAG_RE.search(stripped)
        if match:
            return match.group(1).upper()
    if stripped[:1].upper() in {"A", "B"}:
        return stripped[:1].upper()
    match = TOKEN_RE.search(stripped)
    if match:
        return match.group(1).upper()
    return None


def load_tokenizer(args: argparse.Namespace, is_adapter: bool, adapter_base_model: str | None) -> Any:
    tokenizer_sources = []
    if args.tokenizer_name:
        tokenizer_sources.append(args.tokenizer_name)
    tokenizer_sources.append(args.model_name)
    if is_adapter and adapter_base_model:
        tokenizer_sources.append(adapter_base_model)
    if args.base_model_name:
        tokenizer_sources.append(args.base_model_name)

    seen: set[str] = set()
    last_error: Exception | None = None
    for source in tokenizer_sources:
        if not source or source in seen:
            continue
        seen.add(source)
        try:
            tokenizer = AutoTokenizer.from_pretrained(source)
            tokenizer.padding_side = "left"
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            return tokenizer
        except Exception as exc:  # noqa: BLE001 - try fallback tokenizer locations.
            last_error = exc
    raise RuntimeError(f"Could not load tokenizer; last error: {last_error}")


def resolve_adapter_base_model(model_name: str, base_model_name: str | None) -> tuple[bool, str | None]:
    adapter_config_path = Path(model_name) / "adapter_config.json"
    is_adapter = adapter_config_path.exists()
    if not is_adapter:
        return False, base_model_name
    if base_model_name:
        return True, base_model_name
    if PeftConfig is None:
        raise RuntimeError("Checkpoint looks like a PEFT adapter, but peft is not importable.")
    peft_config = PeftConfig.from_pretrained(model_name)
    return True, str(peft_config.base_model_name_or_path)


def load_model(args: argparse.Namespace, is_adapter: bool, adapter_base_model: str | None) -> torch.nn.Module:
    if args.precision == "fp32" or args.device == "cpu":
        torch_dtype = torch.float32
    else:
        torch_dtype = torch.bfloat16

    common_kwargs: dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "attn_implementation": args.attn_impl,
    }
    if is_adapter:
        if PeftModel is None:
            raise RuntimeError("Checkpoint looks like a PEFT adapter, but peft is not importable.")
        if not adapter_base_model:
            raise RuntimeError("PEFT adapter evaluation requires --base_model_name or adapter base metadata.")
        base_model = AutoModelForCausalLM.from_pretrained(adapter_base_model, **common_kwargs)
        model = PeftModel.from_pretrained(base_model, args.model_name)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model_name, **common_kwargs)
    model.to(args.device)
    model.eval()
    return model


def prepare_examples(raw_samples: list[dict[str, Any]], tokenizer: Any, args: argparse.Namespace) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for raw in raw_samples:
        label = str(raw.get("label") or raw.get("answer") or "").strip().upper()
        if label not in {"A", "B"}:
            continue
        user_text = build_user_message(raw, args.max_obs_chars, args.prompt_mode)
        if user_text is None:
            continue
        examples.append(
            {
                "prompt": format_prompt(tokenizer, user_text, args.prompt_mode, args.use_chat_template),
                "user_text": user_text,
                "label": label,
                "sample_id": str(raw.get("sample_id", "")),
                "task_id": str(raw.get("task_id", "")),
                "domain": str(raw.get("domain", "unknown")),
                "negative_type": str(raw.get("negative_type", "unknown")),
                "candidate_actions": raw.get("candidate_actions", {}),
            }
        )
        if args.limit_eval_samples and len(examples) >= args.limit_eval_samples:
            break
    return examples


def generate_predictions(
    model: torch.nn.Module,
    tokenizer: Any,
    examples: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for start in range(0, len(examples), args.per_device_eval_batch_size):
        batch = examples[start : start + args.per_device_eval_batch_size]
        encoded = tokenizer(
            [example["prompt"] for example in batch],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_prompt_length,
        )
        encoded = {key: value.to(args.device) for key, value in encoded.items()}
        with torch.inference_mode():
            outputs = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        generated = outputs[:, encoded["input_ids"].shape[1] :]
        texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for example, generation in zip(batch, texts, strict=True):
            prediction = parse_prediction(generation, args.prompt_mode)
            correct = prediction == example["label"]
            record = {
                "sample_id": example["sample_id"],
                "task_id": example["task_id"],
                "domain": example["domain"],
                "negative_type": example["negative_type"],
                "label": example["label"],
                "prediction": prediction,
                "correct": correct,
                "raw_generation": generation,
                "candidate_actions": example["candidate_actions"],
            }
            if args.save_prompts:
                record["prompt"] = example["prompt"]
            records.append(record)
    return records


def grouped_accuracy(records: list[dict[str, Any]], key: str) -> dict[str, dict[str, float | int]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record.get(key) or "unknown")].append(record)
    summary: dict[str, dict[str, float | int]] = {}
    for value, group in sorted(grouped.items()):
        total = len(group)
        correct = sum(1 for record in group if record["correct"])
        parsed = sum(1 for record in group if record["prediction"] in {"A", "B"})
        summary[value] = {
            "total": total,
            "correct": correct,
            "accuracy": correct / total if total else 0.0,
            "parsed": parsed,
            "invalid": total - parsed,
        }
    return summary


def compute_metrics(records: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    total = len(records)
    correct = sum(1 for record in records if record["correct"])
    parsed = sum(1 for record in records if record["prediction"] in {"A", "B"})
    return {
        "eval_path": str(args.eval_path),
        "model_name": args.model_name,
        "base_model_name": args.base_model_name,
        "prompt_mode": args.prompt_mode,
        "max_new_tokens": args.max_new_tokens,
        "max_obs_chars": args.max_obs_chars,
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "parsed": parsed,
        "invalid": total - parsed,
        "by_domain": grouped_accuracy(records, "domain"),
        "by_negative_type": grouped_accuracy(records, "negative_type"),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval_path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--base_model_name", default=None)
    parser.add_argument("--tokenizer_name", default=None)
    parser.add_argument("--prompt_mode", choices=sorted(SYSTEM_PROMPTS), default="dpo_answer")
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--max_prompt_length", type=int, default=8192)
    parser.add_argument("--max_obs_chars", type=int, default=6000)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--limit_eval_samples", type=int, default=0)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--predictions_name", default="predictions.jsonl")
    parser.add_argument("--metrics_name", default="metrics.json")
    parser.add_argument("--use_chat_template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--attn_impl", choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--save_prompts", action="store_true")
    parser.add_argument("--print_first", type=int, default=0)
    args = parser.parse_args()
    if args.max_new_tokens is None:
        args.max_new_tokens = 1 if args.prompt_mode == "dpo_answer" else 96
    if args.prompt_mode == "dpo_answer" and args.max_new_tokens != 1:
        print(f"[warning] dpo_answer eval is intended for max_new_tokens=1, got {args.max_new_tokens}", flush=True)
    return args


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    is_adapter, adapter_base_model = resolve_adapter_base_model(args.model_name, args.base_model_name)
    tokenizer = load_tokenizer(args, is_adapter, adapter_base_model)
    model = load_model(args, is_adapter, adapter_base_model)

    raw_samples = read_jsonl(args.eval_path)
    examples = prepare_examples(raw_samples, tokenizer, args)
    if not examples:
        raise ValueError(f"No usable eval samples found in {args.eval_path}")
    print(
        f"[eval] samples={len(examples)} prompt_mode={args.prompt_mode} "
        f"max_new_tokens={args.max_new_tokens} model={args.model_name}",
        flush=True,
    )

    records = generate_predictions(model, tokenizer, examples, args)
    metrics = compute_metrics(records, args)

    predictions_path = args.output_dir / args.predictions_name
    metrics_path = args.output_dir / args.metrics_name
    write_jsonl(predictions_path, records)
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(
        f"[metrics] accuracy={metrics['accuracy']:.4f} correct={metrics['correct']}/{metrics['total']} "
        f"invalid={metrics['invalid']}",
        flush=True,
    )
    print(f"[write] predictions={predictions_path}", flush=True)
    print(f"[write] metrics={metrics_path}", flush=True)

    for record in records[: args.print_first]:
        print(json.dumps(record, ensure_ascii=False, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
