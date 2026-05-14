#!/usr/bin/env python3
"""
eval_world_model.py

Evaluate a Qwen3 text model on pairwise next-state world-model prediction.

Dataset schema (per example):
  pair_id, task_id, goal, domain, step_index, history, current_state,
  candidates: { gold: { action, next_obs, ... },
                negative: { action, next_obs, negative_type, soft_negative, ... } }

Eval modes
----------
discriminative (default)
    Single inference. Model sees current state, gold action, and both candidate
    next states, then outputs:

        <answer>A</answer>

generative
    Two-stage pipeline.

    Stage 1 — World-model generation (Qwen):
        Model sees only the current state and the action (NO candidate next
        states) and freely predicts what the next page state looks like:

            <predicted_state>...</predicted_state>

    Stage 2 — Matching judge (GPT-4o):
        GPT-4o is shown the predicted state plus both candidate next states
        and asked which candidate better matches the prediction:

            <answer>A or B</answer>

    Accuracy is measured on whether the judge selects the gold candidate.
    The predicted_state and judge response are saved in the results JSON.

Multi-GPU usage (data-parallel, one full model copy per GPU):
    python src/eval_world_model.py \\
        --dataset ./pairwise_eval_data \\
        --eval_mode generative \\
        --model_name Qwen/Qwen3-8B \\
        --num_gpus 4 \\
        --batch_size 8 \\
        --output_file results.json

Single-GPU usage (with batching):
    python src/eval_world_model.py \\
        --dataset ./pairwise_eval_data \\
        --eval_mode generative \\
        --model_name Qwen/Qwen3-8B \\
        --batch_size 4 \\
        --output_file results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import torch
from torch import multiprocessing as mp
from datasets import load_dataset, load_from_disk
from openai import OpenAI
from peft import PeftConfig, PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def patch_peft_tensor_parallel_compat() -> None:
    """Work around PEFT/Transformers TP symbol skew when loading LoRA adapters."""
    try:
        import transformers.integrations.tensor_parallel as tensor_parallel
    except Exception as exc:
        print(f"[warning] could not inspect Transformers tensor_parallel module: {exc}")
        return

    if hasattr(tensor_parallel, "EmbeddingParallel"):
        return

    # PEFT 0.19 imports EmbeddingParallel unconditionally while Transformers
    # 4.57 handles embeddings through RowwiseParallel. This eval uses data
    # parallelism, not tensor parallelism, so this only unblocks adapter loading.
    if hasattr(tensor_parallel, "RowwiseParallel"):
        tensor_parallel.EmbeddingParallel = tensor_parallel.RowwiseParallel
        print("[compat] aliased tensor_parallel.EmbeddingParallel to RowwiseParallel for PEFT adapter loading")


def _is_peft_model(model_name: str) -> bool:
    path = Path(model_name)
    if path.is_dir() and (path / "adapter_config.json").is_file():
        return True
    try:
        PeftConfig.from_pretrained(model_name)
        return True
    except Exception:
        return False


def load_hf_model(model_name: str, args: argparse.Namespace, device_map: Any) -> Any:
    torch_dtype = torch.bfloat16 if args.bf16 else torch.float32
    if _is_peft_model(model_name):
        peft_config = PeftConfig.from_pretrained(model_name)
        base_model = AutoModelForCausalLM.from_pretrained(
            peft_config.base_model_name_or_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            attn_implementation=args.attn_impl,
        )
        return PeftModel.from_pretrained(base_model, model_name, is_trainable=False)

    return AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        attn_implementation=args.attn_impl,
    )


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_DISCRIMINATIVE = (
    "You are evaluating the outcome of a web browser action. "
    "Given the action that was performed and two candidate next states "
    "(as accessibility trees), determine which candidate is the true result.\n\n"
    "Respond in this exact format:\n"
    "<answer>A or B</answer>"
)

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

_REQUIRED_TAGS: dict[str, list[str]] = {
    "discriminative": ["answer"],
    "generative": ["predicted_state"],
}


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------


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


def build_user_message(
    action: str,
    next_obs_a: str,
    next_obs_b: str,
    current_obs: str | None,
    goal: str | None,
    history: list[dict] | None,
    history_turns: int,
    max_obs_chars: int,
    state_repr: str = "full",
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
            f"{_truncate(current_obs, max_obs_chars)}"
        )

    parts.append(f"Action performed: {action}")

    parts.append(
        f"Candidate A (next state accessibility tree):\n"
        f"{_truncate(next_obs_a, max_obs_chars)}"
    )
    parts.append(
        f"Candidate B (next state accessibility tree):\n"
        f"{_truncate(next_obs_b, max_obs_chars)}"
    )

    return "\n\n".join(parts)


def build_generative_user_message(
    action: str,
    current_obs: str | None,
    goal: str | None,
    history: list[dict] | None,
    history_turns: int,
    max_obs_chars: int,
    state_repr: str = "full",
) -> str:
    """Prompt for stage-1 generation: current state + action only, no candidates."""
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
    """Prompt for stage-2 GPT-4o judge: predicted state vs. both candidates."""
    parts = [
        f"Predicted next state:\n{_truncate(predicted_state, max_obs_chars)}",
        f"Candidate A (next state accessibility tree):\n{_truncate(next_obs_a, max_obs_chars)}",
        f"Candidate B (next state accessibility tree):\n{_truncate(next_obs_b, max_obs_chars)}",
        "Which candidate (A or B) better matches the predicted state?",
    ]
    return "\n\n".join(parts)


def call_gpt_judge(
    client: OpenAI,
    predicted_state: str,
    next_obs_a: str,
    next_obs_b: str,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Call GPT-4o to match the predicted state against both candidates."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_GPT_JUDGE},
        {"role": "user", "content": build_judge_user_message(
            predicted_state=predicted_state,
            next_obs_a=next_obs_a,
            next_obs_b=next_obs_b,
            max_obs_chars=args.max_obs_chars,
        )},
    ]
    response = client.chat.completions.create(
        model=args.judge_model,
        messages=messages,
        max_tokens=64,
        temperature=0.0,
    )
    judge_raw = response.choices[0].message.content or ""
    m = re.search(r"<answer>(.*?)</answer>", judge_raw, re.DOTALL | re.IGNORECASE)
    raw_answer = m.group(1).strip() if m else ""
    m2 = re.search(r"\b([AB])\b", raw_answer, re.IGNORECASE)
    judge_prediction = m2.group(1).upper() if m2 else None
    return {"judge_raw_output": judge_raw, "prediction": judge_prediction}


def _openai_response_text(response: Any) -> str:
    """Extract text from a Responses API result across SDK object/dict shapes."""
    output_text = getattr(response, "output_text", None)
    if output_text:
        return output_text

    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                chunks.append(text)
    if chunks:
        return "\n".join(chunks)

    if isinstance(response, dict):
        output_text = response.get("output_text")
        if output_text:
            return output_text
        for item in response.get("output", []) or []:
            for content in item.get("content", []) or []:
                text = content.get("text")
                if text:
                    chunks.append(text)

    return "\n".join(chunks)


def call_openai_world_model(
    client: OpenAI,
    system_prompt: str,
    user_prompt: str,
    args: argparse.Namespace,
    max_output_tokens: int,
) -> str:
    """Call an OpenAI Responses model for the evaluated world-model output."""
    kwargs: dict[str, Any] = {
        "model": args.openai_model,
        "instructions": system_prompt,
        "input": [{"role": "user", "content": user_prompt}],
        "max_output_tokens": max_output_tokens,
    }
    if args.openai_reasoning_effort:
        kwargs["reasoning"] = {"effort": args.openai_reasoning_effort}

    last_exc: Exception | None = None
    for attempt in range(args.openai_max_retries + 1):
        try:
            response = client.responses.create(**kwargs)
            return _openai_response_text(response)
        except Exception as exc:
            last_exc = exc
            if attempt >= args.openai_max_retries:
                break
            time.sleep(min(2 ** attempt, 30))

    raise RuntimeError(f"OpenAI world-model call failed after retries: {last_exc}") from last_exc


def _run_openai_batch(
    client: OpenAI,
    jobs: list[tuple[str, str, int]],
    args: argparse.Namespace,
) -> list[str]:
    outputs = [""] * len(jobs)

    def _call(i: int, system_prompt: str, user_prompt: str, max_output_tokens: int) -> tuple[int, str]:
        return i, call_openai_world_model(
            client=client,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            args=args,
            max_output_tokens=max_output_tokens,
        )

    max_workers = max(1, min(args.openai_concurrency, len(jobs)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_idx = {
            executor.submit(_call, i, system_prompt, user_prompt, max_output_tokens): i
            for i, (system_prompt, user_prompt, max_output_tokens) in enumerate(jobs)
        }
        for future in as_completed(future_to_idx):
            i, output = future.result()
            outputs[i] = output

    return outputs


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------


def parse_structured_output(output: str, eval_mode: str) -> dict[str, Any]:
    """
    Extract XML tags from model output.
    Returns a dict with one key per expected tag plus 'prediction' (A/B or None).
    Strips Qwen3 <think>...</think> blocks before parsing.
    """
    text = re.sub(r"<think>.*?</think>", "", output, flags=re.DOTALL).strip()
    if not text:
        text = output.strip()

    parsed: dict[str, Any] = {}
    for tag in _REQUIRED_TAGS[eval_mode]:
        m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL | re.IGNORECASE)
        parsed[tag] = m.group(1).strip() if m else ""

    if eval_mode == "generative" and not parsed.get("predicted_state"):
        parsed["predicted_state"] = text

    # Only extract a prediction for modes that include an <answer> tag.
    if "answer" in _REQUIRED_TAGS[eval_mode]:
        raw_answer = parsed.get("answer", "")
        m = re.search(r"\b([AB])\b", raw_answer, re.IGNORECASE)
        parsed["prediction"] = m.group(1).upper() if m else None

    return parsed


# ---------------------------------------------------------------------------
# Inference helpers
# ---------------------------------------------------------------------------


def _apply_chat_template(tokenizer: Any, messages: list[dict], args: argparse.Namespace) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=args.enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _run_generation_batch(
    model: Any,
    tokenizer: Any,
    messages_list: list[list[dict]],
    args: argparse.Namespace,
) -> list[str]:
    """Tokenize and generate for a batch of message lists. Uses left-padding."""
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    texts = [_apply_chat_template(tokenizer, msgs, args) for msgs in messages_list]

    inputs = tokenizer(
        texts,
        return_tensors="pt",
        truncation=True,
        max_length=args.max_prompt_tokens,
        padding=True,
    ).to(model.device)

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.pad_token_id,
        )

    tokenizer.padding_side = orig_padding_side

    prompt_len = inputs["input_ids"].shape[1]
    return [
        tokenizer.decode(output_ids[i][prompt_len:], skip_special_tokens=True)
        for i in range(len(texts))
    ]


# ---------------------------------------------------------------------------
# Eval mode functions (single-example, kept for API compatibility)
# ---------------------------------------------------------------------------


def predict_discriminative(
    model: Any,
    tokenizer: Any,
    ex: dict,
    args: argparse.Namespace,
) -> dict:
    results = predict_discriminative_batch(model, tokenizer, [ex], args)
    return results[0]


def predict_generative(
    model: Any,
    tokenizer: Any,
    ex: dict,
    args: argparse.Namespace,
    gpt_client: OpenAI | None = None,
) -> dict:
    results = predict_generative_batch(model, tokenizer, [ex], args, gpt_client=gpt_client)
    return results[0]


# ---------------------------------------------------------------------------
# Batched eval mode functions
# ---------------------------------------------------------------------------


def predict_discriminative_batch(
    model: Any,
    tokenizer: Any,
    examples: list[dict],
    args: argparse.Namespace,
) -> list[dict]:
    messages_list = [
        [
            {"role": "system", "content": SYSTEM_PROMPT_DISCRIMINATIVE},
            {"role": "user", "content": build_user_message(
                action=ex["action"],
                next_obs_a=ex["next_obs_a"],
                next_obs_b=ex["next_obs_b"],
                current_obs=ex["current_obs"],
                goal=ex["goal"],
                history=ex["history"],
                history_turns=args.history_turns,
                max_obs_chars=args.max_obs_chars,
                state_repr=args.state_repr,
            )},
        ]
        for ex in examples
    ]
    raw_outputs = _run_generation_batch(model, tokenizer, messages_list, args)
    return [
        {"raw_output": out, **parse_structured_output(out, "discriminative")}
        for out in raw_outputs
    ]


def predict_generative_batch(
    model: Any,
    tokenizer: Any,
    examples: list[dict],
    args: argparse.Namespace,
    gpt_client: OpenAI | None = None,
) -> list[dict]:
    if gpt_client is None:
        gpt_client = OpenAI(api_key=args.openai_api_key or os.environ.get("OPENAI_API_KEY"))

    # Stage 1: batch Qwen inference (no candidates shown).
    messages_list = [
        [
            {"role": "system", "content": SYSTEM_PROMPT_GENERATIVE},
            {"role": "user", "content": build_generative_user_message(
                action=ex["action"],
                current_obs=ex["current_obs"],
                goal=ex["goal"],
                history=ex["history"],
                history_turns=args.history_turns,
                max_obs_chars=args.max_obs_chars,
                state_repr=args.state_repr,
            )},
        ]
        for ex in examples
    ]
    raw_outputs = _run_generation_batch(model, tokenizer, messages_list, args)
    parsed_list = [parse_structured_output(out, "generative") for out in raw_outputs]

    # Stage 2: parallel GPT judge calls.
    def _judge(i: int) -> tuple[int, dict]:
        ex = examples[i]
        return i, call_gpt_judge(
            client=gpt_client,
            predicted_state=parsed_list[i].get("predicted_state", ""),
            next_obs_a=ex["next_obs_a"],
            next_obs_b=ex["next_obs_b"],
            args=args,
        )

    judge_results: list[dict | None] = [None] * len(examples)
    with ThreadPoolExecutor(max_workers=min(16, len(examples))) as executor:
        for future in as_completed({executor.submit(_judge, i): i for i in range(len(examples))}):
            i, result = future.result()
            judge_results[i] = result

    return [
        {"raw_output": raw_outputs[i], **parsed_list[i], **judge_results[i]}
        for i in range(len(examples))
    ]


def predict_discriminative_openai_batch(
    client: OpenAI,
    examples: list[dict],
    args: argparse.Namespace,
) -> list[dict]:
    jobs = [
        (
            SYSTEM_PROMPT_DISCRIMINATIVE,
            build_user_message(
                action=ex["action"],
                next_obs_a=ex["next_obs_a"],
                next_obs_b=ex["next_obs_b"],
                current_obs=ex["current_obs"],
                goal=ex["goal"],
                history=ex["history"],
                history_turns=args.history_turns,
                max_obs_chars=args.max_obs_chars,
                state_repr=args.state_repr,
            ),
            min(args.max_new_tokens, 64),
        )
        for ex in examples
    ]
    raw_outputs = _run_openai_batch(client, jobs, args)
    return [
        {"raw_output": out, **parse_structured_output(out, "discriminative")}
        for out in raw_outputs
    ]


def predict_generative_openai_batch(
    client: OpenAI,
    examples: list[dict],
    args: argparse.Namespace,
    gpt_client: OpenAI | None = None,
) -> list[dict]:
    if gpt_client is None:
        gpt_client = client

    jobs = [
        (
            SYSTEM_PROMPT_GENERATIVE,
            build_generative_user_message(
                action=ex["action"],
                current_obs=ex["current_obs"],
                goal=ex["goal"],
                history=ex["history"],
                history_turns=args.history_turns,
                max_obs_chars=args.max_obs_chars,
                state_repr=args.state_repr,
            ),
            args.max_new_tokens,
        )
        for ex in examples
    ]
    raw_outputs = _run_openai_batch(client, jobs, args)
    parsed_list = [parse_structured_output(out, "generative") for out in raw_outputs]

    def _judge(i: int) -> tuple[int, dict]:
        ex = examples[i]
        return i, call_gpt_judge(
            client=gpt_client,
            predicted_state=parsed_list[i].get("predicted_state", ""),
            next_obs_a=ex["next_obs_a"],
            next_obs_b=ex["next_obs_b"],
            args=args,
        )

    judge_results: list[dict | None] = [None] * len(examples)
    max_workers = max(1, min(args.openai_concurrency, len(examples)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for future in as_completed({executor.submit(_judge, i): i for i in range(len(examples))}):
            i, result = future.result()
            judge_results[i] = result

    return [
        {"raw_output": raw_outputs[i], **parsed_list[i], **judge_results[i]}
        for i in range(len(examples))
    ]


# Dispatch tables
EVAL_MODES: dict[str, Callable] = {
    "discriminative": predict_discriminative,
    "generative": predict_generative,
}
EVAL_MODES_BATCH: dict[str, Callable] = {
    "discriminative": predict_discriminative_batch,
    "generative": predict_generative_batch,
}


# ---------------------------------------------------------------------------
# Position assignment  (deterministic per pair_id)
# ---------------------------------------------------------------------------


def gold_position(pair_id: str) -> str:
    """Return 'A' or 'B': the slot assigned to the gold candidate for this pair."""
    digest = int(hashlib.md5(pair_id.encode()).hexdigest(), 16)
    return "A" if digest % 2 == 0 else "B"


# ---------------------------------------------------------------------------
# Example extraction
# ---------------------------------------------------------------------------


def extract_example(raw: dict, args: argparse.Namespace | None = None) -> dict | None:
    """Pull required fields from a raw dataset row. Returns None if malformed."""
    try:
        candidates = raw["candidates"]
        current_state = raw["current_state"]
    except (KeyError, TypeError):
        return None

    # candidates is a list; separate gold from negatives
    if isinstance(candidates, dict):
        gold = candidates.get("gold")
        negatives = [candidates["negative"]] if "negative" in candidates else []
    elif isinstance(candidates, list):
        gold = next((c for c in candidates if c.get("label") == "gold"), None)
        negatives = [c for c in candidates if c.get("label") != "gold"]
    else:
        return None

    if gold is None or not negatives:
        return None
    negative = negatives[0]

    action = gold.get("action") or ""
    state_source = getattr(args, "state_source", "raw")
    state_repr = getattr(args, "state_repr", "full")
    max_obs_chars = getattr(args, "max_obs_chars", 0)
    max_next_obs_chars = getattr(args, "max_next_obs_chars", None)
    if max_next_obs_chars is None:
        max_next_obs_chars = max_obs_chars

    current_obs = _select_state_obs(current_state, state_source)
    gold_next_obs = _select_candidate_obs(gold, state_source)
    neg_next_obs = _select_candidate_obs(negative, state_source)

    if not gold_next_obs or not neg_next_obs:
        return None

    current_obs = _prepare_state_text(current_obs, max_obs_chars, state_repr, action)
    gold_next_obs = _prepare_state_text(gold_next_obs, max_next_obs_chars, state_repr, action)
    neg_next_obs = _prepare_state_text(neg_next_obs, max_next_obs_chars, state_repr, action)

    neg_state_id = negative.get("next_state") or negative.get("next_state_id") or ""
    pair_id = str(
        raw.get("pair_id")
        or f"{raw.get('task_id', '')}_{raw.get('step_index', '')}_{neg_state_id}"
    )
    pos = gold_position(pair_id)
    if pos == "A":
        next_obs_a, next_obs_b, label = gold_next_obs, neg_next_obs, "A"
    else:
        next_obs_a, next_obs_b, label = neg_next_obs, gold_next_obs, "B"

    return {
        "pair_id": pair_id,
        "task_id": raw.get("task_id", ""),
        "goal": raw.get("goal") or None,
        "domain": raw.get("domain") or None,
        "step_index": raw.get("step_index"),
        "action": action,
        "current_obs": current_obs or None,
        "history": raw.get("history") or [],
        "next_obs_a": next_obs_a,
        "next_obs_b": next_obs_b,
        "label": label,
        "negative_type": negative.get("negative_type") or negative.get("label") or "unknown",
        "soft_negative": bool(negative.get("soft_negative", False)),
    }


# ---------------------------------------------------------------------------
# Dataset loading
# ---------------------------------------------------------------------------


def load_eval_dataset(args: argparse.Namespace):
    if os.path.isfile(args.dataset) and args.dataset.endswith(".jsonl"):
        return load_dataset("json", data_files=args.dataset, split="train")

    if os.path.isdir(args.dataset):
        jsonl_files = sorted(
            os.path.join(args.dataset, f)
            for f in os.listdir(args.dataset)
            if f.endswith(".jsonl")
        )
        if jsonl_files:
            return load_dataset("json", data_files=jsonl_files, split="train")

        parquet_files = sorted(
            os.path.join(args.dataset, f)
            for f in os.listdir(args.dataset)
            if f.endswith(".parquet")
        )
        if parquet_files:
            return load_dataset("parquet", data_files=parquet_files, split="train")
        ds = load_from_disk(args.dataset)
        return ds[args.dataset_split] if hasattr(ds, "keys") else ds

    return load_dataset(args.dataset, args.dataset_subset, split=args.dataset_split)


def collect_valid_examples(dataset: Any, args: argparse.Namespace) -> tuple[list[dict], int]:
    valid_examples: list[dict] = []
    skipped = 0
    for raw_example in dataset:
        ex = extract_example(dict(raw_example), args)
        if ex is None:
            skipped += 1
            continue
        if args.exclude_soft_negatives and ex["soft_negative"]:
            skipped += 1
            continue
        if args.negative_types and ex["negative_type"] not in args.negative_types:
            skipped += 1
            continue
        valid_examples.append(ex)
    return valid_examples, skipped


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def _accuracy_row(correct: int, total: int) -> str:
    acc = correct / total if total > 0 else 0.0
    return f"{correct:>4}/{total:<4}  {acc:.4f}  ({acc * 100:.1f}%)"


def print_breakdown(title: str, correct: dict, total: dict) -> dict:
    print(f"\n=== {title} ===")
    out: dict[str, dict] = {}
    for key in sorted(total, key=lambda k: -total[k]):
        n, c = total[key], correct[key]
        acc = c / n if n > 0 else 0.0
        print(f"  {str(key):<30}  {_accuracy_row(c, n)}")
        out[str(key)] = {"correct": c, "total": n, "accuracy": acc}
    return out


def _log_prediction(result: dict, index: int) -> None:
    """Print a single result for sanity-checking early predictions."""
    sep = "-" * 60
    lines = [
        f"\n{sep}",
        f"[Sanity check #{index + 1}]  pair_id={result.get('pair_id')}  "
        f"label={result.get('label')}  prediction={result.get('prediction')}  "
        f"correct={result.get('correct')}",
    ]
    if result.get("eval_mode") == "generative":
        lines.append(f"  predicted_state:\n{result.get('predicted_state', '')}")
        lines.append(f"  judge_raw_output: {result.get('judge_raw_output', '')}")
    else:
        lines.append(f"  raw_output: {result.get('raw_output', '')}")
    lines.append(sep)
    tqdm.write("\n".join(lines), file=sys.stderr)


def _compute_metrics(results: list[dict], skipped: int, args: argparse.Namespace) -> dict:
    correct = sum(r["correct"] for r in results)
    total = len(results)
    unparseable = sum(1 for r in results if r.get("prediction") is None)

    domain_c: dict[str, int] = defaultdict(int)
    domain_t: dict[str, int] = defaultdict(int)
    neg_type_c: dict[str, int] = defaultdict(int)
    neg_type_t: dict[str, int] = defaultdict(int)
    soft_c: dict[bool, int] = defaultdict(int)
    soft_t: dict[bool, int] = defaultdict(int)

    for r in results:
        domain = r.get("domain") or "unknown"
        domain_t[domain] += 1
        if r["correct"]:
            domain_c[domain] += 1
        neg_type_t[r["negative_type"]] += 1
        if r["correct"]:
            neg_type_c[r["negative_type"]] += 1
        soft_t[r["soft_negative"]] += 1
        if r["correct"]:
            soft_c[r["soft_negative"]] += 1

    accuracy = correct / total if total > 0 else 0.0
    summary: dict[str, Any] = {
        "eval_mode": args.eval_mode,
        "model_backend": args.model_backend,
        "model_name": args.model_name,
        "state_source": args.state_source,
        "state_repr": args.state_repr,
        "max_obs_chars": args.max_obs_chars,
        "max_next_obs_chars": args.max_next_obs_chars,
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "unparseable": unparseable,
        "skipped": skipped,
    }

    print("\n=== Overall ===")
    print(f"  Total evaluated : {total}  (skipped: {skipped})")
    print(f"  Correct         : {correct}")
    print(f"  Accuracy        : {accuracy:.4f}  ({accuracy * 100:.2f}%)")
    print(f"  Unparseable     : {unparseable}")

    summary["per_domain"] = print_breakdown("Per-domain accuracy", domain_c, domain_t)
    summary["per_negative_type"] = print_breakdown(
        "Per-negative-type accuracy", neg_type_c, neg_type_t
    )

    print("\n=== Soft vs hard negatives ===")
    soft_summary: dict[str, dict] = {}
    for is_soft in [False, True]:
        n, c = soft_t[is_soft], soft_c[is_soft]
        if n > 0:
            label = "soft" if is_soft else "hard"
            print(f"  {label:<6}  {_accuracy_row(c, n)}")
            soft_summary[label] = {"correct": c, "total": n, "accuracy": c / n}
    summary["soft_vs_hard"] = soft_summary

    return summary


# ---------------------------------------------------------------------------
# OpenAI backend runner
# ---------------------------------------------------------------------------


def _openai_record_from_result(
    ex: dict,
    mode_result: dict,
    args: argparse.Namespace,
    worker_id: int | None = None,
) -> dict[str, Any]:
    prediction = mode_result.get("prediction")
    is_correct = prediction == ex["label"] if prediction is not None else False
    record = {
        "eval_index": ex.get("eval_index"),
        "pair_id": ex["pair_id"],
        "task_id": ex["task_id"],
        "domain": ex["domain"],
        "step_index": ex["step_index"],
        "action": ex["action"],
        "label": ex["label"],
        "correct": is_correct,
        "negative_type": ex["negative_type"],
        "soft_negative": ex["soft_negative"],
        "eval_mode": args.eval_mode,
        "model_backend": args.model_backend,
        **mode_result,
    }
    if worker_id is not None:
        record["openai_worker_id"] = worker_id
    return record


def _load_openai_partial_records(
    partial_dir: str,
    allowed_pair_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    records_by_pair_id: dict[str, dict[str, Any]] = {}
    if not os.path.isdir(partial_dir):
        return []

    for filename in sorted(os.listdir(partial_dir)):
        if not filename.endswith(".jsonl"):
            continue
        path = os.path.join(partial_dir, filename)
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                pair_id = record.get("pair_id")
                if not pair_id:
                    continue
                if allowed_pair_ids is not None and pair_id not in allowed_pair_ids:
                    continue
                records_by_pair_id[pair_id] = record

    return sorted(
        records_by_pair_id.values(),
        key=lambda record: (
            record.get("eval_index") is None,
            record.get("eval_index", 0),
            record.get("pair_id", ""),
        ),
    )


def _append_openai_partial_records(path: str, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _run_openai_worker(
    worker_id: int,
    examples: list[dict],
    args: argparse.Namespace,
    partial_dir: str,
) -> dict[str, Any]:
    partial_path = os.path.join(partial_dir, f"worker_{worker_id:02d}.jsonl")
    existing = _load_openai_partial_records(partial_dir=partial_dir)
    existing_ids = {record["pair_id"] for record in existing}
    todo = [ex for ex in examples if ex["pair_id"] not in existing_ids]

    client = OpenAI(api_key=args.openai_api_key or os.environ.get("OPENAI_API_KEY"))
    processed = 0
    batch_size = max(1, args.batch_size)

    for i in range(0, len(todo), batch_size):
        batch = todo[i : i + batch_size]
        if args.eval_mode == "generative":
            batch_results = predict_generative_openai_batch(client, batch, args, gpt_client=client)
        else:
            batch_results = predict_discriminative_openai_batch(client, batch, args)

        records = [
            _openai_record_from_result(ex, mode_result, args, worker_id=worker_id)
            for ex, mode_result in zip(batch, batch_results)
        ]
        _append_openai_partial_records(partial_path, records)
        processed += len(records)
        print(
            f"[openai worker {worker_id}] wrote {processed}/{len(todo)} "
            f"records to {partial_path}",
            flush=True,
        )

    return {
        "worker_id": worker_id,
        "processed": processed,
        "assigned": len(examples),
        "remaining_at_start": len(todo),
        "partial_path": partial_path,
    }


def _default_openai_partial_dir(args: argparse.Namespace) -> str:
    if args.openai_resume_dir:
        return args.openai_resume_dir
    if args.output_file:
        return f"{args.output_file}.partials"
    return os.path.join("eval_results", "openai_partials", args.openai_model.replace("/", "_"))


def run_openai_backend(args: argparse.Namespace) -> tuple[list[dict], int]:
    dataset = load_eval_dataset(args)
    if args.max_examples is not None:
        dataset = dataset.select(range(min(args.max_examples, len(dataset))))
    print(f"  {len(dataset)} raw examples")

    valid_examples, total_skipped = collect_valid_examples(dataset, args)
    for eval_index, ex in enumerate(valid_examples):
        ex["eval_index"] = eval_index

    partial_dir = _default_openai_partial_dir(args)
    os.makedirs(partial_dir, exist_ok=True)

    valid_pair_ids = {ex["pair_id"] for ex in valid_examples}
    partial_records = _load_openai_partial_records(partial_dir, allowed_pair_ids=valid_pair_ids)
    done_ids = {record["pair_id"] for record in partial_records}
    remaining_examples = [ex for ex in valid_examples if ex["pair_id"] not in done_ids]

    print(f"OpenAI partials: {partial_dir}")
    print(f"Resuming       : {len(done_ids)}/{len(valid_examples)} records already written")
    print(f"Remaining      : {len(remaining_examples)} records")

    if remaining_examples:
        num_workers = max(1, args.openai_num_workers)
        if num_workers == 1:
            _run_openai_worker(0, remaining_examples, args, partial_dir)
        else:
            shards: list[list[dict]] = [[] for _ in range(num_workers)]
            for i, ex in enumerate(remaining_examples):
                shards[i % num_workers].append(ex)

            print(
                f"OpenAI workers : {num_workers} processes x "
                f"{args.openai_concurrency} threads/process",
                flush=True,
            )
            with ProcessPoolExecutor(max_workers=num_workers) as executor:
                futures = {
                    executor.submit(_run_openai_worker, worker_id, shard, args, partial_dir): worker_id
                    for worker_id, shard in enumerate(shards)
                    if shard
                }
                for future in as_completed(futures):
                    result = future.result()
                    print(f"[openai worker {result['worker_id']}] done: {result}", flush=True)

    all_results = _load_openai_partial_records(partial_dir, allowed_pair_ids=valid_pair_ids)
    if len(all_results) != len(valid_examples):
        print(
            f"[warning] partial results incomplete: {len(all_results)}/{len(valid_examples)} records",
            flush=True,
        )
    return all_results, total_skipped


# ---------------------------------------------------------------------------
# Per-GPU worker (called by mp.spawn)
# ---------------------------------------------------------------------------


def _worker(rank: int, num_gpus: int, args: argparse.Namespace, out_paths: list[str]) -> None:
    """Loads a shard of the dataset and runs batched eval on GPU `rank`."""
    patch_peft_tensor_parallel_compat()
    torch.cuda.set_device(rank)

    dataset = load_eval_dataset(args)
    if args.max_examples is not None:
        dataset = dataset.select(range(min(args.max_examples, len(dataset))))
    shard = dataset.shard(num_shards=num_gpus, index=rank, contiguous=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = load_hf_model(args.model_name, args, device_map={"": rank})
    model.eval()

    gpt_client: OpenAI | None = None
    if args.eval_mode == "generative":
        gpt_client = OpenAI(api_key=args.openai_api_key or os.environ.get("OPENAI_API_KEY"))

    predict_batch_fn = EVAL_MODES_BATCH[args.eval_mode]

    # Filter valid examples up front.
    valid_examples: list[dict] = []
    skipped = 0
    for raw_example in shard:
        ex = extract_example(dict(raw_example), args)
        if ex is None:
            skipped += 1
            continue
        if args.exclude_soft_negatives and ex["soft_negative"]:
            skipped += 1
            continue
        if args.negative_types and ex["negative_type"] not in args.negative_types:
            skipped += 1
            continue
        valid_examples.append(ex)

    results: list[dict[str, Any]] = []
    sanity_check_n = getattr(args, "sanity_check_n", 3)
    batch_iter = range(0, len(valid_examples), args.batch_size)
    for i in tqdm(batch_iter, desc=f"GPU {rank}", position=rank, leave=True):
        batch = valid_examples[i : i + args.batch_size]
        if args.eval_mode == "generative":
            batch_results = predict_batch_fn(model, tokenizer, batch, args, gpt_client=gpt_client)
        else:
            batch_results = predict_batch_fn(model, tokenizer, batch, args)

        for ex, mode_result in zip(batch, batch_results):
            prediction = mode_result.get("prediction")
            is_correct = prediction == ex["label"] if prediction is not None else False
            record = {
                "pair_id": ex["pair_id"],
                "task_id": ex["task_id"],
                "domain": ex["domain"],
                "step_index": ex["step_index"],
                "action": ex["action"],
                "label": ex["label"],
                "correct": is_correct,
                "negative_type": ex["negative_type"],
                "soft_negative": ex["soft_negative"],
                "eval_mode": args.eval_mode,
                **mode_result,
            }
            if rank == 0 and len(results) < sanity_check_n:
                _log_prediction(record, len(results))
            results.append(record)

    with open(out_paths[rank], "w") as f:
        json.dump({"results": results, "skipped": skipped}, f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    args = parse_args()

    if args.model_backend == "openai":
        args.model_name = args.openai_model
        num_gpus = 0
    else:
        patch_peft_tensor_parallel_compat()
        num_gpus = args.num_gpus
        if num_gpus is None:
            num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
        num_gpus = max(1, num_gpus)

    print(f"Eval mode     : {args.eval_mode}")
    print(f"Dataset       : {args.dataset}")
    print(f"Model backend : {args.model_backend}")
    print(f"Model         : {args.model_name}")
    print(f"State source  : {args.state_source}")
    print(f"State repr    : {args.state_repr}")
    if args.model_backend == "hf":
        print(f"GPUs          : {num_gpus}")
    else:
        print(f"OpenAI model  : {args.openai_model}")
        print(f"OpenAI concur.: {args.openai_concurrency}")
        print(f"Reasoning     : {args.openai_reasoning_effort or 'default'}")
    print(f"Batch size    : {args.batch_size}")

    api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY")
    if (args.model_backend == "openai" or args.eval_mode == "generative") and not api_key:
        raise ValueError(
            "this eval requires an OpenAI API key — "
            "pass --openai_api_key or set OPENAI_API_KEY."
        )
    if args.eval_mode == "generative":
        print(f"Judge model   : {args.judge_model}")

    if args.model_backend == "openai":
        all_results, total_skipped = run_openai_backend(args)
    elif num_gpus > 1:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_paths = [os.path.join(tmpdir, f"results_{r}.json") for r in range(num_gpus)]
            mp.spawn(
                _worker,
                args=(num_gpus, args, out_paths),
                nprocs=num_gpus,
                join=True,
            )
            all_results: list[dict] = []
            total_skipped = 0
            for path in out_paths:
                with open(path) as f:
                    data = json.load(f)
                all_results.extend(data["results"])
                total_skipped += data["skipped"]
    else:
        dataset = load_eval_dataset(args)
        if args.max_examples is not None:
            dataset = dataset.select(range(min(args.max_examples, len(dataset))))
        print(f"  {len(dataset)} raw examples")

        tokenizer = AutoTokenizer.from_pretrained(args.model_name)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        model = load_hf_model(args.model_name, args, device_map="auto")
        model.eval()

        gpt_client: OpenAI | None = None
        if args.eval_mode == "generative":
            gpt_client = OpenAI(api_key=args.openai_api_key or os.environ.get("OPENAI_API_KEY"))

        predict_batch_fn = EVAL_MODES_BATCH[args.eval_mode]

        valid_examples: list[dict] = []
        total_skipped = 0
        for raw_example in dataset:
            ex = extract_example(dict(raw_example), args)
            if ex is None:
                total_skipped += 1
                continue
            if args.exclude_soft_negatives and ex["soft_negative"]:
                total_skipped += 1
                continue
            if args.negative_types and ex["negative_type"] not in args.negative_types:
                total_skipped += 1
                continue
            valid_examples.append(ex)

        all_results = []
        sanity_check_n = getattr(args, "sanity_check_n", 3)
        for i in tqdm(range(0, len(valid_examples), args.batch_size), desc="Evaluating"):
            batch = valid_examples[i : i + args.batch_size]
            if args.eval_mode == "generative":
                batch_results = predict_batch_fn(model, tokenizer, batch, args, gpt_client=gpt_client)
            else:
                batch_results = predict_batch_fn(model, tokenizer, batch, args)

            for ex, mode_result in zip(batch, batch_results):
                prediction = mode_result.get("prediction")
                is_correct = prediction == ex["label"] if prediction is not None else False
                record = {
                    "pair_id": ex["pair_id"],
                    "task_id": ex["task_id"],
                    "domain": ex["domain"],
                    "step_index": ex["step_index"],
                    "action": ex["action"],
                    "label": ex["label"],
                    "correct": is_correct,
                    "negative_type": ex["negative_type"],
                    "soft_negative": ex["soft_negative"],
                    "eval_mode": args.eval_mode,
                    **mode_result,
                }
                if len(all_results) < sanity_check_n:
                    _log_prediction(record, len(all_results))
                all_results.append(record)

    summary = _compute_metrics(all_results, total_skipped, args)

    if args.output_file:
        with open(args.output_file, "w") as f:
            json.dump({**summary, "results": all_results}, f, indent=2)
        print(f"\nFull results saved to: {args.output_file}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate Qwen3 text model on pairwise next-state world-model accuracy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("Dataset")
    g.add_argument("--dataset", type=str, required=True,
                   help="Path to a .jsonl file, dir of .jsonl/.parquet files, HF dataset name, or save_to_disk() path.")
    g.add_argument("--dataset_split", type=str, default="train")
    g.add_argument("--dataset_subset", type=str, default=None)
    g.add_argument("--max_examples", type=int, default=None,
                   help="Cap examples evaluated (for quick sanity checks).")
    g.add_argument("--exclude_soft_negatives", action="store_true",
                   help="Skip examples where negative.soft_negative is True.")
    g.add_argument("--negative_types", type=str, nargs="+", default=None,
                   help="Evaluate only examples whose negative_type is in this list.")

    g = p.add_argument_group("Eval mode")
    g.add_argument(
        "--eval_mode", type=str, default="discriminative",
        choices=list(EVAL_MODES),
        help=(
            "discriminative: outputs <answer>A or B</answer>. "
            "generative: outputs <predicted_state>...</predicted_state> "
            "then <answer>A or B</answer>."
        ),
    )

    g = p.add_argument_group("Prompt")
    g.add_argument("--history_turns", type=int, default=0,
                   help="History steps to include as context (0 = none).")
    g.add_argument("--max_obs_chars", type=int, default=4000,
                   help="Max characters per accessibility tree string.")
    g.add_argument("--max_next_obs_chars", type=int, default=None,
                   help="Max characters per candidate next-state tree before judge matching.")
    g.add_argument("--state_source", choices=["raw", "visible", "prefer_visible"], default="raw",
                   help="Accessibility-tree field to use from grouped graph samples.")
    g.add_argument("--state_repr", choices=["full", "compact"], default="full",
                   help="Use full trees or compact action-relevant tree lines.")

    g = p.add_argument_group("Model")
    g.add_argument("--model_backend", type=str, choices=["hf", "openai"], default="hf",
                   help="Use local Hugging Face model loading or OpenAI Responses API calls.")
    g.add_argument("--model_name", type=str, default="Qwen/Qwen3-8B")
    g.add_argument("--attn_impl", type=str, default="sdpa")
    g.add_argument("--bf16", action="store_true", default=True)
    g.add_argument("--enable_thinking", action="store_true", default=False,
                   help="Enable Qwen3 extended-thinking mode.")
    g.add_argument("--max_new_tokens", type=int, default=1024,
                   help="Max new tokens generated per example.")
    g.add_argument("--max_prompt_tokens", type=int, default=8192,
                   help="Hard token truncation applied to the full prompt.")

    g = p.add_argument_group("Parallelism")
    g.add_argument("--num_gpus", type=int, default=None,
                   help="Number of GPUs for data-parallel eval. Defaults to all available GPUs.")
    g.add_argument("--batch_size", type=int, default=1,
                   help="Examples per forward pass per GPU. Increase for throughput (uses more VRAM).")

    g = p.add_argument_group("OpenAI models")
    g.add_argument("--openai_model", type=str, default="gpt-5.5",
                   help="OpenAI Responses API model used when --model_backend=openai.")
    g.add_argument("--openai_reasoning_effort", type=str,
                   choices=["none", "low", "medium", "high", "xhigh"], default=None,
                   help="Optional reasoning effort for OpenAI Responses models.")
    g.add_argument("--openai_concurrency", type=int, default=8,
                   help="Concurrent OpenAI requests per eval batch in each worker process.")
    g.add_argument("--openai_num_workers", type=int, default=1,
                   help="Number of worker processes for OpenAI backend eval.")
    g.add_argument("--openai_resume_dir", type=str, default=None,
                   help="Directory of per-worker JSONL partials used to resume OpenAI evals.")
    g.add_argument("--openai_max_retries", type=int, default=3,
                   help="Retries per OpenAI world-model request.")
    g.add_argument("--judge_model", type=str, default="gpt-4o",
                   help="OpenAI model used as the matching judge in generative mode.")
    g.add_argument("--openai_api_key", type=str, default=None,
                   help="OpenAI API key (falls back to OPENAI_API_KEY env var).")

    g = p.add_argument_group("Output")
    g.add_argument("--output_file", type=str, default=None,
                   help="Write per-example results + summary to this JSON file.")
    g.add_argument("--sanity_check_n", type=int, default=3,
                   help="Print the first N predictions verbatim for a quick sanity check (0 = off).")

    return p.parse_args()


if __name__ == "__main__":
    main()
