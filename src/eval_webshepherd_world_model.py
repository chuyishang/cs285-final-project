#!/usr/bin/env python3
"""
eval_webshepherd_world_model.py

Evaluate WebShepherd (Dreamer-7B, a Qwen2-VL model) on pairwise next-state
world-model prediction using a generative matching pipeline.

Dataset schema: same pairwise format as eval_world_model.py
  pair_id, task_id, goal, domain, step_index, history, current_state,
  candidates: { gold: { action, next_obs, ... },
                negative: { action, next_obs, negative_type, soft_negative, ... } }

Evaluation pipeline:
    Stage 1 — World-model generation (WebShepherd VLM):
        Model sees the current page screenshot, goal, action history, and the
        gold action, then freely predicts the state changes:
            "State changes: ..."

    Stage 2 — Matching judge (GPT-4o):
        GPT-4o is shown the predicted state changes plus both candidate next
        states (accessibility trees) and picks which candidate better matches:
            <answer>A or B</answer>

    Accuracy is measured on whether the judge selects the gold candidate.

Multi-GPU usage (data-parallel, one full model copy per GPU):
    python src/eval_webshepherd_world_model.py \\
        --dataset ./val_pairwise.jsonl \\
        --model_name /path/to/Dreamer-7B \\
        --num_gpus 4 \\
        --batch_size 2 \\
        --output_file results.json

Single-GPU usage:
    python src/eval_webshepherd_world_model.py \\
        --dataset ./val_pairwise.jsonl \\
        --model_name /path/to/Dreamer-7B \\
        --output_file results.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import torch
from torch import multiprocessing as mp
from datasets import load_dataset, load_from_disk
from openai import OpenAI
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

WEBDREAMER_PROMPT = (
    "You are an agent that predicts the effect of an action on a webpage. "
    "You will be given a screenshot of a webpage, a sequence of actions and "
    "state changes applied to the initial screenshot, and an operation to perform "
    "on the webpage. You are required to predict the new changes that will occur "
    "on the webpage after the operation is performed, such as the appearance of "
    "new elements, the disappearance of existing elements, or changes in the "
    "content of existing elements. The operation type and the element to operate "
    "will be provided in the prompt. Directly output State changes:... and don't "
    "output anything else. Try to be as comprehensive and detailed as possible.\n"
    "Based on the initial screenshot and the changes to the webpage, please predict "
    "the changes after action:"
)

SYSTEM_PROMPT_GPT_JUDGE = (
    "You are evaluating web browser state predictions. "
    "You will be shown a predicted next page state and two candidate actual next "
    "states (as accessibility trees). Determine which candidate better matches "
    "the predicted state.\n\n"
    "Respond in this exact format:\n"
    "<answer>A or B</answer>"
)


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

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


def build_webshepherd_prompt(
    goal: str,
    current_action: str,
    history: list[dict] | None,
    history_turns: int,
) -> str:
    parts = [WEBDREAMER_PROMPT]
    parts.append(f"\nTask Goal: {goal}")

    hist = _history_block(history or [], history_turns)
    if hist:
        parts.append(f"\n{hist}")

    parts.append(f"\nCurrent Action: {current_action}")
    parts.append("\nState changes:")

    return "\n".join(parts)


def build_judge_user_message(
    predicted_state: str,
    next_obs_a: str,
    next_obs_b: str,
    max_obs_chars: int,
    current_obs: str | None = None,
) -> str:
    if current_obs is not None:
        predicted_section = (
            f"Predicted next state:\n"
            f"Current state accessibility tree:\n{_truncate(current_obs, max_obs_chars)}\n\n"
            f"Predicted changes:\n{_truncate(predicted_state, max_obs_chars)}"
        )
    else:
        predicted_section = f"Predicted next state:\n{_truncate(predicted_state, max_obs_chars)}"
    parts = [
        predicted_section,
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
    current_obs: str | None = None,
) -> dict[str, Any]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_GPT_JUDGE},
        {"role": "user", "content": build_judge_user_message(
            predicted_state=predicted_state,
            next_obs_a=next_obs_a,
            next_obs_b=next_obs_b,
            max_obs_chars=args.max_obs_chars,
            current_obs=current_obs if getattr(args, "judge_with_current_ax", False) else None,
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


# ---------------------------------------------------------------------------
# Position assignment (deterministic per pair_id)
# ---------------------------------------------------------------------------

def gold_position(pair_id: str) -> str:
    digest = int(hashlib.md5(pair_id.encode()).hexdigest(), 16)
    return "A" if digest % 2 == 0 else "B"


# ---------------------------------------------------------------------------
# Example extraction
# ---------------------------------------------------------------------------

def extract_example(raw: dict, screenshot_remap: tuple[str, str] | None = None) -> dict | None:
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
    gold_next_obs = gold.get("next_obs") or ""
    neg_next_obs = negative.get("next_obs") or ""

    if not gold_next_obs or not neg_next_obs:
        return None

    current_obs = current_state.get("obs") or current_state.get("accessibility_tree") or None

    screenshot = current_state.get("screenshot") or None
    if not screenshot:
        return None
    if not os.path.exists(screenshot) and screenshot_remap:
        old, new = screenshot_remap
        if screenshot.startswith(old):
            screenshot = new + screenshot[len(old):]
    if not os.path.exists(screenshot):
        return None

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
        "screenshot": screenshot,
        "history": raw.get("history") or [],
        "current_obs": current_obs,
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
        "eval_mode": "generative_webshepherd",
        "model_name": args.model_name,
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
# WebShepherd inference (batched)
# ---------------------------------------------------------------------------

def predict_next_state_batch(
    model: Any,
    processor: Any,
    prompts: list[str],
    screenshot_paths: list[str],
    args: argparse.Namespace,
) -> list[str]:
    """Run a batch of examples through the VLM. Uses left-padding for batched generation."""
    images = [Image.open(p).convert("RGB") for p in screenshot_paths]

    messages_list = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        for img, prompt in zip(images, prompts)
    ]

    texts = [
        processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in messages_list
    ]

    orig_padding_side = processor.tokenizer.padding_side
    processor.tokenizer.padding_side = "left"

    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding=True,
    ).to(model.device)

    processor.tokenizer.padding_side = orig_padding_side

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
        )

    prompt_len = inputs["input_ids"].shape[1]
    return [
        processor.decode(output_ids[i][prompt_len:], skip_special_tokens=True).strip()
        for i in range(len(prompts))
    ]


# ---------------------------------------------------------------------------
# Per-GPU worker (called by mp.spawn)
# ---------------------------------------------------------------------------

def _worker(rank: int, num_gpus: int, args: argparse.Namespace, out_paths: list[str]) -> None:
    """Loads a shard of the dataset and runs batched eval on GPU `rank`."""
    torch.cuda.set_device(rank)

    dataset = load_eval_dataset(args)
    if args.max_examples is not None:
        dataset = dataset.select(range(min(args.max_examples, len(dataset))))
    shard = dataset.shard(num_shards=num_gpus, index=rank, contiguous=True)

    processor = AutoProcessor.from_pretrained(args.model_name)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
        device_map={"": rank},
    )
    model.eval()

    gpt_client = OpenAI(api_key=args.openai_api_key or os.environ.get("OPENAI_API_KEY"))

    valid_examples: list[dict] = []
    skipped = 0
    for raw_example in shard:
        ex = extract_example(dict(raw_example), screenshot_remap=args.screenshot_remap)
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
    batch_iter = range(0, len(valid_examples), args.batch_size)
    for i in tqdm(batch_iter, desc=f"GPU {rank}", position=rank, leave=True):
        batch = valid_examples[i : i + args.batch_size]

        prompts = [
            build_webshepherd_prompt(
                goal=ex["goal"] or "",
                current_action=ex["action"],
                history=ex["history"],
                history_turns=args.history_turns,
            )
            for ex in batch
        ]
        raw_outputs = predict_next_state_batch(
            model, processor, prompts, [ex["screenshot"] for ex in batch], args
        )

        # Parallel GPT judge calls for the batch.
        def _judge(idx: int) -> tuple[int, dict]:
            ex = batch[idx]
            return idx, call_gpt_judge(
                client=gpt_client,
                predicted_state=raw_outputs[idx],
                next_obs_a=ex["next_obs_a"],
                next_obs_b=ex["next_obs_b"],
                args=args,
                current_obs=ex["current_obs"],
            )

        judge_results: list[dict | None] = [None] * len(batch)
        with ThreadPoolExecutor(max_workers=min(16, len(batch))) as executor:
            for future in as_completed({executor.submit(_judge, j): j for j in range(len(batch))}):
                j, result = future.result()
                judge_results[j] = result

        for ex, raw_output, judge_result in zip(batch, raw_outputs, judge_results):
            prediction = judge_result.get("prediction")
            is_correct = prediction == ex["label"] if prediction is not None else False
            results.append({
                "pair_id": ex["pair_id"],
                "task_id": ex["task_id"],
                "domain": ex["domain"],
                "step_index": ex["step_index"],
                "action": ex["action"],
                "label": ex["label"],
                "correct": is_correct,
                "negative_type": ex["negative_type"],
                "soft_negative": ex["soft_negative"],
                "raw_output": raw_output,
                **judge_result,
            })

    with open(out_paths[rank], "w") as f:
        json.dump({"results": results, "skipped": skipped}, f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    num_gpus = args.num_gpus
    if num_gpus is None:
        num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    num_gpus = max(1, num_gpus)

    print(f"Model         : {args.model_name}")
    print(f"Dataset       : {args.dataset}")
    print(f"GPUs          : {num_gpus}")
    print(f"Batch size    : {args.batch_size}")
    print(f"Judge model   : {args.judge_model}")

    api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OpenAI API key required — pass --openai_api_key or set OPENAI_API_KEY."
        )

    if num_gpus > 1:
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

        processor = AutoProcessor.from_pretrained(args.model_name)
        model = Qwen2VLForConditionalGeneration.from_pretrained(
            args.model_name,
            torch_dtype=torch.bfloat16 if args.bf16 else torch.float32,
            device_map="auto",
        )
        model.eval()

        gpt_client = OpenAI(api_key=api_key)

        valid_examples: list[dict] = []
        total_skipped = 0
        for raw_example in dataset:
            ex = extract_example(dict(raw_example), screenshot_remap=args.screenshot_remap)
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

        print(f"  {len(valid_examples)} valid examples ({total_skipped} skipped)")

        all_results = []
        for i in tqdm(range(0, len(valid_examples), args.batch_size), desc="Evaluating"):
            batch = valid_examples[i : i + args.batch_size]

            prompts = [
                build_webshepherd_prompt(
                    goal=ex["goal"] or "",
                    current_action=ex["action"],
                    history=ex["history"],
                    history_turns=args.history_turns,
                )
                for ex in batch
            ]
            raw_outputs = predict_next_state_batch(
                model, processor, prompts, [ex["screenshot"] for ex in batch], args
            )

            # Parallel GPT judge calls for the batch.
            def _judge(idx: int) -> tuple[int, dict]:
                ex = batch[idx]
                return idx, call_gpt_judge(
                    client=gpt_client,
                    predicted_state=raw_outputs[idx],
                    next_obs_a=ex["next_obs_a"],
                    next_obs_b=ex["next_obs_b"],
                    args=args,
                    current_obs=ex["current_obs"],
                )

            judge_results: list[dict | None] = [None] * len(batch)
            with ThreadPoolExecutor(max_workers=min(16, len(batch))) as executor:
                for future in as_completed({executor.submit(_judge, j): j for j in range(len(batch))}):
                    j, result = future.result()
                    judge_results[j] = result

            for ex, raw_output, judge_result in zip(batch, raw_outputs, judge_results):
                prediction = judge_result.get("prediction")
                is_correct = prediction == ex["label"] if prediction is not None else False
                all_results.append({
                    "pair_id": ex["pair_id"],
                    "task_id": ex["task_id"],
                    "domain": ex["domain"],
                    "step_index": ex["step_index"],
                    "action": ex["action"],
                    "label": ex["label"],
                    "correct": is_correct,
                    "negative_type": ex["negative_type"],
                    "soft_negative": ex["soft_negative"],
                    "raw_output": raw_output,
                    **judge_result,
                })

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
        description="Evaluate WebShepherd (Dreamer-7B) on pairwise next-state world-model accuracy.",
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
    g.add_argument("--screenshot_remap", type=str, nargs=2, default=None,
                   metavar=("OLD_PREFIX", "NEW_PREFIX"),
                   help="Replace screenshot path prefix: OLD_PREFIX → NEW_PREFIX.")

    g = p.add_argument_group("Prompt")
    g.add_argument("--history_turns", type=int, default=4,
                   help="History steps to include as context (0 = none).")
    g.add_argument("--max_obs_chars", type=int, default=8000,
                   help="Max characters per accessibility tree string for the GPT judge.")

    g = p.add_argument_group("Model")
    g.add_argument("--model_name", type=str, default="/proj/mmfm/anish/models/Dreamer-7B")
    g.add_argument("--bf16", action="store_true", default=True)
    g.add_argument("--max_new_tokens", type=int, default=2048,
                   help="Max new tokens generated per example.")

    g = p.add_argument_group("Parallelism")
    g.add_argument("--num_gpus", type=int, default=None,
                   help="Number of GPUs for data-parallel eval. Defaults to all available GPUs.")
    g.add_argument("--batch_size", type=int, default=1,
                   help="Examples per forward pass per GPU. Increase for throughput (uses more VRAM).")

    g = p.add_argument_group("Judge (GPT-4o)")
    g.add_argument("--judge_model", type=str, default="gpt-4o",
                   help="OpenAI model used as the matching judge.")
    g.add_argument("--openai_api_key", type=str, default=None,
                   help="OpenAI API key (falls back to OPENAI_API_KEY env var).")
    g.add_argument("--judge_with_current_ax", action="store_true",
                   help="Provide the current state accessibility tree to the judge alongside the predicted changes.")

    g = p.add_argument_group("Output")
    g.add_argument("--output_file", type=str, default=None,
                   help="Write per-example results + summary to this JSON file.")

    return p.parse_args()


if __name__ == "__main__":
    main()
