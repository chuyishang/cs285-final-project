#!/usr/bin/env python3
"""Evaluate next-state DPO checkpoints by gold-vs-negative log probability."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any

import torch
import torch.multiprocessing as mp
from tqdm import tqdm
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from dpo_trainer_next_state import (
    convert_row,
    load_raw_dataset,
    patch_peft_tensor_parallel_compat,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate next-state DPO checkpoints with completion log-prob preference accuracy."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--dataset_split", default="train")
    parser.add_argument("--dataset_subset", default=None)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--output_file", required=True)
    parser.add_argument("--attn_impl", choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--history_turns", type=int, default=4)
    parser.add_argument("--state_source", choices=["raw", "visible", "prefer_visible"], default="raw")
    parser.add_argument("--state_repr", choices=["full", "compact"], default="compact")
    parser.add_argument("--max_obs_chars", type=int, default=2048)
    parser.add_argument("--max_next_obs_chars", type=int, default=2048)
    parser.add_argument("--max_prompt_tokens", type=int, default=4096)
    parser.add_argument("--max_completion_tokens", type=int, default=4096)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_gpus", type=int, default=1)
    parser.add_argument("--max_examples", type=int, default=0)
    parser.add_argument("--use_chat_template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--exclude_soft_negatives", action="store_true")
    parser.add_argument("--negative_types", nargs="+", default=None)
    parser.add_argument("--wandb_project", default=None)
    parser.add_argument("--wandb_run_id", default=None)
    parser.add_argument("--wandb_run_name", default=None)
    return parser.parse_args()


def _load_rows(args: argparse.Namespace, tokenizer: Any) -> list[dict[str, Any]]:
    raw_dataset = load_raw_dataset(args.dataset, args.dataset_split, args.dataset_subset)
    rows: list[dict[str, Any]] = []
    negative_types = set(args.negative_types) if args.negative_types else None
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
        rows.append(row)
        if args.max_examples and len(rows) >= args.max_examples:
            break
    if not rows:
        raise ValueError(f"No usable samples found in {args.dataset}")
    return rows


def _is_peft_model(model_name: str) -> bool:
    path = Path(model_name)
    if path.is_dir() and (path / "adapter_config.json").is_file():
        return True
    try:
        PeftConfig.from_pretrained(model_name)
        return True
    except Exception:
        return False


def _load_eval_model(model_name: str, args: argparse.Namespace, device_map: Any) -> Any:
    torch_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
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

def _encode_candidate(
    tokenizer: Any,
    prompt: str,
    completion: str,
    *,
    max_prompt_tokens: int,
    max_completion_tokens: int,
    max_length: int,
) -> tuple[list[int], int]:
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    completion_ids = tokenizer(completion, add_special_tokens=False).input_ids

    if max_prompt_tokens > 0:
        prompt_ids = prompt_ids[-max_prompt_tokens:]
    if max_completion_tokens > 0:
        completion_ids = completion_ids[:max_completion_tokens]

    if len(completion_ids) >= max_length:
        completion_ids = completion_ids[: max_length - 1]
        prompt_ids = prompt_ids[-1:]
    elif len(prompt_ids) + len(completion_ids) > max_length:
        prompt_budget = max(1, max_length - len(completion_ids))
        prompt_ids = prompt_ids[-prompt_budget:]

    return prompt_ids + completion_ids, len(prompt_ids)


def _candidate_logps(
    model: Any,
    tokenizer: Any,
    batch: list[dict[str, Any]],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    encoded: list[tuple[list[int], int, str]] = []
    for row in batch:
        encoded.append((
            *_encode_candidate(
                tokenizer,
                row["prompt"],
                row["chosen"],
                max_prompt_tokens=args.max_prompt_tokens,
                max_completion_tokens=args.max_completion_tokens,
                max_length=args.max_length,
            ),
            "chosen",
        ))
        encoded.append((
            *_encode_candidate(
                tokenizer,
                row["prompt"],
                row["rejected"],
                max_prompt_tokens=args.max_prompt_tokens,
                max_completion_tokens=args.max_completion_tokens,
                max_length=args.max_length,
            ),
            "rejected",
        ))

    max_len = max(len(ids) for ids, _, _ in encoded)
    pad_id = tokenizer.pad_token_id
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    completion_starts: list[int] = []
    sequence_lens: list[int] = []
    for ids, completion_start, _ in encoded:
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        attention_mask.append([1] * len(ids) + [0] * pad)
        completion_starts.append(completion_start)
        sequence_lens.append(len(ids))

    device = model.device
    input_tensor = torch.tensor(input_ids, dtype=torch.long, device=device)
    mask_tensor = torch.tensor(attention_mask, dtype=torch.long, device=device)

    with torch.inference_mode():
        logits = model(input_ids=input_tensor, attention_mask=mask_tensor).logits
        log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
        labels = input_tensor[:, 1:]
        token_logps = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    scores: list[dict[str, float | int]] = []
    for i, (_, completion_start, _) in enumerate(encoded):
        start = max(0, completion_start - 1)
        end = max(start, sequence_lens[i] - 1)
        selected = token_logps[i, start:end]
        total = float(selected.sum().item()) if selected.numel() else float("-inf")
        count = int(selected.numel())
        avg = total / count if count else float("-inf")
        scores.append({"logp": total, "avg_logp": avg, "tokens": count})

    results: list[dict[str, Any]] = []
    for row_idx, row in enumerate(batch):
        chosen = scores[2 * row_idx]
        rejected = scores[2 * row_idx + 1]
        margin = float(chosen["logp"]) - float(rejected["logp"])
        avg_margin = float(chosen["avg_logp"]) - float(rejected["avg_logp"])
        results.append({
            "pair_id": row.get("pair_id", ""),
            "task_id": row.get("task_id", ""),
            "domain": row.get("domain", ""),
            "negative_type": row.get("negative_type", "unknown"),
            "soft_negative": bool(row.get("soft_negative", False)),
            "chosen_logp": chosen["logp"],
            "rejected_logp": rejected["logp"],
            "logp_margin": margin,
            "correct_logp": margin > 0,
            "chosen_avg_logp": chosen["avg_logp"],
            "rejected_avg_logp": rejected["avg_logp"],
            "avg_logp_margin": avg_margin,
            "correct_avg_logp": avg_margin > 0,
            "chosen_tokens": chosen["tokens"],
            "rejected_tokens": rejected["tokens"],
        })
    return results


def _worker(payload: tuple[int, list[dict[str, Any]], argparse.Namespace]) -> list[dict[str, Any]]:
    rank, rows, args = payload
    patch_peft_tensor_parallel_compat()
    if torch.cuda.is_available():
        torch.cuda.set_device(rank)
        device_map: Any = {"": rank}
    else:
        device_map = None

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = _load_eval_model(args.model_name, args, device_map=device_map)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False

    results: list[dict[str, Any]] = []
    iterator = range(0, len(rows), args.batch_size)
    disable_tqdm = rank != 0
    for start in tqdm(iterator, desc=f"GPU {rank}", disable=disable_tqdm):
        results.extend(_candidate_logps(model, tokenizer, rows[start:start + args.batch_size], args))
    return results


def _summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_domain: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        by_type[str(result["negative_type"])].append(result)
        by_domain[str(result["domain"])].append(result)

    def _group_metrics(items: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "samples": len(items),
            "accuracy_logp": sum(bool(r["correct_logp"]) for r in items) / len(items),
            "accuracy_avg_logp": sum(bool(r["correct_avg_logp"]) for r in items) / len(items),
            "mean_logp_margin": mean(float(r["logp_margin"]) for r in items),
            "mean_avg_logp_margin": mean(float(r["avg_logp_margin"]) for r in items),
        }

    negative_type_counts = Counter(str(r["negative_type"]) for r in results)
    return {
        "samples": total,
        "accuracy_logp": sum(bool(r["correct_logp"]) for r in results) / total,
        "accuracy_avg_logp": sum(bool(r["correct_avg_logp"]) for r in results) / total,
        "mean_logp_margin": mean(float(r["logp_margin"]) for r in results),
        "mean_avg_logp_margin": mean(float(r["avg_logp_margin"]) for r in results),
        "negative_type_counts": dict(sorted(negative_type_counts.items())),
        "by_negative_type": {
            key: _group_metrics(items)
            for key, items in sorted(by_type.items())
        },
        "by_domain": {
            key: _group_metrics(items)
            for key, items in sorted(by_domain.items())
        },
    }


def _log_wandb(args: argparse.Namespace, summary: dict[str, Any]) -> None:
    if not args.wandb_project and not args.wandb_run_id:
        return
    import wandb

    run = wandb.init(
        project=args.wandb_project,
        id=args.wandb_run_id or None,
        name=args.wandb_run_name or None,
        resume="allow" if args.wandb_run_id else None,
    )
    flat: dict[str, float | int] = {
        "eval_logprob/samples": summary["samples"],
        "eval_logprob/accuracy_logp": summary["accuracy_logp"],
        "eval_logprob/accuracy_avg_logp": summary["accuracy_avg_logp"],
        "eval_logprob/mean_logp_margin": summary["mean_logp_margin"],
        "eval_logprob/mean_avg_logp_margin": summary["mean_avg_logp_margin"],
    }
    for neg_type, metrics in summary["by_negative_type"].items():
        prefix = f"eval_logprob/by_negative_type/{neg_type}"
        flat[f"{prefix}/samples"] = metrics["samples"]
        flat[f"{prefix}/accuracy_logp"] = metrics["accuracy_logp"]
        flat[f"{prefix}/accuracy_avg_logp"] = metrics["accuracy_avg_logp"]
        flat[f"{prefix}/mean_logp_margin"] = metrics["mean_logp_margin"]
        flat[f"{prefix}/mean_avg_logp_margin"] = metrics["mean_avg_logp_margin"]
    wandb.log(flat)
    for key, value in flat.items():
        run.summary[key] = value
    wandb.finish()


def main() -> None:
    args = parse_args()
    patch_peft_tensor_parallel_compat()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    rows = _load_rows(args, tokenizer)
    print(f"Evaluating {len(rows)} samples from {args.dataset}")

    num_gpus = args.num_gpus if torch.cuda.is_available() else 1
    num_gpus = max(1, min(num_gpus, len(rows)))
    shards = [rows[i::num_gpus] for i in range(num_gpus)]
    if num_gpus == 1:
        results = _worker((0, shards[0], args))
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=num_gpus, mp_context=ctx) as executor:
            futures = [
                executor.submit(_worker, (rank, shard, args))
                for rank, shard in enumerate(shards)
            ]
            results = []
            for future in futures:
                results.extend(future.result())

    results.sort(key=lambda r: r["pair_id"])
    summary = _summarize(results)
    output = {
        "model_name": args.model_name,
        "dataset": args.dataset,
        "dataset_split": args.dataset_split,
        "state_source": args.state_source,
        "state_repr": args.state_repr,
        "max_obs_chars": args.max_obs_chars,
        "max_next_obs_chars": args.max_next_obs_chars,
        "max_length": args.max_length,
        "summary": summary,
        "results": results,
    }
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output_file).open("w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    _log_wandb(args, summary)
    print(json.dumps(summary, indent=2))
    print(f"Wrote {args.output_file}")


if __name__ == "__main__":
    main()
