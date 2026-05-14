#!/usr/bin/env python3
"""Generate natural-language world-model futures for Go-Browse candidates."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

from generate_go_browse_world_model_latents import (
    DEFAULT_MODEL_NAME,
    DEFAULT_SPLIT_DIR,
    SYSTEM_PROMPT_GENERATIVE,
    collect_jobs,
    format_prompt,
    load_world_model,
)


DEFAULT_OUTPUT_DIR = Path(
    "/scratch/current/shang/go-browse-wa-raw/"
    "world_model_texts/qwen3-8b-lang-rl-lora-1760steps_prompt_generate192"
)
PREDICTED_STATE_RE = re.compile(r"<predicted_state>\s*(.*?)\s*</predicted_state>", re.DOTALL | re.IGNORECASE)


def extract_predicted_state(text: str) -> str:
    match = PREDICTED_STATE_RE.search(text or "")
    if match:
        return match.group(1).strip()
    return (text or "").strip()


@torch.no_grad()
def generate_batch(
    tokenizer: Any,
    model: Any,
    records: list[dict[str, Any]],
    *,
    max_prompt_tokens: int,
    max_new_tokens: int,
    enable_thinking: bool,
    do_sample: bool,
    temperature: float,
    top_p: float,
) -> list[tuple[str, str]]:
    texts = [format_prompt(tokenizer, record["prompt"], enable_thinking) for record in records]
    tokenized = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_prompt_tokens,
        return_tensors="pt",
    )
    device = next(model.parameters()).device
    tokenized = {key: value.to(device) for key, value in tokenized.items()}
    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        generation_kwargs["temperature"] = temperature
        generation_kwargs["top_p"] = top_p
    outputs = model.generate(**tokenized, **generation_kwargs)
    generated = outputs[:, tokenized["input_ids"].shape[1] :]
    raw_outputs = tokenizer.batch_decode(generated, skip_special_tokens=True)
    return [(raw, extract_predicted_state(raw)) for raw in raw_outputs]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=Path, default=DEFAULT_SPLIT_DIR / "train.jsonl")
    parser.add_argument("--eval_path", type=Path, default=DEFAULT_SPLIT_DIR / "val.jsonl")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL_NAME)
    parser.add_argument("--axtree_field", choices=["obs", "obs_visible"], default="obs")
    parser.add_argument("--history_turns", type=int, default=-1)
    parser.add_argument("--max_obs_chars", type=int, default=8000)
    parser.add_argument("--max_prompt_tokens", type=int, default=8192)
    parser.add_argument("--max_new_tokens", type=int, default=192)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--attn_impl", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    parser.add_argument("--enable_thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include_no_action", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--limit_train_samples", type=int, default=None)
    parser.add_argument("--limit_eval_samples", type=int, default=None)
    parser.add_argument("--limit_candidates", type=int, default=None)
    parser.add_argument("--do_sample", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output dir is not empty: {args.output_dir}. Pass --overwrite to replace files.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    train_jobs, train_stats = collect_jobs(
        "train",
        args.train_path,
        axtree_field=args.axtree_field,
        history_turns=args.history_turns,
        max_obs_chars=args.max_obs_chars,
        include_no_action=args.include_no_action,
        limit_samples=args.limit_train_samples,
        limit_candidates=args.limit_candidates,
    )
    remaining_limit = None if args.limit_candidates is None else max(args.limit_candidates - len(train_jobs), 0)
    eval_jobs, eval_stats = collect_jobs(
        "val",
        args.eval_path,
        axtree_field=args.axtree_field,
        history_turns=args.history_turns,
        max_obs_chars=args.max_obs_chars,
        include_no_action=args.include_no_action,
        limit_samples=args.limit_eval_samples,
        limit_candidates=remaining_limit,
    )
    jobs = [*train_jobs, *eval_jobs]
    print(f"[jobs] train={len(train_jobs)} val={len(eval_jobs)} total={len(jobs)}")
    print(f"[train_stats] {json.dumps(dict(sorted(train_stats.items())), sort_keys=True)}")
    print(f"[eval_stats] {json.dumps(dict(sorted(eval_stats.items())), sort_keys=True)}")

    manifest = {
        "model_name": args.model_name,
        "text_source": "world_model_generated_predicted_state",
        "system_prompt": SYSTEM_PROMPT_GENERATIVE,
        "train_path": str(args.train_path),
        "eval_path": str(args.eval_path),
        "output_dir": str(args.output_dir),
        "axtree_field": args.axtree_field,
        "history_turns": args.history_turns,
        "max_obs_chars": args.max_obs_chars,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_new_tokens": args.max_new_tokens,
        "include_no_action": args.include_no_action,
        "enable_thinking": args.enable_thinking,
        "do_sample": args.do_sample,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "train_stats": dict(sorted(train_stats.items())),
        "eval_stats": dict(sorted(eval_stats.items())),
        "num_train_texts": len(train_jobs),
        "num_eval_texts": len(eval_jobs),
        "num_total_texts": len(jobs),
    }

    if args.dry_run:
        preview_path = args.output_dir / "dry_run_jobs_preview.jsonl"
        with preview_path.open("w", encoding="utf-8") as handle:
            for record in jobs[:20]:
                handle.write(json.dumps({key: value for key, value in record.items() if key != "prompt"}, sort_keys=True) + "\n")
        (args.output_dir / "manifest.json").write_text(
            json.dumps({**manifest, "dry_run": True}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"[dry_run] wrote {preview_path}")
        return

    tokenizer, model, model_load_type = load_world_model(args)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    index_path = args.output_dir / "index.jsonl"
    stats: Counter[str] = Counter()
    with index_path.open("w", encoding="utf-8") as handle:
        for start in tqdm(range(0, len(jobs), args.batch_size), desc="generating"):
            batch = jobs[start : start + args.batch_size]
            outputs = generate_batch(
                tokenizer,
                model,
                batch,
                max_prompt_tokens=args.max_prompt_tokens,
                max_new_tokens=args.max_new_tokens,
                enable_thinking=args.enable_thinking,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
            )
            for record, (raw_output, predicted_state) in zip(batch, outputs, strict=True):
                slim = {key: value for key, value in record.items() if key != "prompt"}
                slim["raw_output"] = raw_output
                slim["predicted_state"] = predicted_state
                slim["raw_output_chars"] = len(raw_output)
                slim["predicted_state_chars"] = len(predicted_state)
                handle.write(json.dumps(slim, sort_keys=True) + "\n")
                stats["records_written"] += 1
                if predicted_state:
                    stats["nonempty_predicted_state"] += 1
                else:
                    stats["empty_predicted_state"] += 1
            handle.flush()

    (args.output_dir / "manifest.json").write_text(
        json.dumps(
            {
                **manifest,
                "dry_run": False,
                "model_load_type": model_load_type,
                "precision": args.precision,
                "attn_impl": args.attn_impl,
                "batch_size": args.batch_size,
                "generation_stats": dict(sorted(stats.items())),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[done] wrote {stats['records_written']} generated futures to {args.output_dir}")


if __name__ == "__main__":
    main()
