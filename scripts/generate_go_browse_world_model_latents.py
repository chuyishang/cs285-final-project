#!/usr/bin/env python3
"""Generate offline world-model latents for Go-Browse candidate actions.

For each executable candidate action in grouped train/val samples, this script
runs a frozen causal-LM world model on the inference-time prompt:

    task + history + current accessibility tree + candidate action

and stores z_{t+1} as the final-token hidden state from the model. This is the
latent the model has immediately before predicting the next-state text, so it is
available for the same inputs at inference time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_SPLIT_DIR = Path(
    "/scratch/current/shang/go-browse-wa-raw/"
    "grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/"
    "splits/task_80_20_seed42"
)
DEFAULT_OUTPUT_DIR = Path(
    "/scratch/current/shang/go-browse-wa-raw/"
    "world_model_latents/qwen3-8b-lang-rl-lora-1760steps_prompt_last"
)
DEFAULT_MODEL_NAME = "Anish13/qwen3-8b-lang-rl-lora-1760steps"
SYSTEM_PROMPT_GENERATIVE = (
    "You are a web browser world model. "
    "Given the current page state (as an accessibility tree), prior action history "
    "(when provided), and an action that was performed, predict what the next page "
    "state would look like. Use the history to understand the broader context of "
    "the task, but focus on the effect of the most recent action. "
    "Do not hedge - commit to a specific prediction.\n\n"
    "Respond in this exact format:\n"
    "<predicted_state>Your prediction of the next page state</predicted_state>"
)


def patch_peft_tensor_parallel_compat() -> None:
    try:
        import transformers.integrations.tensor_parallel as tensor_parallel
    except Exception as exc:
        print(f"[warning] could not inspect Transformers tensor_parallel module: {exc}")
        return
    if hasattr(tensor_parallel, "EmbeddingParallel"):
        return
    if hasattr(tensor_parallel, "RowwiseParallel"):
        tensor_parallel.EmbeddingParallel = tensor_parallel.RowwiseParallel
        print("[compat] aliased tensor_parallel.EmbeddingParallel to RowwiseParallel for PEFT")


def first_string(*values: Any) -> str:
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            if value:
                return value
        else:
            return str(value)
    return ""


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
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
                raise ValueError(f"Expected object on {path}:{line_no}")
            rows.append(obj)
    return rows


def iter_candidates(sample: dict[str, Any]) -> list[tuple[Any, dict[str, Any]]]:
    candidates = sample.get("candidates")
    if isinstance(candidates, list):
        return [(idx, c) for idx, c in enumerate(candidates) if isinstance(c, dict)]
    if isinstance(candidates, dict):
        return [(key, c) for key, c in candidates.items() if isinstance(c, dict)]
    return []


def candidate_is_gold(key: Any, candidate: dict[str, Any]) -> bool:
    if key in {"gold", "positive"}:
        return True
    label = str(candidate.get("label", candidate.get("type", candidate.get("candidate_id", "")))).lower()
    return bool(candidate.get("is_gold", False)) or label in {"gold", "positive"} or candidate.get("candidate_id") == "gold"


def candidate_is_soft(candidate: dict[str, Any]) -> bool:
    values = [
        candidate.get("soft_negative"),
        candidate.get("negative_type"),
        candidate.get("source"),
        candidate.get("type"),
        candidate.get("candidate_type"),
    ]
    return any(value is True or str(value).lower() in {"soft", "soft_negative"} for value in values)


def negative_type(candidate: dict[str, Any]) -> str:
    if candidate_is_soft(candidate):
        return "soft_negative"
    return first_string(candidate.get("negative_type"), candidate.get("type"), "unknown")


def stable_sample_id(sample: dict[str, Any]) -> str:
    parts = [
        first_string(sample.get("task_id")),
        first_string(sample.get("step_index")),
        first_string(sample.get("raw_step_index")),
        first_string(sample.get("source_file")),
    ]
    joined = ":".join(parts)
    if joined.strip(":"):
        return joined
    return hashlib.sha256(json.dumps(sample, sort_keys=True).encode("utf-8")).hexdigest()


def stable_candidate_id(sample_id: str, key: Any, candidate: dict[str, Any]) -> str:
    parts = [
        sample_id,
        str(key),
        first_string(candidate.get("candidate_id")),
        first_string(candidate.get("label")),
        first_string(candidate.get("next_state"), candidate.get("next_state_id")),
        first_string(candidate.get("action")),
    ]
    digest = hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"{key}:{digest}"


def truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... truncated ...]"


def history_block(history: Any, history_turns: int) -> str | None:
    if not isinstance(history, list) or not history:
        return None
    states = history if history_turns < 0 else history[-history_turns:]
    lines: list[str] = []
    for state in states:
        if not isinstance(state, dict):
            continue
        action = first_string(state.get("action_to_next"), state.get("action_from_prev"))
        entry = f"  URL: {first_string(state.get('url'))}"
        if action:
            entry += f"\n  Action: {action}"
        lines.append(entry)
    if not lines:
        return None
    return "Action history (most recent last):\n" + "\n---\n".join(lines)


def build_world_model_prompt(
    sample: dict[str, Any],
    candidate: dict[str, Any],
    *,
    axtree_field: str,
    history_turns: int,
    max_obs_chars: int,
) -> str:
    current_state = sample.get("current_state") if isinstance(sample.get("current_state"), dict) else {}
    current_obs = first_string(current_state.get(axtree_field), current_state.get("obs"), current_state.get("obs_visible"))
    action = first_string(candidate.get("action"))
    parts: list[str] = []
    goal = first_string(sample.get("goal"), sample.get("instruction"))
    if goal:
        parts.append(f"Task goal: {goal}")
    hist = history_block(sample.get("history"), history_turns)
    if hist:
        parts.append(hist)
    if current_obs:
        parts.append(f"Current page state (accessibility tree):\n{truncate(current_obs, max_obs_chars)}")
    parts.append(f"Action performed: {action}")
    parts.append("Predict the next page state after this action.")
    return "\n\n".join(parts)


def collect_jobs(
    split_name: str,
    path: Path,
    *,
    axtree_field: str,
    history_turns: int,
    max_obs_chars: int,
    include_no_action: bool,
    limit_samples: int | None,
    limit_candidates: int | None,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    jobs: list[dict[str, Any]] = []
    stats: Counter[str] = Counter()
    if limit_candidates is not None and limit_candidates <= 0:
        return jobs, stats
    for sample_index, sample in enumerate(read_jsonl(path)):
        stats["source_samples"] += 1
        if limit_samples is not None and sample_index >= limit_samples:
            break
        sample_id = stable_sample_id(sample)
        candidates = iter_candidates(sample)
        if not candidates:
            stats["missing_candidates"] += 1
            continue
        for key, candidate in candidates:
            stats["source_candidates"] += 1
            action = first_string(candidate.get("action"))
            if not action and not include_no_action:
                stats["skipped_missing_action"] += 1
                continue
            prompt = build_world_model_prompt(
                sample,
                candidate,
                axtree_field=axtree_field,
                history_turns=history_turns,
                max_obs_chars=max_obs_chars,
            )
            record = {
                "split": split_name,
                "source_path": str(path),
                "source_sample_index": sample_index,
                "sample_id": sample_id,
                "candidate_id": stable_candidate_id(sample_id, key, candidate),
                "candidate_key": str(key),
                "task_id": first_string(sample.get("task_id")),
                "domain": first_string(sample.get("domain"), "unknown"),
                "step_index": sample.get("step_index"),
                "raw_step_index": sample.get("raw_step_index"),
                "is_gold": candidate_is_gold(key, candidate),
                "is_soft_negative": candidate_is_soft(candidate),
                "negative_type": "gold" if candidate_is_gold(key, candidate) else negative_type(candidate),
                "action": action,
                "next_state": first_string(candidate.get("next_state"), candidate.get("next_state_id")),
                "next_url": first_string(candidate.get("next_url")),
                "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "prompt_chars": len(prompt),
                "prompt": prompt,
            }
            jobs.append(record)
            stats["kept_candidates"] += 1
            if candidate_is_gold(key, candidate):
                stats["gold_candidates"] += 1
            elif candidate_is_soft(candidate):
                stats["soft_negative_candidates"] += 1
            else:
                stats[f"{negative_type(candidate)}_candidates"] += 1
            if limit_candidates is not None and len(jobs) >= limit_candidates:
                return jobs, stats
    return jobs, stats


def format_prompt(tokenizer: Any, prompt: str, enable_thinking: bool) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_GENERATIVE},
        {"role": "user", "content": prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def load_world_model(args: argparse.Namespace):
    patch_peft_tensor_parallel_compat()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16 if args.precision == "fp16" else torch.float32
    try:
        from peft import AutoPeftModelForCausalLM

        model = AutoPeftModelForCausalLM.from_pretrained(
            args.model_name,
            torch_dtype=dtype,
            device_map="auto",
            attn_implementation=args.attn_impl,
        )
        model_load_type = "AutoPeftModelForCausalLM"
    except Exception as exc:
        print(f"[warning] AutoPeftModelForCausalLM load failed, falling back to AutoModelForCausalLM: {exc}")
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            torch_dtype=dtype,
            device_map="auto",
            attn_implementation=args.attn_impl,
        )
        model_load_type = "AutoModelForCausalLM"
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    return tokenizer, model, model_load_type


@torch.no_grad()
def encode_batch(
    tokenizer: Any,
    model: Any,
    records: list[dict[str, Any]],
    *,
    max_prompt_tokens: int,
    enable_thinking: bool,
    l2_normalize: bool,
) -> torch.Tensor:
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
    outputs = model(**tokenized, output_hidden_states=True, use_cache=False, return_dict=True)
    hidden = outputs.hidden_states[-1]
    last_indices = tokenized["attention_mask"].sum(dim=1) - 1
    latents = hidden[torch.arange(hidden.shape[0], device=hidden.device), last_indices]
    if l2_normalize:
        latents = torch.nn.functional.normalize(latents.float(), p=2, dim=-1).to(hidden.dtype)
    return latents.detach().to(torch.float16).cpu()


def write_shard(output_dir: Path, shard_index: int, latents: list[torch.Tensor], records: list[dict[str, Any]]) -> dict[str, Any]:
    shard_name = f"latents-{shard_index:05d}.pt"
    shard_path = output_dir / shard_name
    tensor = torch.cat(latents, dim=0)
    slim_records = []
    for row_index, record in enumerate(records):
        slim = {key: value for key, value in record.items() if key != "prompt"}
        slim["latent_file"] = shard_name
        slim["latent_row"] = row_index
        slim_records.append(slim)
    torch.save({"latents": tensor, "records": slim_records}, shard_path)
    return {
        "file": shard_name,
        "num_latents": int(tensor.shape[0]),
        "latent_dim": int(tensor.shape[1]),
        "dtype": str(tensor.dtype).replace("torch.", ""),
    }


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
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--shard_size", type=int, default=1024)
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--attn_impl", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    parser.add_argument("--enable_thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--l2_normalize", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include_no_action", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--limit_train_samples", type=int, default=None)
    parser.add_argument("--limit_eval_samples", type=int, default=None)
    parser.add_argument("--limit_candidates", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    if args.output_dir.exists() and any(args.output_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Output dir is not empty: {args.output_dir}. Pass --overwrite to replace manifest/index files.")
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

    base_manifest = {
        "model_name": args.model_name,
        "latent_definition": "last hidden state at the final non-padding prompt token after chat template with generation prompt",
        "latent_source": "world_model_prompt_last_hidden_state",
        "train_path": str(args.train_path),
        "eval_path": str(args.eval_path),
        "output_dir": str(args.output_dir),
        "axtree_field": args.axtree_field,
        "history_turns": args.history_turns,
        "max_obs_chars": args.max_obs_chars,
        "max_prompt_tokens": args.max_prompt_tokens,
        "include_no_action": args.include_no_action,
        "enable_thinking": args.enable_thinking,
        "l2_normalize": args.l2_normalize,
        "train_stats": dict(sorted(train_stats.items())),
        "eval_stats": dict(sorted(eval_stats.items())),
        "num_train_latents": len(train_jobs),
        "num_eval_latents": len(eval_jobs),
        "num_total_latents": len(jobs),
    }

    if args.dry_run:
        preview_path = args.output_dir / "dry_run_jobs_preview.jsonl"
        with preview_path.open("w", encoding="utf-8") as f:
            for record in jobs[:20]:
                f.write(json.dumps({key: value for key, value in record.items() if key != "prompt"}, sort_keys=True) + "\n")
        (args.output_dir / "manifest.json").write_text(json.dumps({**base_manifest, "dry_run": True}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"[dry_run] wrote {preview_path}")
        return

    tokenizer, model, model_load_type = load_world_model(args)
    index_path = args.output_dir / "index.jsonl"
    shard_records: list[dict[str, Any]] = []
    shard_latents: list[torch.Tensor] = []
    shard_files: list[dict[str, Any]] = []
    shard_index = 0

    with index_path.open("w", encoding="utf-8") as index_file:
        for start in tqdm(range(0, len(jobs), args.batch_size), desc="encoding"):
            batch = jobs[start : start + args.batch_size]
            latents = encode_batch(
                tokenizer,
                model,
                batch,
                max_prompt_tokens=args.max_prompt_tokens,
                enable_thinking=args.enable_thinking,
                l2_normalize=args.l2_normalize,
            )
            shard_latents.append(latents)
            shard_records.extend(batch)
            if sum(t.shape[0] for t in shard_latents) >= args.shard_size:
                info = write_shard(args.output_dir, shard_index, shard_latents, shard_records)
                shard_files.append(info)
                saved = torch.load(args.output_dir / info["file"], map_location="cpu", weights_only=False)["records"]
                for record in saved:
                    index_file.write(json.dumps(record, sort_keys=True) + "\n")
                index_file.flush()
                shard_index += 1
                shard_latents = []
                shard_records = []
        if shard_records:
            info = write_shard(args.output_dir, shard_index, shard_latents, shard_records)
            shard_files.append(info)
            saved = torch.load(args.output_dir / info["file"], map_location="cpu", weights_only=False)["records"]
            for record in saved:
                index_file.write(json.dumps(record, sort_keys=True) + "\n")

    manifest = {
        **base_manifest,
        "dry_run": False,
        "model_load_type": model_load_type,
        "precision": args.precision,
        "attn_impl": args.attn_impl,
        "batch_size": args.batch_size,
        "shard_size": args.shard_size,
        "shards": shard_files,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[done] wrote {len(jobs)} latents to {args.output_dir}")


if __name__ == "__main__":
    main()
