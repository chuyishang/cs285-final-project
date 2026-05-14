#!/usr/bin/env python3
"""Train graph-value reward models with generated natural-language futures.

This is a separate control path from the oracle-transition and hidden-latent
graph-value runs. It uses graph-distance value targets, but the reward model
input is the world model's generated natural-language predicted next state.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, TrainingArguments

from train_go_browse_graph_value_rm import (
    DEFAULT_PREFERENCE_TREE_DIR,
    GraphValueCollator,
    GraphValueIndex,
    GraphValueRewardTrainer,
    compute_gold_metrics,
    print_dataset_summary,
    resolve_output_dir,
)
from train_go_browse_listwise_rm import (
    DEFAULT_DATASET_DIR,
    candidate_is_gold,
    candidate_is_soft,
    candidate_scores,
    configure_lora,
    configure_wandb_env,
    extract_past_actions,
    first_string,
    format_past_actions,
    iter_candidates,
    negative_type,
    patch_peft_tensor_parallel_compat,
    read_jsonl,
    run_detailed_eval,
    setup_seed,
    stable_candidate_id,
    stable_sample_id,
    truncate_text,
    write_run_manifest,
)


FUTURE_TEXT_SYSTEM_PROMPT = (
    "You are scoring candidate web-agent actions. Given the user task, past "
    "actions, current browser state, candidate action, and a world model's "
    "natural-language predicted next state, assign a higher score to the "
    "candidate that best advances the task."
)
DEFAULT_RUN_NAME = "qwen3-1.7b-graph-value-rm-neg4-future-text-gamma095"
PAD_VALUE = 0.0
PREDICTED_STATE_RE = re.compile(r"<predicted_state>\s*(.*?)\s*</predicted_state>", re.DOTALL | re.IGNORECASE)


def extract_predicted_state(text: str) -> str:
    match = PREDICTED_STATE_RE.search(text or "")
    if match:
        return match.group(1).strip()
    return (text or "").strip()


class FutureTextCache:
    def __init__(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Missing future text cache: {path}")
        self.path = path
        self.by_split_candidate: dict[tuple[str, str], str] = {}
        self.by_candidate: dict[str, str] = {}
        self.stats: Counter[str] = Counter()
        self._load()

    def _iter_files(self) -> list[Path]:
        if self.path.is_file():
            return [self.path]
        files = sorted(self.path.glob("*.jsonl"))
        index = self.path / "index.jsonl"
        if index.exists() and index not in files:
            files.insert(0, index)
        return files

    def _load(self) -> None:
        files = self._iter_files()
        if not files:
            raise FileNotFoundError(f"No JSONL future-text files found in {self.path}")

        for path in files:
            with path.open("r", encoding="utf-8") as handle:
                for line_no, line in enumerate(handle, 1):
                    line = line.strip()
                    if not line:
                        continue
                    self.stats["records_seen"] += 1
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON on {path}:{line_no}: {exc}") from exc
                    if not isinstance(record, dict):
                        self.stats["skipped_non_object"] += 1
                        continue

                    candidate_id = first_string(record.get("candidate_id"), record.get("key"))
                    if not candidate_id:
                        self.stats["skipped_missing_candidate_id"] += 1
                        continue

                    predicted = first_string(
                        record.get("predicted_state"),
                        record.get("generated_state"),
                        record.get("future_text"),
                        record.get("raw_output"),
                    )
                    predicted = extract_predicted_state(predicted)
                    if not predicted:
                        self.stats["skipped_empty_prediction"] += 1
                        continue

                    split = first_string(record.get("split"))
                    if split:
                        self.by_split_candidate[(split, candidate_id)] = predicted
                    self.by_candidate[candidate_id] = predicted
                    self.stats["records_loaded"] += 1

        self.stats["unique_split_candidates"] = len(self.by_split_candidate)
        self.stats["unique_candidates"] = len(self.by_candidate)
        if not self.by_candidate:
            raise ValueError(f"No usable future text records loaded from {self.path}")

    def get(self, split: str, candidate_id: str) -> str | None:
        return self.by_split_candidate.get((split, candidate_id)) or self.by_candidate.get(candidate_id)


def build_future_text_candidate_text(
    sample: dict[str, Any],
    candidate: dict[str, Any],
    future_text: str,
    *,
    include_url: bool,
    include_action: bool,
    axtree_field: str,
    history_turns: int,
    max_current_obs_chars: int,
    max_future_text_chars: int,
) -> str:
    current_state = sample.get("current_state") if isinstance(sample.get("current_state"), dict) else {}
    goal = first_string(sample.get("goal"), sample.get("instruction"))
    current_obs = first_string(current_state.get(axtree_field), current_state.get("obs"), current_state.get("obs_visible"))
    action = first_string(candidate.get("action"))

    parts = [
        f"User task:\n{goal}",
        f"Past actions:\n{format_past_actions(extract_past_actions(sample.get('history'), history_turns))}",
    ]
    if include_url:
        parts.append(f"Current URL:\n{first_string(current_state.get('url'))}")
    parts.append(f"Current accessibility tree:\n{truncate_text(current_obs, max_current_obs_chars)}")
    if include_action:
        parts.append(f"Candidate action:\n{action}")
    parts.extend(
        [
            "World-model predicted next state:\n"
            f"{truncate_text(future_text, max_future_text_chars)}",
            "Score this predicted future for task progress.",
        ]
    )
    return "\n\n".join(parts)


class GraphValueFutureTextDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        path: Path,
        *,
        split_name: str,
        seed: int,
        graph_values: GraphValueIndex,
        future_text_cache: FutureTextCache,
        include_url: bool,
        include_action: bool,
        axtree_field: str,
        history_turns: int,
        max_current_obs_chars: int,
        max_future_text_chars: int,
        min_candidates: int,
        shuffle_candidates: bool,
        limit_samples: int | None,
        soft_negative_value_mode: str,
    ) -> None:
        self.path = path
        self.samples: list[dict[str, Any]] = []
        self.stats: Counter[str] = Counter()
        self.soft_hist: Counter[int] = Counter()
        self.candidate_count_hist: Counter[int] = Counter()
        self.negative_type_counts: Counter[str] = Counter()
        self.target_value_hist: Counter[str] = Counter()

        for raw in read_jsonl(path):
            converted = self._convert_sample(
                raw,
                split_name=split_name,
                seed=seed,
                graph_values=graph_values,
                future_text_cache=future_text_cache,
                include_url=include_url,
                include_action=include_action,
                axtree_field=axtree_field,
                history_turns=history_turns,
                max_current_obs_chars=max_current_obs_chars,
                max_future_text_chars=max_future_text_chars,
                min_candidates=min_candidates,
                shuffle_candidates=shuffle_candidates,
                soft_negative_value_mode=soft_negative_value_mode,
            )
            if converted is None:
                continue
            self.samples.append(converted)
            if limit_samples is not None and len(self.samples) >= limit_samples:
                break

        if not self.samples:
            raise ValueError(f"No usable grouped samples found in {path}")

    def _candidate_target(
        self,
        *,
        task_id: str,
        candidate: dict[str, Any],
        is_gold: bool,
        graph_values: GraphValueIndex,
        soft_negative_value_mode: str,
    ) -> tuple[float | None, int | None]:
        state_id = first_string(candidate.get("next_state"), candidate.get("next_state_id"))
        if not state_id:
            return None, None
        if candidate_is_soft(candidate) and not is_gold and soft_negative_value_mode == "zero":
            return 0.0, None
        value = graph_values.value(task_id, state_id)
        distance = graph_values.distance(task_id, state_id)
        if value is None:
            return None, None
        return value, distance

    def _convert_sample(
        self,
        sample: dict[str, Any],
        *,
        split_name: str,
        seed: int,
        graph_values: GraphValueIndex,
        future_text_cache: FutureTextCache,
        include_url: bool,
        include_action: bool,
        axtree_field: str,
        history_turns: int,
        max_current_obs_chars: int,
        max_future_text_chars: int,
        min_candidates: int,
        shuffle_candidates: bool,
        soft_negative_value_mode: str,
    ) -> dict[str, Any] | None:
        self.stats["source_samples"] += 1
        candidates = iter_candidates(sample)
        if not candidates:
            self.stats["dropped_missing_candidates"] += 1
            return None

        task_id = first_string(sample.get("task_id"))
        if task_id not in graph_values.value_by_task:
            self.stats["dropped_missing_task_graph"] += 1
            return None

        sample_id = stable_sample_id(sample)
        gold_entries: list[tuple[Any, dict[str, Any], str, float, int | None]] = []
        negative_entries: list[tuple[Any, dict[str, Any], str, float, int | None]] = []
        source_soft_negatives = 0

        for key, candidate in candidates:
            is_gold = candidate_is_gold(key, candidate)
            if (not is_gold) and candidate_is_soft(candidate):
                source_soft_negatives += 1

            if not first_string(candidate.get("action")):
                if is_gold:
                    self.stats["dropped_gold_missing_action"] += 1
                    return None
                self.stats["dropped_negative_missing_action"] += 1
                continue

            candidate_id = stable_candidate_id(sample_id, key, candidate)
            future_text = future_text_cache.get(split_name, candidate_id)
            if future_text is None:
                if is_gold:
                    self.stats["dropped_gold_missing_future_text"] += 1
                    return None
                self.stats["dropped_negative_missing_future_text"] += 1
                continue

            target_value, target_distance = self._candidate_target(
                task_id=task_id,
                candidate=candidate,
                is_gold=is_gold,
                graph_values=graph_values,
                soft_negative_value_mode=soft_negative_value_mode,
            )
            if target_value is None:
                if is_gold:
                    self.stats["dropped_gold_missing_graph_value"] += 1
                    return None
                self.stats["dropped_negative_missing_graph_value"] += 1
                continue

            entry = (key, candidate, future_text, target_value, target_distance)
            if is_gold:
                gold_entries.append(entry)
            else:
                negative_entries.append(entry)

        if len(gold_entries) != 1:
            self.stats["dropped_bad_gold_count"] += 1
            return None
        if len(gold_entries) + len(negative_entries) < min_candidates:
            self.stats["dropped_too_few_candidates"] += 1
            return None

        ordered = [*gold_entries, *negative_entries]
        if shuffle_candidates:
            rng = random.Random(f"{seed}:{sample_id}")
            rng.shuffle(ordered)

        gold_index = next(idx for idx, (key, candidate, _, _, _) in enumerate(ordered) if candidate_is_gold(key, candidate))
        target_values = [float(target_value) for _, _, _, target_value, _ in ordered]
        target_distances = [target_distance for _, _, _, _, target_distance in ordered]
        gold_target = target_values[gold_index]
        best_target = max(target_values)
        self.stats["gold_has_unique_best_target"] += int(
            gold_target == best_target and sum(value == best_target for value in target_values) == 1
        )
        self.stats["gold_tied_for_best_target"] += int(gold_target == best_target)
        self.stats["gold_below_best_target"] += int(gold_target < best_target)
        for value in target_values:
            if value <= 0:
                bucket = "0"
            elif value >= 0.999:
                bucket = "1"
            else:
                bucket = f"{value:.2f}"
            self.target_value_hist[bucket] += 1

        texts = [
            build_future_text_candidate_text(
                sample,
                candidate,
                future_text,
                include_url=include_url,
                include_action=include_action,
                axtree_field=axtree_field,
                history_turns=history_turns,
                max_current_obs_chars=max_current_obs_chars,
                max_future_text_chars=max_future_text_chars,
            )
            for _, candidate, future_text, _, _ in ordered
        ]

        neg_types = [negative_type(candidate) for _, candidate, _, _, _ in negative_entries]
        num_soft_negatives = sum(1 for _, candidate, _, _, _ in negative_entries if candidate_is_soft(candidate))
        self.soft_hist[num_soft_negatives] += 1
        self.negative_type_counts.update(neg_types)
        self.candidate_count_hist[len(texts)] += 1
        self.stats["kept_samples"] += 1

        return {
            "texts": texts,
            "label": gold_index,
            "target_values": target_values,
            "metadata": {
                "sample_id": sample_id,
                "task_id": task_id,
                "domain": first_string(sample.get("domain"), "unknown"),
                "num_soft_negatives": source_soft_negatives,
                "negative_types": neg_types,
                "num_candidates": len(texts),
                "target_values": target_values,
                "target_distances": target_distances,
            },
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=Path, default=DEFAULT_DATASET_DIR / "train.jsonl")
    parser.add_argument("--eval_path", type=Path, default=DEFAULT_DATASET_DIR / "val.jsonl")
    parser.add_argument("--preference_tree_dir", type=Path, default=DEFAULT_PREFERENCE_TREE_DIR)
    parser.add_argument("--future_text_cache_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--attn_impl", choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--training_mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--modules_to_save", type=str, default="score")
    parser.add_argument("--include_url", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--include_action", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--axtree_field", choices=["obs", "obs_visible"], default="obs")
    parser.add_argument("--history_turns", type=int, default=-1)
    parser.add_argument("--max_current_obs_chars", type=int, default=4000)
    parser.add_argument("--max_future_text_chars", type=int, default=1200)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--soft_negative_value_mode", choices=["zero", "graph"], default="zero")
    parser.add_argument("--min_candidates", type=int, default=2)
    parser.add_argument("--shuffle_candidates", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_chat_template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--discount_gamma", type=float, default=0.95)
    parser.add_argument("--target_temperature", type=float, default=0.1)
    parser.add_argument("--score_temperature", type=float, default=1.0)
    parser.add_argument("--graph_ce_weight", type=float, default=1.0)
    parser.add_argument("--hard_ce_weight", type=float, default=0.0)
    parser.add_argument("--num_train_epochs", type=float, default=3.0)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--optim", type=str, default="adamw_torch")
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eval_strategy", choices=["no", "steps", "epoch"], default="epoch")
    parser.add_argument("--eval_steps", type=int, default=None)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_strategy", choices=["no", "steps", "epoch"], default="epoch")
    parser.add_argument("--save_steps", type=int, default=None)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--save_safetensors", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--report_to", type=str, default="none")
    parser.add_argument("--wandb_project", type=str, default="go-browse-rm")
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--wandb_group", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_tags", type=str, default="go-browse,graph-value-rm,future-text,qwen3")
    parser.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default="disabled")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit_train_samples", type=int, default=None)
    parser.add_argument("--limit_eval_samples", type=int, default=None)
    parser.add_argument("--detailed_eval", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir = resolve_output_dir(args)
    patch_peft_tensor_parallel_compat()
    setup_seed(args.seed)
    configure_wandb_env(args)

    graph_values = GraphValueIndex(args.preference_tree_dir, gamma=args.discount_gamma)
    print(f"[graph_values] {json.dumps(dict(sorted(graph_values.stats.items())), sort_keys=True)}")
    future_text_cache = FutureTextCache(args.future_text_cache_dir)
    print(f"[future_text_cache] {json.dumps(dict(sorted(future_text_cache.stats.items())), sort_keys=True)}")

    dataset_kwargs = dict(
        seed=args.seed,
        graph_values=graph_values,
        future_text_cache=future_text_cache,
        include_url=args.include_url,
        include_action=args.include_action,
        axtree_field=args.axtree_field,
        history_turns=args.history_turns,
        max_current_obs_chars=args.max_current_obs_chars,
        max_future_text_chars=args.max_future_text_chars,
        min_candidates=args.min_candidates,
        shuffle_candidates=args.shuffle_candidates,
        soft_negative_value_mode=args.soft_negative_value_mode,
    )
    train_dataset = GraphValueFutureTextDataset(
        args.train_path,
        split_name="train",
        limit_samples=args.limit_train_samples,
        **dataset_kwargs,
    )
    eval_dataset = None
    if args.eval_path:
        eval_dataset = GraphValueFutureTextDataset(
            args.eval_path,
            split_name="val",
            limit_samples=args.limit_eval_samples,
            **dataset_kwargs,
        )

    print_dataset_summary("train", train_dataset)
    if eval_dataset is not None:
        print_dataset_summary("eval", eval_dataset)

    if args.dry_run:
        write_run_manifest(args.output_dir, args, train_dataset, eval_dataset, final_eval_metrics=None)
        print("[dry_run] loaded graph-value future-text datasets and wrote run_manifest.json")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=1,
        problem_type="regression",
        torch_dtype=torch_dtype,
        attn_implementation=args.attn_impl,
    )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    modules_to_save = [item.strip() for item in args.modules_to_save.split(",") if item.strip()]
    model = configure_lora(
        model,
        training_mode=args.training_mode,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        modules_to_save=modules_to_save or None,
    )
    if args.gradient_checkpointing and args.training_mode == "lora" and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    collator = GraphValueCollator(
        tokenizer,
        max_length=args.max_length,
        use_chat_template=args.use_chat_template,
        system_prompt=FUTURE_TEXT_SYSTEM_PROMPT,
    )

    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type=args.lr_scheduler_type,
        optim=args.optim,
        max_grad_norm=args.max_grad_norm,
        bf16=args.precision == "bf16",
        fp16=False,
        gradient_checkpointing=args.gradient_checkpointing,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        report_to="none" if args.report_to == "none" else args.report_to,
        run_name=args.wandb_run_name,
        eval_strategy=args.eval_strategy,
        eval_steps=args.eval_steps,
        save_strategy=args.save_strategy,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        save_safetensors=args.save_safetensors,
        remove_unused_columns=False,
        seed=args.seed,
        data_seed=args.seed,
    )
    trainer = GraphValueRewardTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=compute_gold_metrics if eval_dataset is not None else None,
        score_temperature=args.score_temperature,
        target_temperature=args.target_temperature,
        graph_ce_weight=args.graph_ce_weight,
        hard_ce_weight=args.hard_ce_weight,
    )

    train_kwargs = {}
    if args.resume_from_checkpoint:
        train_kwargs["resume_from_checkpoint"] = args.resume_from_checkpoint
    trainer.train(**train_kwargs)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    final_detailed_eval = None
    if args.detailed_eval and eval_dataset is not None and trainer.is_world_process_zero():
        eval_collator = GraphValueCollator(
            tokenizer,
            max_length=args.max_length,
            use_chat_template=args.use_chat_template,
            system_prompt=FUTURE_TEXT_SYSTEM_PROMPT,
            include_metadata=True,
        )
        unwrapped_model = trainer.accelerator.unwrap_model(trainer.model)
        final_detailed_eval = run_detailed_eval(
            unwrapped_model,
            eval_dataset,
            eval_collator,
            batch_size=args.per_device_eval_batch_size,
        )
        print(f"[final_detailed_eval] {json.dumps(final_detailed_eval, sort_keys=True)}")

    if trainer.is_world_process_zero():
        write_run_manifest(args.output_dir, args, train_dataset, eval_dataset, final_detailed_eval)
    print("Done.")


if __name__ == "__main__":
    main()
