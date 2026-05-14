#!/usr/bin/env python3
"""Train a graph-value reward model on Go-Browse grouped candidates.

This is an isolated control path for Bellman-style graph value targets. It does
not modify the existing listwise reward-model trainer.

For each preference tree, we compute the shortest observed graph distance from
each state to that tree's terminal gold state. A candidate next state receives
the target value gamma ** distance if it can reach the terminal state, and 0
otherwise. The model is trained with a soft listwise target distribution derived
from those values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import get_peft_model
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments

from train_go_browse_listwise_rm import (
    ACTION_SYSTEM_PROMPT,
    DEFAULT_CHECKPOINT_ROOT,
    DEFAULT_DATASET_DIR,
    FUTURE_LATENT_SYSTEM_PROMPT,
    TRANSITION_SYSTEM_PROMPT,
    FutureLatentCache,
    FutureLatentRewardModel,
    ListwiseRewardCollator,
    build_candidate_text,
    candidate_is_gold,
    candidate_is_soft,
    candidate_scores,
    configure_lora,
    configure_wandb_env,
    first_string,
    iter_candidates,
    negative_type,
    patch_peft_tensor_parallel_compat,
    read_jsonl,
    run_detailed_eval,
    setup_seed,
    stable_candidate_id,
    stable_sample_id,
    write_run_manifest,
)


DEFAULT_PREFERENCE_TREE_DIR = Path("/scratch/2026_04/shang/go-browse-wa-raw/preference_trees_rel_time_norm")
DEFAULT_RUN_NAME = "qwen3-1.7b-graph-value-rm-neg4-transition-gamma095"
PAD_VALUE = 0.0


def safe_path_name(name: str) -> str:
    safe = name.strip().replace("/", "_").replace(" ", "_")
    return safe or DEFAULT_RUN_NAME


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    run_name = safe_path_name(args.wandb_run_name or DEFAULT_RUN_NAME)
    return DEFAULT_CHECKPOINT_ROOT / run_name


def compress_consecutive_repeats(path: list[str]) -> list[str]:
    compressed: list[str] = []
    for state_id in path:
        if not compressed or compressed[-1] != state_id:
            compressed.append(state_id)
    return compressed


def make_task_id(example: dict[str, Any]) -> str:
    basis = "\n".join(
        [
            example.get("domain", ""),
            example.get("goal", ""),
            "|".join(example.get("gold_path", [])),
        ]
    )
    return "T_" + hashlib.md5(basis.encode("utf-8")).hexdigest()[:12]


class GraphValueIndex:
    def __init__(self, preference_tree_dir: Path, *, gamma: float) -> None:
        if not preference_tree_dir.exists():
            raise FileNotFoundError(f"Missing preference tree directory: {preference_tree_dir}")
        if not (0.0 < gamma <= 1.0):
            raise ValueError(f"--discount_gamma must be in (0, 1], got {gamma}")

        self.preference_tree_dir = preference_tree_dir
        self.gamma = gamma
        self.distances_by_task: dict[str, dict[str, int]] = {}
        self.value_by_task: dict[str, dict[str, float]] = {}
        self.stats: Counter[str] = Counter()
        self._load()

    def _load(self) -> None:
        files = sorted(self.preference_tree_dir.glob("*.jsonl"))
        if not files:
            raise FileNotFoundError(f"No preference-tree JSONL files found in {self.preference_tree_dir}")

        for path in files:
            for example in read_jsonl(path):
                self.stats["tasks_seen"] += 1
                task_id = make_task_id(example)
                gold_path = compress_consecutive_repeats(
                    [state_id for state_id in example.get("gold_path", []) if isinstance(state_id, str)]
                )
                if len(gold_path) < 2:
                    self.stats["skipped_short_gold_path"] += 1
                    continue
                terminal_state = gold_path[-1]
                reverse_adjacency: dict[str, set[str]] = defaultdict(set)
                for edge in example.get("edges", []):
                    if not isinstance(edge, dict):
                        continue
                    from_state = first_string(edge.get("from"))
                    to_state = first_string(edge.get("to"))
                    if from_state and to_state:
                        reverse_adjacency[to_state].add(from_state)
                        self.stats["edges_seen"] += 1

                distances: dict[str, int] = {terminal_state: 0}
                queue: deque[tuple[str, int]] = deque([(terminal_state, 0)])
                while queue:
                    state_id, dist = queue.popleft()
                    for previous_state in reverse_adjacency.get(state_id, set()):
                        if previous_state in distances:
                            continue
                        distances[previous_state] = dist + 1
                        queue.append((previous_state, dist + 1))

                values = {state_id: float(self.gamma**dist) for state_id, dist in distances.items()}
                self.distances_by_task[task_id] = distances
                self.value_by_task[task_id] = values
                self.stats["tasks_loaded"] += 1
                self.stats["reachable_states"] += len(distances)
                self.stats["gold_steps"] += len(gold_path) - 1

        if not self.value_by_task:
            raise ValueError(f"No graph value targets loaded from {self.preference_tree_dir}")

    def value(self, task_id: str, state_id: str) -> float | None:
        values = self.value_by_task.get(task_id)
        if values is None:
            return None
        return values.get(state_id, 0.0)

    def distance(self, task_id: str, state_id: str) -> int | None:
        distances = self.distances_by_task.get(task_id)
        if distances is None:
            return None
        return distances.get(state_id)


class GraphValueListwiseDataset(Dataset):
    def __init__(
        self,
        path: Path,
        *,
        split_name: str,
        seed: int,
        reward_input_mode: str,
        graph_values: GraphValueIndex,
        latent_cache: FutureLatentCache | None,
        include_url: bool,
        axtree_field: str,
        next_axtree_field: str,
        history_turns: int,
        max_current_obs_chars: int,
        max_next_obs_chars: int,
        max_soft_negatives: int,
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
                reward_input_mode=reward_input_mode,
                graph_values=graph_values,
                latent_cache=latent_cache,
                include_url=include_url,
                axtree_field=axtree_field,
                next_axtree_field=next_axtree_field,
                history_turns=history_turns,
                max_current_obs_chars=max_current_obs_chars,
                max_next_obs_chars=max_next_obs_chars,
                max_soft_negatives=max_soft_negatives,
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
        reward_input_mode: str,
        graph_values: GraphValueIndex,
        latent_cache: FutureLatentCache | None,
        include_url: bool,
        axtree_field: str,
        next_axtree_field: str,
        history_turns: int,
        max_current_obs_chars: int,
        max_next_obs_chars: int,
        max_soft_negatives: int,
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
        gold_entries: list[tuple[Any, dict[str, Any], torch.Tensor | None, float, int | None]] = []
        negative_entries: list[tuple[Any, dict[str, Any], torch.Tensor | None, float, int | None]] = []
        source_soft_negatives = 0

        for key, candidate in candidates:
            is_gold = candidate_is_gold(key, candidate)
            is_soft = candidate_is_soft(candidate)
            latent: torch.Tensor | None = None
            if (not is_gold) and is_soft:
                source_soft_negatives += 1

            if reward_input_mode == "transition" and not first_string(candidate.get("next_obs"), candidate.get("next_obs_visible")):
                self.stats["dropped_missing_next_obs"] += 1
                return None

            if reward_input_mode in {"action", "future_latent"}:
                if not first_string(candidate.get("action")):
                    if is_gold:
                        self.stats["dropped_gold_missing_action"] += 1
                        return None
                    self.stats["dropped_negative_missing_action"] += 1
                    continue
                if reward_input_mode == "action" and (not is_gold) and is_soft:
                    self.stats["dropped_soft_negative_for_action_mode"] += 1
                    continue

            if reward_input_mode == "future_latent":
                if latent_cache is None:
                    raise ValueError("--latent_cache_dir is required for reward_input_mode=future_latent")
                candidate_id = stable_candidate_id(sample_id, key, candidate)
                latent = latent_cache.get(split_name, candidate_id)
                if latent is None:
                    if is_gold:
                        self.stats["dropped_gold_missing_future_latent"] += 1
                        return None
                    self.stats["dropped_negative_missing_future_latent"] += 1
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

            entry = (key, candidate, latent, target_value, target_distance)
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

        num_soft_negatives = sum(1 for _, candidate, _, _, _ in negative_entries if candidate_is_soft(candidate))
        self.soft_hist[source_soft_negatives if reward_input_mode == "action" else num_soft_negatives] += 1
        if reward_input_mode == "transition" and max_soft_negatives >= 0 and num_soft_negatives > max_soft_negatives:
            self.stats["dropped_too_many_soft_negatives"] += 1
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
            build_candidate_text(
                sample,
                candidate,
                reward_input_mode=reward_input_mode,
                include_url=include_url,
                axtree_field=axtree_field,
                next_axtree_field=next_axtree_field,
                history_turns=history_turns,
                max_current_obs_chars=max_current_obs_chars,
                max_next_obs_chars=max_next_obs_chars,
            )
            for _, candidate, _, _, _ in ordered
        ]
        future_latents = None
        if reward_input_mode == "future_latent":
            future_latents = [latent for _, _, latent, _, _ in ordered]
            if any(latent is None for latent in future_latents):
                raise ValueError("Internal error: future_latent sample kept without a latent")

        neg_types = [negative_type(candidate) for _, candidate, _, _, _ in negative_entries]
        self.negative_type_counts.update(neg_types)
        self.candidate_count_hist[len(texts)] += 1
        self.stats["kept_samples"] += 1

        converted = {
            "texts": texts,
            "label": gold_index,
            "target_values": target_values,
            "metadata": {
                "sample_id": sample_id,
                "task_id": task_id,
                "domain": first_string(sample.get("domain"), "unknown"),
                "num_soft_negatives": source_soft_negatives if reward_input_mode == "action" else num_soft_negatives,
                "negative_types": neg_types,
                "num_candidates": len(texts),
                "target_values": target_values,
                "target_distances": target_distances,
            },
        }
        if future_latents is not None:
            converted["future_latents"] = future_latents
        return converted

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


class GraphValueCollator(ListwiseRewardCollator):
    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        batch = super().__call__(features)
        max_candidates = batch["candidate_mask"].shape[1]
        padded_values: list[list[float]] = []
        for feature in features:
            values = [float(value) for value in feature["target_values"]]
            while len(values) < max_candidates:
                values.append(PAD_VALUE)
            padded_values.append(values)
        batch["target_values"] = torch.tensor(padded_values, dtype=torch.float32)
        return batch


class GraphValueRewardTrainer(Trainer):
    def __init__(
        self,
        *args: Any,
        score_temperature: float = 1.0,
        target_temperature: float = 0.1,
        graph_ce_weight: float = 1.0,
        hard_ce_weight: float = 0.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.score_temperature = score_temperature
        self.target_temperature = target_temperature
        self.graph_ce_weight = graph_ce_weight
        self.hard_ce_weight = hard_ce_weight

    def _target_probs(self, target_values: torch.Tensor, candidate_mask: torch.Tensor) -> torch.Tensor:
        if self.target_temperature > 0:
            target_logits = target_values / self.target_temperature
            target_logits = target_logits.masked_fill(~candidate_mask, torch.finfo(target_logits.dtype).min)
            return torch.softmax(target_logits, dim=-1)

        masked_values = target_values.masked_fill(~candidate_mask, torch.finfo(target_values.dtype).min)
        max_values = masked_values.max(dim=-1, keepdim=True).values
        winners = (masked_values == max_values) & candidate_mask
        return winners.float() / winners.float().sum(dim=-1, keepdim=True).clamp_min(1.0)

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ):
        labels = inputs.pop("labels")
        candidate_mask = inputs.pop("candidate_mask")
        target_values = inputs.pop("target_values")
        scores = candidate_scores(
            model,
            inputs["input_ids"],
            inputs["attention_mask"],
            candidate_mask,
            future_latents=inputs.get("future_latents"),
        )

        target_probs = self._target_probs(target_values.to(scores.device, dtype=scores.dtype), candidate_mask)
        log_probs = torch.log_softmax(scores / self.score_temperature, dim=-1)
        graph_loss = -(target_probs * log_probs).sum(dim=-1).mean()

        loss = self.graph_ce_weight * graph_loss
        if self.hard_ce_weight > 0:
            hard_loss = torch.nn.functional.cross_entropy(scores / self.score_temperature, labels)
            loss = loss + self.hard_ce_weight * hard_loss

        if return_outputs:
            return loss, {"logits": scores}
        return loss

    def prediction_step(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        prediction_loss_only: bool,
        ignore_keys: list[str] | None = None,
    ):
        inputs = self._prepare_inputs(inputs)
        labels = inputs.get("labels")
        with torch.no_grad():
            loss, outputs = self.compute_loss(model, inputs, return_outputs=True)
        if prediction_loss_only:
            return loss.detach(), None, None
        return loss.detach(), outputs["logits"].detach(), labels.detach() if labels is not None else None

    def save_model(self, output_dir: str | None = None, _internal_call: bool = False) -> None:
        output_dir = output_dir or self.args.output_dir
        unwrapped = self.accelerator.unwrap_model(self.model)
        if unwrapped.__class__.__name__ == "FutureLatentRewardModel":
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            unwrapped.save_pretrained(output_dir)
            torch.save(self.args, Path(output_dir) / "training_args.bin")
            return
        super().save_model(output_dir=output_dir, _internal_call=_internal_call)


def compute_gold_metrics(eval_pred) -> dict[str, float]:
    predictions = eval_pred.predictions
    if isinstance(predictions, tuple):
        predictions = predictions[0]
    scores = np.asarray(predictions)
    labels = np.asarray(eval_pred.label_ids).astype(np.int64)
    pred_indices = scores.argmax(axis=1)
    gold_scores = scores[np.arange(len(labels)), labels]
    ranks = 1 + (scores > gold_scores[:, None]).sum(axis=1)
    masked_scores = scores.copy()
    masked_scores[np.arange(len(labels)), labels] = -np.inf
    best_negative_scores = masked_scores.max(axis=1)
    margins = gold_scores - best_negative_scores
    return {
        "top1_accuracy": float((pred_indices == labels).mean()),
        "mean_gold_rank": float(ranks.mean()),
        "mrr": float((1.0 / ranks).mean()),
        "mean_margin": float(margins.mean()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=Path, default=DEFAULT_DATASET_DIR / "train.jsonl")
    parser.add_argument("--eval_path", type=Path, default=DEFAULT_DATASET_DIR / "val.jsonl")
    parser.add_argument("--preference_tree_dir", type=Path, default=DEFAULT_PREFERENCE_TREE_DIR)
    parser.add_argument("--output_dir", type=Path, default=None)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--attn_impl", choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--training_mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--modules_to_save", type=str, default="score")
    parser.add_argument("--reward_input_mode", choices=["transition", "action", "future_latent"], default="transition")
    parser.add_argument("--latent_cache_dir", type=Path, default=None)
    parser.add_argument("--latent_head_hidden_size", type=int, default=1024)
    parser.add_argument("--latent_dropout", type=float, default=0.05)
    parser.add_argument("--latent_scale", type=float, default=1.0)
    parser.add_argument("--include_url", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--axtree_field", choices=["obs", "obs_visible"], default="obs")
    parser.add_argument("--next_axtree_field", choices=["next_obs", "next_obs_visible"], default="next_obs")
    parser.add_argument("--history_turns", type=int, default=-1)
    parser.add_argument("--max_current_obs_chars", type=int, default=4000)
    parser.add_argument("--max_next_obs_chars", type=int, default=4000)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument("--max_soft_negatives", type=int, default=-1)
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
    parser.add_argument("--wandb_tags", type=str, default="go-browse,graph-value-rm,qwen3")
    parser.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default="disabled")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit_train_samples", type=int, default=None)
    parser.add_argument("--limit_eval_samples", type=int, default=None)
    parser.add_argument("--detailed_eval", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def print_dataset_summary(name: str, dataset: GraphValueListwiseDataset) -> None:
    summary = {
        "path": str(dataset.path),
        "usable_samples": len(dataset),
        "stats": dict(sorted(dataset.stats.items())),
        "source_soft_negative_histogram": dict(sorted(dataset.soft_hist.items())),
        "candidate_count_histogram": dict(sorted(dataset.candidate_count_hist.items())),
        "negative_type_counts": dict(sorted(dataset.negative_type_counts.items())),
        "target_value_histogram": dict(sorted(dataset.target_value_hist.items())),
    }
    print(f"[{name}] {json.dumps(summary, sort_keys=True)}")


def system_prompt_for_mode(reward_input_mode: str) -> str:
    if reward_input_mode == "action":
        return ACTION_SYSTEM_PROMPT
    if reward_input_mode == "future_latent":
        return FUTURE_LATENT_SYSTEM_PROMPT
    return TRANSITION_SYSTEM_PROMPT


def main() -> None:
    args = parse_args()
    args.output_dir = resolve_output_dir(args)
    patch_peft_tensor_parallel_compat()
    setup_seed(args.seed)
    configure_wandb_env(args)

    graph_values = GraphValueIndex(args.preference_tree_dir, gamma=args.discount_gamma)
    print(f"[graph_values] {json.dumps(dict(sorted(graph_values.stats.items())), sort_keys=True)}")

    latent_cache = None
    if args.reward_input_mode == "future_latent":
        if args.latent_cache_dir is None:
            raise ValueError("--latent_cache_dir is required for reward_input_mode=future_latent")
        latent_cache = FutureLatentCache(args.latent_cache_dir)
        print(f"[future_latents] {json.dumps(dict(sorted(latent_cache.stats.items())), sort_keys=True)}")

    dataset_kwargs = dict(
        seed=args.seed,
        reward_input_mode=args.reward_input_mode,
        graph_values=graph_values,
        latent_cache=latent_cache,
        include_url=args.include_url,
        axtree_field=args.axtree_field,
        next_axtree_field=args.next_axtree_field,
        history_turns=args.history_turns,
        max_current_obs_chars=args.max_current_obs_chars,
        max_next_obs_chars=args.max_next_obs_chars,
        max_soft_negatives=args.max_soft_negatives,
        min_candidates=args.min_candidates,
        shuffle_candidates=args.shuffle_candidates,
        soft_negative_value_mode=args.soft_negative_value_mode,
    )
    train_dataset = GraphValueListwiseDataset(
        args.train_path,
        split_name="train",
        limit_samples=args.limit_train_samples,
        **dataset_kwargs,
    )
    eval_dataset = None
    if args.eval_path:
        eval_dataset = GraphValueListwiseDataset(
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
        print("[dry_run] loaded graph-value datasets and wrote run_manifest.json")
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

    if args.reward_input_mode == "future_latent":
        if latent_cache is None or latent_cache.latent_dim is None:
            raise ValueError("Future latent cache did not expose a latent dimension")
        latent_head_hidden_size = args.latent_head_hidden_size if args.latent_head_hidden_size > 0 else latent_cache.latent_dim
        model = FutureLatentRewardModel(
            model,
            latent_dim=latent_cache.latent_dim,
            latent_head_hidden_size=latent_head_hidden_size,
            latent_dropout=args.latent_dropout,
            latent_scale=args.latent_scale,
        )
        model.print_trainable_parameters()

    system_prompt = system_prompt_for_mode(args.reward_input_mode)
    collator = GraphValueCollator(
        tokenizer,
        max_length=args.max_length,
        use_chat_template=args.use_chat_template,
        system_prompt=system_prompt,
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
            system_prompt=system_prompt,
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
