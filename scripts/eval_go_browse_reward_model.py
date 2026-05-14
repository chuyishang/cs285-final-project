#!/usr/bin/env python3
"""Evaluate a Go-Browse grouped/listwise reward model.

This evaluates the learned reward model against held-out grouped samples and
adds lightweight baselines:
- deterministic random candidate choice
- action-only heuristic choice
- optional GPT judge choice on a capped subset

The evaluator intentionally mirrors the training-time sample conversion in
train_go_browse_listwise_rm.py so metrics are comparable with trainer eval logs.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from train_go_browse_listwise_rm import (
    ACTION_SYSTEM_PROMPT,
    FUTURE_TEXT_SYSTEM_PROMPT,
    TRANSITION_SYSTEM_PROMPT,
    FutureTextCache,
    ListwiseRewardCollator,
    build_candidate_text,
    candidate_is_gold,
    candidate_is_soft,
    candidate_scores,
    first_string,
    iter_candidates,
    negative_type,
    patch_peft_tensor_parallel_compat,
    read_jsonl,
    stable_candidate_id,
    stable_sample_id,
)


DEFAULT_EVAL_PATH = Path(
    "/scratch/2026_04/shang/go-browse-wa-raw/"
    "grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/"
    "splits/task_80_20_seed42/val.jsonl"
)
DEFAULT_CHECKPOINT_DIR = Path("/scratch/current/shang/checkpoints/qwen3-1.7b-action-rm-neg4-no-url")
NO_ACTION_TEXT = "(no executable action recorded; sampled next-state candidate)"
LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass
class CandidateView:
    text: str
    action: str
    is_gold: bool
    is_soft: bool
    negative_type: str


@dataclass
class PreparedSample:
    sample_id: str
    task_id: str
    domain: str
    goal: str
    current_obs: str
    history_actions: list[str]
    candidates: list[CandidateView]
    label: int
    num_source_soft_negatives: int


def extract_past_actions(history: Any, history_turns: int) -> list[str]:
    if not isinstance(history, list):
        return []
    actions: list[str] = []
    for state in history:
        if not isinstance(state, dict):
            continue
        action = first_string(state.get("action_to_next"), state.get("action_from_prev"))
        if action and (not actions or action != actions[-1]):
            actions.append(action)
    if history_turns >= 0:
        actions = actions[-history_turns:]
    return actions


def prepare_sample(
    raw: dict[str, Any],
    *,
    seed: int,
    reward_input_mode: str,
    future_text_cache: FutureTextCache | None,
    include_url: bool,
    axtree_field: str,
    next_axtree_field: str,
    history_turns: int,
    max_current_obs_chars: int,
    max_next_obs_chars: int,
    max_future_text_chars: int,
    max_soft_negatives: int,
    min_candidates: int,
    shuffle_candidates: bool,
) -> PreparedSample | None:
    current_state = raw.get("current_state") if isinstance(raw.get("current_state"), dict) else {}
    raw_candidates = iter_candidates(raw)
    if not raw_candidates:
        return None

    gold_entries: list[tuple[Any, dict[str, Any], str | None]] = []
    negative_entries: list[tuple[Any, dict[str, Any], str | None]] = []
    source_soft_negatives = 0
    sample_id = stable_sample_id(raw)
    for key, candidate in raw_candidates:
        is_gold = candidate_is_gold(key, candidate)
        is_soft = candidate_is_soft(candidate)
        if (not is_gold) and is_soft:
            source_soft_negatives += 1
        if reward_input_mode == "transition" and not first_string(candidate.get("next_obs"), candidate.get("next_obs_visible")):
            return None
        if reward_input_mode == "action":
            if not first_string(candidate.get("action")):
                if is_gold:
                    return None
                continue
            if (not is_gold) and is_soft:
                continue
        future_text = None
        if reward_input_mode == "future_text":
            if future_text_cache is None:
                raise ValueError("--future_text_cache_dir is required for reward_input_mode=future_text")
            candidate_id = stable_candidate_id(sample_id, key, candidate)
            future_text = future_text_cache.get("val", candidate_id)
            if future_text is None:
                if is_gold:
                    return None
                continue
        if is_gold:
            gold_entries.append((key, candidate, future_text))
        else:
            negative_entries.append((key, candidate, future_text))

    if len(gold_entries) != 1:
        return None
    if len(gold_entries) + len(negative_entries) < min_candidates:
        return None
    num_soft_negatives = sum(1 for _, candidate, _ in negative_entries if candidate_is_soft(candidate))
    if reward_input_mode == "transition" and max_soft_negatives >= 0 and num_soft_negatives > max_soft_negatives:
        return None

    ordered = [*gold_entries, *negative_entries]
    if shuffle_candidates:
        rng = random.Random(f"{seed}:{stable_sample_id(raw)}")
        rng.shuffle(ordered)

    views: list[CandidateView] = []
    for key, candidate, future_text in ordered:
        is_gold = candidate_is_gold(key, candidate)
        action = first_string(candidate.get("action")) or NO_ACTION_TEXT
        views.append(
            CandidateView(
                text=build_candidate_text(
                    raw,
                    candidate,
                    reward_input_mode=reward_input_mode,
                    include_url=include_url,
                    axtree_field=axtree_field,
                    next_axtree_field=next_axtree_field,
                    history_turns=history_turns,
                    max_current_obs_chars=max_current_obs_chars,
                    max_next_obs_chars=max_next_obs_chars,
                    max_future_text_chars=max_future_text_chars,
                    future_text=future_text,
                ),
                action=action,
                is_gold=is_gold,
                is_soft=candidate_is_soft(candidate),
                negative_type="gold" if is_gold else negative_type(candidate),
            )
        )

    label = next(idx for idx, candidate in enumerate(views) if candidate.is_gold)
    return PreparedSample(
        sample_id=stable_sample_id(raw),
        task_id=first_string(raw.get("task_id")),
        domain=first_string(raw.get("domain"), "unknown"),
        goal=first_string(raw.get("goal"), raw.get("instruction")),
        current_obs=first_string(current_state.get(axtree_field), current_state.get("obs"), current_state.get("obs_visible")),
        history_actions=extract_past_actions(raw.get("history"), history_turns),
        candidates=views,
        label=label,
        num_source_soft_negatives=source_soft_negatives,
    )


def load_prepared_samples(args: argparse.Namespace) -> list[PreparedSample]:
    future_text_cache = None
    if args.reward_input_mode == "future_text":
        if args.future_text_cache_dir is None:
            raise ValueError("--future_text_cache_dir is required for reward_input_mode=future_text")
        future_text_cache = FutureTextCache(args.future_text_cache_dir)
        print(f"[future_text_cache] {json.dumps(dict(sorted(future_text_cache.stats.items())), sort_keys=True)}", flush=True)

    samples: list[PreparedSample] = []
    for raw in read_jsonl(args.eval_path):
        sample = prepare_sample(
            raw,
            seed=args.seed,
            reward_input_mode=args.reward_input_mode,
            future_text_cache=future_text_cache,
            include_url=args.include_url,
            axtree_field=args.axtree_field,
            next_axtree_field=args.next_axtree_field,
            history_turns=args.history_turns,
            max_current_obs_chars=args.max_current_obs_chars,
            max_next_obs_chars=args.max_next_obs_chars,
            max_future_text_chars=args.max_future_text_chars,
            max_soft_negatives=args.max_soft_negatives,
            min_candidates=args.min_candidates,
            shuffle_candidates=args.shuffle_candidates,
        )
        if sample is None:
            continue
        samples.append(sample)
        if args.limit_eval_samples and len(samples) >= args.limit_eval_samples:
            break
    if not samples:
        raise ValueError(f"No usable samples found in {args.eval_path}")
    return samples


class PreparedSampleDataset(torch.utils.data.Dataset):
    def __init__(self, samples: list[PreparedSample]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        sample = self.samples[idx]
        return {
            "texts": [candidate.text for candidate in sample.candidates],
            "label": sample.label,
            "metadata": {
                "sample_index": idx,
                "sample_id": sample.sample_id,
                "task_id": sample.task_id,
                "domain": sample.domain,
                "num_soft_negatives": sample.num_source_soft_negatives,
                "negative_types": [candidate.negative_type for candidate in sample.candidates if not candidate.is_gold],
                "num_candidates": len(sample.candidates),
            },
        }


def choose_random(sample: PreparedSample, seed: int) -> int:
    rng = random.Random(f"{seed}:random:{sample.sample_id}")
    return rng.randrange(len(sample.candidates))


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def action_heuristic_scores(sample: PreparedSample) -> list[float]:
    goal_tokens = set(_TOKEN_RE.findall(sample.goal.lower()))
    scores: list[float] = []
    for candidate in sample.candidates:
        action = candidate.action.lower()
        action_tokens = set(_TOKEN_RE.findall(action))
        score = 0.0
        if not action or action == NO_ACTION_TEXT.lower():
            score -= 10.0
        if "click" in action:
            score += 1.0
        if any(word in action for word in ["fill", "type", "select", "choose", "press", "enter"]):
            score += 0.75
        if any(word in action for word in ["scroll", "wait", "noop", "none"]):
            score -= 1.0
        if any(word in action for word in ["back", "previous", "cancel", "close"]):
            score -= 0.5
        overlap = len(goal_tokens & action_tokens)
        score += min(overlap, 6) * 0.25
        score -= min(len(action), 240) * 0.0005
        scores.append(score)
    return scores


def rank_metrics(scores_by_sample: list[list[float]], labels: list[int]) -> dict[str, float]:
    correct = 0
    ranks: list[int] = []
    margins: list[float] = []
    for scores, label in zip(scores_by_sample, labels, strict=True):
        arr = np.asarray(scores, dtype=np.float64)
        pred = int(arr.argmax())
        correct += int(pred == label)
        gold_score = arr[label]
        ranks.append(int(1 + (arr > gold_score).sum()))
        arr_without_gold = arr.copy()
        arr_without_gold[label] = -np.inf
        margins.append(float(gold_score - arr_without_gold.max()))
    return {
        "top1_accuracy": correct / len(labels) if labels else 0.0,
        "total": len(labels),
        "mean_gold_rank": float(np.mean(ranks)) if ranks else 0.0,
        "mrr": float(np.mean([1.0 / rank for rank in ranks])) if ranks else 0.0,
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
    }


def classification_breakdowns(samples: list[PreparedSample], predictions: list[int]) -> dict[str, Any]:
    by_domain: dict[str, Counter[str]] = defaultdict(Counter)
    by_candidate_count: dict[int, Counter[str]] = defaultdict(Counter)
    by_soft_count: dict[int, Counter[str]] = defaultdict(Counter)
    by_negative_type: dict[str, Counter[str]] = defaultdict(Counter)
    for sample, pred in zip(samples, predictions, strict=True):
        correct = int(pred == sample.label)
        by_domain[sample.domain]["total"] += 1
        by_domain[sample.domain]["correct"] += correct
        by_candidate_count[len(sample.candidates)]["total"] += 1
        by_candidate_count[len(sample.candidates)]["correct"] += correct
        by_soft_count[sample.num_source_soft_negatives]["total"] += 1
        by_soft_count[sample.num_source_soft_negatives]["correct"] += correct
        for candidate in sample.candidates:
            if candidate.is_gold:
                continue
            by_negative_type[candidate.negative_type]["total"] += 1
            by_negative_type[candidate.negative_type]["sample_correct"] += correct

    def acc_table(table: dict[Any, Counter[str]]) -> dict[str, dict[str, float | int]]:
        result: dict[str, dict[str, float | int]] = {}
        for key, counts in sorted(table.items(), key=lambda item: str(item[0])):
            total = counts["total"]
            result[str(key)] = {
                "accuracy": counts["correct"] / total if total else 0.0,
                "total": int(total),
            }
        return result

    neg_table: dict[str, dict[str, float | int]] = {}
    for key, counts in sorted(by_negative_type.items()):
        total = counts["total"]
        neg_table[str(key)] = {
            "sample_accuracy": counts["sample_correct"] / total if total else 0.0,
            "candidate_count": int(total),
        }
    return {
        "by_domain": acc_table(by_domain),
        "by_num_candidates": acc_table(by_candidate_count),
        "by_num_soft_negatives": acc_table(by_soft_count),
        "by_negative_type": neg_table,
    }


@torch.no_grad()
def run_reward_model(args: argparse.Namespace, samples: list[PreparedSample]) -> list[list[float]]:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name_or_path or args.checkpoint_dir)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float32
    base_model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=1,
        problem_type="regression",
        torch_dtype=torch_dtype,
        attn_implementation=args.attn_impl,
    )
    base_model.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(base_model, args.checkpoint_dir)
    model.eval()
    if torch.cuda.is_available():
        model.cuda()

    if args.reward_input_mode == "action":
        system_prompt = ACTION_SYSTEM_PROMPT
    elif args.reward_input_mode == "future_text":
        system_prompt = FUTURE_TEXT_SYSTEM_PROMPT
    else:
        system_prompt = TRANSITION_SYSTEM_PROMPT
    collator = ListwiseRewardCollator(
        tokenizer,
        max_length=args.max_length,
        use_chat_template=args.use_chat_template,
        system_prompt=system_prompt,
    )
    loader = DataLoader(
        PreparedSampleDataset(samples),
        batch_size=args.per_device_eval_batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    device = next(model.parameters()).device
    all_scores: list[list[float]] = []
    for batch in loader:
        candidate_mask = batch["candidate_mask"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        scores = candidate_scores(model, input_ids, attention_mask, candidate_mask)
        for idx in range(scores.shape[0]):
            valid = int(candidate_mask[idx].sum().item())
            all_scores.append([float(value) for value in scores[idx, :valid].float().cpu().tolist()])
    return all_scores


def truncate_for_prompt(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... truncated ...]"


def build_gpt_judge_prompt(sample: PreparedSample, max_obs_chars: int) -> str:
    history = "(none)" if not sample.history_actions else "\n".join(
        f"{idx + 1}. {action}" for idx, action in enumerate(sample.history_actions)
    )
    choices = []
    for idx, candidate in enumerate(sample.candidates):
        choices.append(f"{LABELS[idx]}. {candidate.action}")
    return "\n\n".join(
        [
            f"User task:\n{sample.goal}",
            f"Past actions:\n{history}",
            f"Current accessibility tree:\n{truncate_for_prompt(sample.current_obs, max_obs_chars)}",
            "Candidate actions:\n" + "\n".join(choices),
            (
                "Choose the single candidate action that best advances the user task from the current state. "
                "Reply with JSON only: {\"choice\": \"A\", \"reason\": \"short reason\"}."
            ),
        ]
    )


def parse_choice(text: str, num_candidates: int) -> int | None:
    match = re.search(r'"choice"\s*:\s*"([A-Z])"', text)
    if not match:
        match = re.search(r"\b([A-Z])\b", text.strip())
    if not match:
        return None
    idx = LABELS.find(match.group(1))
    if idx < 0 or idx >= num_candidates:
        return None
    return idx


def run_gpt_judge(args: argparse.Namespace, samples: list[PreparedSample]) -> tuple[list[int | None], list[str]]:
    if not args.gpt_judge:
        return [], []
    api_key = args.openai_api_key or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("GPT judge requested, but OPENAI_API_KEY is not set.")
    from openai import OpenAI

    client = OpenAI(api_key=api_key)
    limit = min(args.gpt_judge_limit, len(samples)) if args.gpt_judge_limit > 0 else len(samples)
    selected = samples[:limit]
    predictions: list[int | None] = []
    raw_outputs: list[str] = []
    system = (
        "You are judging web-agent actions. Use only the task, action history, "
        "current accessibility tree, and candidate actions. Do not assume access "
        "to hidden future states."
    )
    for idx, sample in enumerate(selected, 1):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": build_gpt_judge_prompt(sample, args.gpt_max_obs_chars)},
        ]
        last_exc: Exception | None = None
        for attempt in range(args.openai_max_retries + 1):
            try:
                response = client.chat.completions.create(
                    model=args.gpt_judge_model,
                    messages=messages,
                    max_completion_tokens=128,
                )
                content = response.choices[0].message.content or ""
                predictions.append(parse_choice(content, len(sample.candidates)))
                raw_outputs.append(content)
                break
            except Exception as exc:  # noqa: BLE001 - retry external API failures.
                last_exc = exc
                if attempt >= args.openai_max_retries:
                    predictions.append(None)
                    raw_outputs.append(f"ERROR: {type(exc).__name__}: {exc}")
                    break
                time.sleep(2**attempt)
        if idx % 10 == 0:
            print(f"[gpt_judge] processed {idx}/{limit}", flush=True)
        if last_exc is not None and predictions[-1] is None:
            print(f"[gpt_judge] failed sample {idx}: {last_exc}", flush=True)
    return predictions, raw_outputs


def write_predictions(
    path: Path,
    samples: list[PreparedSample],
    rm_scores: list[list[float]],
    random_predictions: list[int],
    heuristic_scores: list[list[float]],
    gpt_predictions: list[int | None],
    gpt_raw_outputs: list[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for idx, sample in enumerate(samples):
            record = {
                "sample_index": idx,
                "sample_id": sample.sample_id,
                "task_id": sample.task_id,
                "domain": sample.domain,
                "goal": sample.goal,
                "label": sample.label,
                "gold_action": sample.candidates[sample.label].action,
                "candidates": [
                    {
                        "index": cand_idx,
                        "action": candidate.action,
                        "is_gold": candidate.is_gold,
                        "is_soft": candidate.is_soft,
                        "negative_type": candidate.negative_type,
                        "rm_score": rm_scores[idx][cand_idx],
                        "heuristic_score": heuristic_scores[idx][cand_idx],
                    }
                    for cand_idx, candidate in enumerate(sample.candidates)
                ],
                "rm_prediction": int(np.asarray(rm_scores[idx]).argmax()),
                "random_prediction": random_predictions[idx],
                "heuristic_prediction": int(np.asarray(heuristic_scores[idx]).argmax()),
            }
            if idx < len(gpt_predictions):
                record["gpt_judge_prediction"] = gpt_predictions[idx]
                record["gpt_judge_raw"] = gpt_raw_outputs[idx]
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def summarize_method(samples: list[PreparedSample], predictions: list[int], scores: list[list[float]] | None = None) -> dict[str, Any]:
    labels = [sample.label for sample in samples]
    base = rank_metrics(scores, labels) if scores is not None else {
        "top1_accuracy": sum(int(pred == label) for pred, label in zip(predictions, labels, strict=True)) / len(labels),
        "total": len(labels),
    }
    base.update(classification_breakdowns(samples, predictions))
    return base


def flatten_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, float | int]:
    flat: dict[str, float | int] = {}
    for key, value in metrics.items():
        metric_key = f"{prefix}/{key}"
        if isinstance(value, dict):
            flat.update(flatten_metrics(metric_key, value))
        elif isinstance(value, (int, float, np.integer, np.floating)):
            flat[metric_key] = float(value)
    return flat


def log_metrics_to_wandb(args: argparse.Namespace, metrics: dict[str, Any]) -> None:
    if args.wandb_mode == "disabled" or (not args.wandb_project and not args.wandb_run_id):
        return
    try:
        import wandb
    except Exception as exc:
        print(f"[warning] could not import wandb for eval logging: {exc}", flush=True)
        return
    if args.wandb_entity:
        os.environ["WANDB_ENTITY"] = args.wandb_entity
    if args.wandb_group:
        os.environ["WANDB_RUN_GROUP"] = args.wandb_group
    if args.wandb_tags:
        os.environ["WANDB_TAGS"] = args.wandb_tags
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode
    run = wandb.init(
        project=args.wandb_project,
        id=args.wandb_run_id or None,
        name=args.wandb_run_name or None,
        group=args.wandb_group or None,
        resume="allow" if args.wandb_run_id else None,
    )
    wandb.log(flatten_metrics("post_eval", metrics))
    run.summary.update(flatten_metrics("post_eval_summary", metrics))
    wandb.finish()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--checkpoint_dir", type=Path, default=DEFAULT_CHECKPOINT_DIR)
    parser.add_argument("--output_dir", type=Path, default=Path("eval_results/go_browse_reward_model"))
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--tokenizer_name_or_path", type=str, default="")
    parser.add_argument("--attn_impl", choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--reward_input_mode", choices=["transition", "action", "future_text"], default="action")
    parser.add_argument("--future_text_cache_dir", type=Path, default=None)
    parser.add_argument("--include_url", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--axtree_field", choices=["obs", "obs_visible"], default="obs")
    parser.add_argument("--next_axtree_field", choices=["next_obs", "next_obs_visible"], default="next_obs")
    parser.add_argument("--history_turns", type=int, default=-1)
    parser.add_argument("--max_current_obs_chars", type=int, default=4000)
    parser.add_argument("--max_next_obs_chars", type=int, default=0)
    parser.add_argument("--max_future_text_chars", type=int, default=1200)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--max_soft_negatives", type=int, default=2)
    parser.add_argument("--min_candidates", type=int, default=2)
    parser.add_argument("--shuffle_candidates", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_chat_template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--limit_eval_samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpt_judge", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--gpt_judge_model", type=str, default="gpt-5-mini")
    parser.add_argument("--gpt_judge_limit", type=int, default=100)
    parser.add_argument("--gpt_max_obs_chars", type=int, default=3000)
    parser.add_argument("--openai_api_key", type=str, default=None)
    parser.add_argument("--openai_max_retries", type=int, default=3)
    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_run_id", type=str, default=None)
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--wandb_group", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_tags", type=str, default="")
    parser.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default="online")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    patch_peft_tensor_parallel_compat()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    samples = load_prepared_samples(args)
    labels = [sample.label for sample in samples]
    print(f"[dataset] usable_samples={len(samples)} eval_path={args.eval_path}", flush=True)

    random_predictions = [choose_random(sample, args.seed) for sample in samples]
    heuristic_scores = [action_heuristic_scores(sample) for sample in samples]
    heuristic_predictions = [int(np.asarray(scores).argmax()) for scores in heuristic_scores]
    rm_scores = run_reward_model(args, samples)
    rm_predictions = [int(np.asarray(scores).argmax()) for scores in rm_scores]
    gpt_predictions, gpt_raw_outputs = run_gpt_judge(args, samples)

    metrics: dict[str, Any] = {
        "config": {
            "eval_path": str(args.eval_path),
            "checkpoint_dir": str(args.checkpoint_dir),
            "model_name": args.model_name,
            "reward_input_mode": args.reward_input_mode,
            "include_url": args.include_url,
            "axtree_field": args.axtree_field,
            "max_current_obs_chars": args.max_current_obs_chars,
            "max_length": args.max_length,
            "gpt_judge": args.gpt_judge,
            "gpt_judge_model": args.gpt_judge_model,
            "gpt_judge_limit": args.gpt_judge_limit,
        },
        "dataset": {
            "usable_samples": len(samples),
            "candidate_count_histogram": dict(sorted(Counter(len(sample.candidates) for sample in samples).items())),
            "source_soft_negative_histogram": dict(sorted(Counter(sample.num_source_soft_negatives for sample in samples).items())),
        },
        "random": summarize_method(samples, random_predictions),
        "heuristic": summarize_method(samples, heuristic_predictions, heuristic_scores),
        "reward_model": summarize_method(samples, rm_predictions, rm_scores),
    }

    if gpt_predictions:
        gpt_samples = samples[: len(gpt_predictions)]
        parsed = [idx for idx, pred in enumerate(gpt_predictions) if pred is not None]
        parsed_samples = [gpt_samples[idx] for idx in parsed]
        parsed_predictions = [gpt_predictions[idx] for idx in parsed]
        parsed_labels = [sample.label for sample in parsed_samples]
        rm_on_gpt_subset = [rm_predictions[idx] for idx in parsed]
        gpt_metrics = summarize_method(parsed_samples, [int(pred) for pred in parsed_predictions])
        gpt_metrics["requested_total"] = len(gpt_predictions)
        gpt_metrics["parse_failures"] = len(gpt_predictions) - len(parsed_predictions)
        gpt_metrics["agreement_with_reward_model"] = (
            sum(int(gpt_pred == rm_pred) for gpt_pred, rm_pred in zip(parsed_predictions, rm_on_gpt_subset, strict=True))
            / len(parsed_predictions)
            if parsed_predictions
            else 0.0
        )
        gpt_metrics["reward_model_accuracy_on_gpt_subset"] = (
            sum(int(rm_pred == label) for rm_pred, label in zip(rm_on_gpt_subset, parsed_labels, strict=True))
            / len(parsed_labels)
            if parsed_labels
            else 0.0
        )
        metrics["gpt_judge"] = gpt_metrics

    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "metrics.json"
    predictions_path = args.output_dir / "predictions.jsonl"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log_metrics_to_wandb(args, metrics)
    write_predictions(
        predictions_path,
        samples,
        rm_scores,
        random_predictions,
        heuristic_scores,
        gpt_predictions,
        gpt_raw_outputs,
    )
    print(f"[metrics] {json.dumps(metrics, sort_keys=True)}", flush=True)
    print(f"[wrote] {metrics_path}", flush=True)
    print(f"[wrote] {predictions_path}", flush=True)


if __name__ == "__main__":
    main()
