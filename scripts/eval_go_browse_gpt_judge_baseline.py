#!/usr/bin/env python3
"""Run a GPT action-choice judge baseline for Go-Browse grouped samples.

This script intentionally has no third-party Python dependencies. It can run
locally from the repo `.env`, which avoids copying the OpenAI key into Modal.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_EVAL_PATH = Path(
    "/scratch/2026_04/shang/go-browse-wa-raw/"
    "grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/"
    "splits/task_80_20_seed42/val.jsonl"
)
DEFAULT_RM_PREDICTIONS = Path("eval_results/go_browse_reward_model/offline_eval_no_gpt_files/predictions.jsonl")
LABELS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


@dataclass
class Candidate:
    action: str
    is_gold: bool
    is_soft: bool
    negative_type: str


@dataclass
class Sample:
    sample_id: str
    task_id: str
    domain: str
    goal: str
    current_obs: str
    history_actions: list[str]
    candidates: list[Candidate]
    label: int
    num_source_soft_negatives: int


def load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        os.environ.setdefault(key, value)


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


def read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def iter_candidates(sample: dict[str, Any]) -> list[tuple[Any, dict[str, Any]]]:
    candidates = sample.get("candidates")
    if isinstance(candidates, list):
        return [(idx, cand) for idx, cand in enumerate(candidates) if isinstance(cand, dict)]
    if isinstance(candidates, dict):
        return [(key, cand) for key, cand in candidates.items() if isinstance(cand, dict)]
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
    return ":".join(
        [
            first_string(sample.get("task_id")),
            first_string(sample.get("step_index")),
            first_string(sample.get("raw_step_index")),
            first_string(sample.get("source_file")),
        ]
    ).strip(":")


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


def prepare_sample(raw: dict[str, Any], *, seed: int, history_turns: int, axtree_field: str) -> Sample | None:
    current_state = raw.get("current_state") if isinstance(raw.get("current_state"), dict) else {}
    gold_entries: list[tuple[Any, dict[str, Any]]] = []
    negative_entries: list[tuple[Any, dict[str, Any]]] = []
    source_soft_negatives = 0
    for key, candidate in iter_candidates(raw):
        is_gold = candidate_is_gold(key, candidate)
        is_soft = candidate_is_soft(candidate)
        if (not is_gold) and is_soft:
            source_soft_negatives += 1
        action = first_string(candidate.get("action"))
        if not action:
            if is_gold:
                return None
            continue
        if (not is_gold) and is_soft:
            continue
        if is_gold:
            gold_entries.append((key, candidate))
        else:
            negative_entries.append((key, candidate))
    if len(gold_entries) != 1 or len(gold_entries) + len(negative_entries) < 2:
        return None
    ordered = [*gold_entries, *negative_entries]
    rng = random.Random(f"{seed}:{stable_sample_id(raw)}")
    rng.shuffle(ordered)
    candidates: list[Candidate] = []
    for key, candidate in ordered:
        is_gold = candidate_is_gold(key, candidate)
        candidates.append(
            Candidate(
                action=first_string(candidate.get("action")),
                is_gold=is_gold,
                is_soft=candidate_is_soft(candidate),
                negative_type="gold" if is_gold else negative_type(candidate),
            )
        )
    label = next(idx for idx, candidate in enumerate(candidates) if candidate.is_gold)
    return Sample(
        sample_id=stable_sample_id(raw),
        task_id=first_string(raw.get("task_id")),
        domain=first_string(raw.get("domain"), "unknown"),
        goal=first_string(raw.get("goal"), raw.get("instruction")),
        current_obs=first_string(current_state.get(axtree_field), current_state.get("obs"), current_state.get("obs_visible")),
        history_actions=extract_past_actions(raw.get("history"), history_turns),
        candidates=candidates,
        label=label,
        num_source_soft_negatives=source_soft_negatives,
    )


def load_samples(args: argparse.Namespace) -> list[Sample]:
    samples: list[Sample] = []
    for raw in read_jsonl(args.eval_path):
        sample = prepare_sample(raw, seed=args.seed, history_turns=args.history_turns, axtree_field=args.axtree_field)
        if sample is None:
            continue
        samples.append(sample)
        if args.sample_strategy == "first" and args.limit and len(samples) >= args.limit:
            break
    if args.sample_strategy == "random" and args.limit and len(samples) > args.limit:
        rng = random.Random(args.seed)
        samples = rng.sample(samples, args.limit)
    elif args.sample_strategy == "stratified" and args.limit and len(samples) > args.limit:
        by_domain: dict[str, list[Sample]] = defaultdict(list)
        for sample in samples:
            by_domain[sample.domain].append(sample)
        rng = random.Random(args.seed)
        for domain_samples in by_domain.values():
            rng.shuffle(domain_samples)
        domains = sorted(by_domain)
        selected: list[Sample] = []
        base = args.limit // max(len(domains), 1)
        remainder = args.limit % max(len(domains), 1)
        for idx, domain in enumerate(domains):
            take = base + int(idx < remainder)
            selected.extend(by_domain[domain][:take])
        if len(selected) < args.limit:
            selected_ids = {sample.sample_id for sample in selected}
            leftovers = [sample for domain in domains for sample in by_domain[domain] if sample.sample_id not in selected_ids]
            selected.extend(leftovers[: args.limit - len(selected)])
        rng.shuffle(selected)
        samples = selected[: args.limit]
    return samples


def truncate(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... truncated ...]"


def build_prompt(sample: Sample, max_obs_chars: int) -> str:
    history = "(none)" if not sample.history_actions else "\n".join(
        f"{idx + 1}. {action}" for idx, action in enumerate(sample.history_actions)
    )
    choices = "\n".join(f"{LABELS[idx]}. {candidate.action}" for idx, candidate in enumerate(sample.candidates))
    return "\n\n".join(
        [
            f"User task:\n{sample.goal}",
            f"Past actions:\n{history}",
            f"Current accessibility tree:\n{truncate(sample.current_obs, max_obs_chars)}",
            f"Candidate actions:\n{choices}",
            "Pick the single best next action. Return JSON only: {\"choice\": \"A\", \"reason\": \"short reason\"}.",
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


def call_chat_completions(
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_retries: int,
    max_completion_tokens: int,
) -> str:
    url = "https://api.openai.com/v1/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_completion_tokens,
            "response_format": {"type": "json_object"},
        }
    ).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return payload["choices"][0]["message"].get("content") or ""
        except Exception as exc:  # noqa: BLE001 - external API retry path.
            last_error = exc
            if isinstance(exc, urllib.error.HTTPError):
                detail = exc.read().decode("utf-8", errors="ignore")
                last_error = RuntimeError(f"HTTP {exc.code}: {detail[:1000]}")
            if attempt >= max_retries:
                raise last_error
            time.sleep(2**attempt)
    raise RuntimeError("OpenAI call failed") from last_error


def load_rm_predictions(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    result: dict[str, dict[str, Any]] = {}
    for record in read_jsonl(path):
        result[record["sample_id"]] = record
    return result


def accuracy_table(samples: list[Sample], predictions: list[int | None]) -> dict[str, Any]:
    parsed = [(sample, pred) for sample, pred in zip(samples, predictions, strict=True) if pred is not None]
    by_domain: dict[str, Counter[str]] = defaultdict(Counter)
    for sample, pred in parsed:
        correct = int(pred == sample.label)
        by_domain[sample.domain]["total"] += 1
        by_domain[sample.domain]["correct"] += correct
    domains = {
        key: {"accuracy": counts["correct"] / counts["total"], "total": int(counts["total"])}
        for key, counts in sorted(by_domain.items())
    }
    return {
        "top1_accuracy": sum(int(pred == sample.label) for sample, pred in parsed) / len(parsed) if parsed else 0.0,
        "parsed_total": len(parsed),
        "requested_total": len(samples),
        "parse_failures": len(samples) - len(parsed),
        "by_domain": domains,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_path", type=Path, default=DEFAULT_EVAL_PATH)
    parser.add_argument("--rm_predictions_path", type=Path, default=DEFAULT_RM_PREDICTIONS)
    parser.add_argument("--output_dir", type=Path, default=Path("eval_results/go_browse_reward_model/gpt_judge_baseline"))
    parser.add_argument("--model", type=str, default="gpt-5-mini")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--sample_strategy", choices=["first", "random", "stratified"], default="first")
    parser.add_argument("--max_obs_chars", type=int, default=3000)
    parser.add_argument("--max_completion_tokens", type=int, default=1024)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--history_turns", type=int, default=-1)
    parser.add_argument("--axtree_field", choices=["obs", "obs_visible"], default="obs")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_retries", type=int, default=3)
    parser.add_argument("--dotenv", type=Path, default=Path(".env"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_dotenv(args.dotenv)
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set and was not found in the dotenv file.")
    samples = load_samples(args)
    rm_records = load_rm_predictions(args.rm_predictions_path)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = args.output_dir / "predictions.jsonl"
    predictions: list[int | None] = []
    raw_outputs: list[str] = []
    system = (
        "You are judging web-agent action choices. Use the task, action history, "
        "current accessibility tree, and candidate actions. Do not use future next states."
    )
    def judge_one(index: int, sample: Sample) -> tuple[int, int | None, dict[str, Any]]:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": build_prompt(sample, args.max_obs_chars)},
        ]
        try:
            raw = call_chat_completions(
                api_key,
                args.model,
                messages,
                args.max_retries,
                args.max_completion_tokens,
            )
            pred = parse_choice(raw, len(sample.candidates))
        except Exception as exc:  # noqa: BLE001 - keep eval moving.
            raw = f"ERROR: {type(exc).__name__}: {exc}"
            pred = None
        record: dict[str, Any] = {
            "sample_index": index,
            "sample_id": sample.sample_id,
            "domain": sample.domain,
            "label": sample.label,
            "gold_action": sample.candidates[sample.label].action,
            "gpt_prediction": pred,
            "gpt_correct": None if pred is None else pred == sample.label,
            "gpt_raw": raw,
            "candidates": [
                {"index": cand_idx, "action": candidate.action, "is_gold": candidate.is_gold}
                for cand_idx, candidate in enumerate(sample.candidates)
            ],
        }
        if sample.sample_id in rm_records:
            rm_record = rm_records[sample.sample_id]
            record["rm_prediction"] = rm_record.get("rm_prediction")
            record["heuristic_prediction"] = rm_record.get("heuristic_prediction")
            record["random_prediction"] = rm_record.get("random_prediction")
        return index, pred, record

    records: list[dict[str, Any] | None] = [None] * len(samples)
    if args.concurrency <= 1:
        for index, sample in enumerate(samples):
            _, _, record = judge_one(index, sample)
            records[index] = record
            if (index + 1) % 10 == 0:
                print(f"[gpt] processed {index + 1}/{len(samples)}", flush=True)
    else:
        completed = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = [executor.submit(judge_one, index, sample) for index, sample in enumerate(samples)]
            for future in as_completed(futures):
                index, _, record = future.result()
                records[index] = record
                completed += 1
                if completed % 10 == 0 or completed == len(samples):
                    print(f"[gpt] processed {completed}/{len(samples)}", flush=True)

    with predictions_path.open("w", encoding="utf-8") as f:
        for index, record in enumerate(records):
            if record is None:
                raise RuntimeError(f"Missing GPT judge record for sample index {index}")
            predictions.append(record["gpt_prediction"])
            raw_outputs.append(record["gpt_raw"])
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    metrics = {"model": args.model, **accuracy_table(samples, predictions)}
    comparable = [
        (sample, pred, rm_records.get(sample.sample_id))
        for sample, pred in zip(samples, predictions, strict=True)
        if pred is not None and sample.sample_id in rm_records
    ]
    if comparable:
        metrics["reward_model_accuracy_on_subset"] = sum(
            int(record.get("rm_prediction") == sample.label) for sample, _, record in comparable
        ) / len(comparable)
        metrics["heuristic_accuracy_on_subset"] = sum(
            int(record.get("heuristic_prediction") == sample.label) for sample, _, record in comparable
        ) / len(comparable)
        metrics["random_accuracy_on_subset"] = sum(
            int(record.get("random_prediction") == sample.label) for sample, _, record in comparable
        ) / len(comparable)
        metrics["agreement_with_reward_model"] = sum(
            int(record.get("rm_prediction") == pred) for _, pred, record in comparable
        ) / len(comparable)

    metrics_path = args.output_dir / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[metrics] {json.dumps(metrics, sort_keys=True)}", flush=True)
    print(f"[wrote] {metrics_path}", flush=True)
    print(f"[wrote] {predictions_path}", flush=True)


if __name__ == "__main__":
    main()
