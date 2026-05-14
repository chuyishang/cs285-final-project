#!/usr/bin/env python3
"""Train grouped/listwise reward models on Go-Browse candidates.

Modes:
- transition: score goal/current/action/next_state transition candidates.
- action: score goal/current/action candidates only. This is the cheap baseline.
- future_latent: score goal/current/action candidates with cached world-model
  future-state latents. This mode does not include oracle next-state text.

Each grouped sample is converted into multiple candidate prompts. The model
scores each candidate independently, then a listwise cross-entropy loss pushes
the gold candidate score above the negative candidate scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
from transformers.modeling_outputs import SequenceClassifierOutput


DEFAULT_DATASET_DIR = Path(
    "/scratch/2026_04/shang/go-browse-wa-raw/"
    "grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/"
    "splits/task_80_20_seed42"
)
DEFAULT_CHECKPOINT_ROOT = Path("/scratch/current/shang/checkpoints")
DEFAULT_RUN_NAME = "qwen3-1.7b-listwise-rm-neg4-clean"

TRANSITION_SYSTEM_PROMPT = (
    "You are scoring candidate web-agent state transitions. Given the user task, "
    "past actions, current browser state, candidate action, and resulting next "
    "state, assign a higher score to the transition that best advances the task."
)
ACTION_SYSTEM_PROMPT = (
    "You are scoring candidate web-agent actions. Given the user task, past "
    "actions, current browser state, and candidate action, assign a higher score "
    "to the action that best advances the task."
)
FUTURE_LATENT_SYSTEM_PROMPT = (
    "You are scoring candidate web-agent actions. Given the user task, past "
    "actions, current browser state, candidate action, and a hidden world-model "
    "representation of the predicted next state, assign a higher score to the "
    "action that best advances the task."
)
FUTURE_TEXT_SYSTEM_PROMPT = (
    "You are scoring candidate web-agent actions. Given the user task, past "
    "actions, current browser state, candidate action, and a world model's "
    "natural-language predicted next state, assign a higher score to the "
    "candidate that best advances the task."
)
PADDED_CANDIDATE_TEXT = "Padded candidate. This entry should be ignored."
PREDICTED_STATE_RE = re.compile(r"<predicted_state>\s*(.*?)\s*</predicted_state>", re.DOTALL | re.IGNORECASE)


def patch_peft_tensor_parallel_compat() -> None:
    try:
        import transformers.integrations.tensor_parallel as tensor_parallel
    except Exception as exc:
        if os.environ.get("RANK", "0") == "0":
            print(f"[warning] could not inspect Transformers tensor_parallel module: {exc}")
        return

    if hasattr(tensor_parallel, "EmbeddingParallel"):
        return
    if hasattr(tensor_parallel, "RowwiseParallel"):
        tensor_parallel.EmbeddingParallel = tensor_parallel.RowwiseParallel
        if os.environ.get("RANK", "0") == "0":
            print("[compat] aliased tensor_parallel.EmbeddingParallel to RowwiseParallel for PEFT")


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def safe_path_name(name: str) -> str:
    safe = name.strip().replace("/", "_").replace(" ", "_")
    return safe or DEFAULT_RUN_NAME


def resolve_output_dir(args: argparse.Namespace) -> Path:
    if args.output_dir is not None:
        return args.output_dir
    run_name = safe_path_name(args.wandb_run_name or DEFAULT_RUN_NAME)
    return DEFAULT_CHECKPOINT_ROOT / run_name


def configure_wandb_env(args: argparse.Namespace) -> None:
    if args.report_to != "wandb":
        return
    if args.wandb_project:
        os.environ["WANDB_PROJECT"] = args.wandb_project
    if args.wandb_run_name:
        os.environ["WANDB_RUN_NAME"] = args.wandb_run_name
    if args.wandb_group:
        os.environ["WANDB_RUN_GROUP"] = args.wandb_group
    if args.wandb_entity:
        os.environ["WANDB_ENTITY"] = args.wandb_entity
    if args.wandb_tags:
        os.environ["WANDB_TAGS"] = args.wandb_tags
    if args.wandb_mode:
        os.environ["WANDB_MODE"] = args.wandb_mode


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


def truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[... truncated ...]"


def extract_predicted_state(text: str) -> str:
    match = PREDICTED_STATE_RE.search(text or "")
    if match:
        return match.group(1).strip()
    return (text or "").strip()


def parse_negative_type_weights(spec: str) -> dict[str, float]:
    weights: dict[str, float] = {}
    if not spec:
        return weights
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Invalid negative type weight {item!r}; expected type=value")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise ValueError(f"Invalid negative type weight {item!r}; empty type")
        weights[key] = float(value)
    return weights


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
                raise ValueError(f"Expected object on {path}:{line_no}")
            samples.append(obj)
    return samples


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


def iter_candidates(sample: dict[str, Any]) -> list[tuple[Any, dict[str, Any]]]:
    candidates = sample.get("candidates")
    if isinstance(candidates, list):
        return [(idx, candidate) for idx, candidate in enumerate(candidates) if isinstance(candidate, dict)]
    if isinstance(candidates, dict):
        return [(key, candidate) for key, candidate in candidates.items() if isinstance(candidate, dict)]
    return []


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


def format_past_actions(actions: list[str]) -> str:
    if not actions:
        return "(none)"
    return "\n".join(f"{idx + 1}. {action}" for idx, action in enumerate(actions))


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


class FutureLatentCache:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.manifest_path = cache_dir / "manifest.json"
        self.index_path = cache_dir / "index.jsonl"
        if not self.manifest_path.exists():
            raise FileNotFoundError(f"Missing latent manifest: {self.manifest_path}")
        if not self.index_path.exists():
            raise FileNotFoundError(f"Missing latent index: {self.index_path}")

        self.manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.latents: dict[tuple[str, str], torch.Tensor] = {}
        self.metadata: dict[tuple[str, str], dict[str, Any]] = {}
        self.stats: Counter[str] = Counter()
        self.latent_dim: int | None = None
        self._load_shards()

    def _load_shards(self) -> None:
        shards = self.manifest.get("shards")
        if not isinstance(shards, list) or not shards:
            raise ValueError(f"Latent manifest has no shards: {self.manifest_path}")

        for shard in shards:
            if not isinstance(shard, dict):
                continue
            shard_file = shard.get("file")
            if not shard_file:
                continue
            shard_path = self.cache_dir / str(shard_file)
            payload = torch.load(shard_path, map_location="cpu", weights_only=False)
            latents = payload.get("latents")
            records = payload.get("records")
            if not isinstance(latents, torch.Tensor) or not isinstance(records, list):
                raise ValueError(f"Malformed latent shard: {shard_path}")
            if self.latent_dim is None:
                self.latent_dim = int(latents.shape[-1])
            elif self.latent_dim != int(latents.shape[-1]):
                raise ValueError(f"Mixed latent dimensions in {shard_path}")

            for row, record in enumerate(records):
                if not isinstance(record, dict):
                    continue
                candidate_id = first_string(record.get("candidate_id"))
                split = first_string(record.get("split"))
                if not candidate_id or not split:
                    continue
                latent_row = int(record.get("latent_row", row))
                key = (split, candidate_id)
                self.latents[key] = latents[latent_row].detach().cpu()
                self.metadata[key] = record
                self.stats[f"{split}_latents"] += 1
                self.stats["total_latents"] += 1

        if self.latent_dim is None:
            raise ValueError(f"No usable latents found in {self.cache_dir}")

    def get(self, split: str, candidate_id: str) -> torch.Tensor | None:
        return self.latents.get((split, candidate_id))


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
                        record.get("text"),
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


def build_candidate_text(
    sample: dict[str, Any],
    candidate: dict[str, Any],
    *,
    reward_input_mode: str,
    include_url: bool,
    axtree_field: str,
    next_axtree_field: str,
    history_turns: int,
    max_current_obs_chars: int,
    max_next_obs_chars: int,
    max_future_text_chars: int = 0,
    future_text: str | None = None,
) -> str:
    current_state = sample.get("current_state") if isinstance(sample.get("current_state"), dict) else {}
    goal = first_string(sample.get("goal"), sample.get("instruction"))
    current_obs = first_string(current_state.get(axtree_field), current_state.get("obs"), current_state.get("obs_visible"))
    action = first_string(candidate.get("action"))
    if not action:
        action = "(no executable action recorded; sampled next-state candidate)"

    parts = [
        f"User task:\n{goal}",
        f"Past actions:\n{format_past_actions(extract_past_actions(sample.get('history'), history_turns))}",
    ]
    if include_url:
        parts.append(f"Current URL:\n{first_string(current_state.get('url'))}")
    parts.extend(
        [
            "Current accessibility tree:\n"
            f"{truncate_text(current_obs, max_current_obs_chars)}",
            f"Candidate action:\n{action}",
        ]
    )

    if reward_input_mode == "transition":
        next_obs = first_string(candidate.get(next_axtree_field), candidate.get("next_obs"), candidate.get("next_obs_visible"))
        if include_url:
            parts.append(f"Candidate next URL:\n{first_string(candidate.get('next_url'))}")
        parts.extend(
            [
                "Candidate next accessibility tree:\n"
                f"{truncate_text(next_obs, max_next_obs_chars)}",
                "Score this candidate transition for task progress.",
            ]
        )
    elif reward_input_mode == "action":
        parts.append("Score this candidate action for task progress.")
    elif reward_input_mode == "future_latent":
        parts.append("Score this candidate action for task progress using the provided hidden future-state representation.")
    elif reward_input_mode == "future_text":
        if future_text is None:
            raise ValueError("future_text is required for reward_input_mode=future_text")
        parts.extend(
            [
                "World-model predicted next state:\n"
                f"{truncate_text(future_text, max_future_text_chars)}",
                "Score this predicted future for task progress.",
            ]
        )
    else:
        raise ValueError(f"Unknown reward_input_mode: {reward_input_mode}")

    return "\n\n".join(parts)


class GoBrowseListwiseRewardDataset(Dataset):
    def __init__(
        self,
        path: Path,
        *,
        split_name: str,
        seed: int,
        reward_input_mode: str,
        latent_cache: FutureLatentCache | None,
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
        limit_samples: int | None,
        negative_type_weights: dict[str, float] | None,
    ) -> None:
        self.path = path
        self.samples: list[dict[str, Any]] = []
        self.stats: Counter[str] = Counter()
        self.soft_hist: Counter[int] = Counter()
        self.candidate_count_hist: Counter[int] = Counter()
        self.negative_type_counts: Counter[str] = Counter()

        for raw in read_jsonl(path):
            converted = self._convert_sample(
                raw,
                split_name=split_name,
                seed=seed,
                reward_input_mode=reward_input_mode,
                latent_cache=latent_cache,
                future_text_cache=future_text_cache,
                include_url=include_url,
                axtree_field=axtree_field,
                next_axtree_field=next_axtree_field,
                history_turns=history_turns,
                max_current_obs_chars=max_current_obs_chars,
                max_next_obs_chars=max_next_obs_chars,
                max_future_text_chars=max_future_text_chars,
                max_soft_negatives=max_soft_negatives,
                min_candidates=min_candidates,
                shuffle_candidates=shuffle_candidates,
                negative_type_weights=negative_type_weights,
            )
            if converted is None:
                continue
            self.samples.append(converted)
            if limit_samples is not None and len(self.samples) >= limit_samples:
                break

        if not self.samples:
            raise ValueError(f"No usable grouped samples found in {path}")

    def _convert_sample(
        self,
        sample: dict[str, Any],
        *,
        split_name: str,
        seed: int,
        reward_input_mode: str,
        latent_cache: FutureLatentCache | None,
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
        negative_type_weights: dict[str, float] | None,
    ) -> dict[str, Any] | None:
        self.stats["source_samples"] += 1
        candidates = iter_candidates(sample)
        if not candidates:
            self.stats["dropped_missing_candidates"] += 1
            return None

        sample_id = stable_sample_id(sample)
        gold_entries: list[tuple[Any, dict[str, Any], torch.Tensor | None, str | None]] = []
        negative_entries: list[tuple[Any, dict[str, Any], torch.Tensor | None, str | None]] = []
        source_soft_negatives = 0
        negative_type_weights = negative_type_weights or {}
        for key, candidate in candidates:
            is_gold = candidate_is_gold(key, candidate)
            is_soft = candidate_is_soft(candidate)
            latent: torch.Tensor | None = None
            future_text: str | None = None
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

            if reward_input_mode == "future_text":
                if future_text_cache is None:
                    raise ValueError("--future_text_cache_dir is required for reward_input_mode=future_text")
                candidate_id = stable_candidate_id(sample_id, key, candidate)
                future_text = future_text_cache.get(split_name, candidate_id)
                if future_text is None:
                    if is_gold:
                        self.stats["dropped_gold_missing_future_text"] += 1
                        return None
                    self.stats["dropped_negative_missing_future_text"] += 1
                    continue

            if is_gold:
                gold_entries.append((key, candidate, latent, future_text))
            else:
                negative_entries.append((key, candidate, latent, future_text))

        if len(gold_entries) != 1:
            self.stats["dropped_bad_gold_count"] += 1
            return None
        if len(gold_entries) + len(negative_entries) < min_candidates:
            self.stats["dropped_too_few_candidates"] += 1
            return None

        num_soft_negatives = sum(1 for _, candidate, _, _ in negative_entries if candidate_is_soft(candidate))
        self.soft_hist[source_soft_negatives if reward_input_mode == "action" else num_soft_negatives] += 1
        if reward_input_mode == "transition" and max_soft_negatives >= 0 and num_soft_negatives > max_soft_negatives:
            self.stats["dropped_too_many_soft_negatives"] += 1
            return None

        ordered = [*gold_entries, *negative_entries]
        if shuffle_candidates:
            rng = random.Random(f"{seed}:{sample_id}")
            rng.shuffle(ordered)

        gold_index = next(idx for idx, (key, candidate, _, _) in enumerate(ordered) if candidate_is_gold(key, candidate))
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
                max_future_text_chars=max_future_text_chars,
                future_text=future_text,
            )
            for _, candidate, _, future_text in ordered
        ]
        future_latents = None
        if reward_input_mode == "future_latent":
            future_latents = [latent for _, _, latent, _ in ordered]
            if any(latent is None for latent in future_latents):
                raise ValueError("Internal error: future_latent sample kept without a latent")

        neg_types = [negative_type(candidate) for _, candidate, _, _ in negative_entries]
        self.negative_type_counts.update(neg_types)
        self.candidate_count_hist[len(texts)] += 1
        self.stats["kept_samples"] += 1

        pair_weights = [
            0.0 if candidate_is_gold(key, candidate) else float(negative_type_weights.get(negative_type(candidate), 1.0))
            for key, candidate, _, _ in ordered
        ]
        candidate_types = [
            "gold" if candidate_is_gold(key, candidate) else negative_type(candidate)
            for key, candidate, _, _ in ordered
        ]

        converted = {
            "texts": texts,
            "label": gold_index,
            "pair_weights": pair_weights,
            "metadata": {
                "sample_id": sample_id,
                "task_id": first_string(sample.get("task_id")),
                "domain": first_string(sample.get("domain"), "unknown"),
                "num_soft_negatives": source_soft_negatives if reward_input_mode == "action" else num_soft_negatives,
                "negative_types": neg_types,
                "candidate_types": candidate_types,
                "num_candidates": len(texts),
            },
        }
        if future_latents is not None:
            converted["future_latents"] = future_latents
        return converted

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.samples[idx]


class ListwiseRewardCollator:
    def __init__(
        self,
        tokenizer,
        *,
        max_length: int,
        use_chat_template: bool,
        system_prompt: str,
        include_metadata: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.use_chat_template = use_chat_template
        self.system_prompt = system_prompt
        self.include_metadata = include_metadata

    def _format_text(self, text: str) -> str:
        if not self.use_chat_template:
            return text
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": text},
        ]
        return self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        max_candidates = max(len(feature["texts"]) for feature in features)
        flat_texts: list[str] = []
        candidate_mask: list[list[bool]] = []
        pair_weight_rows: list[list[float]] = []
        labels: list[int] = []
        has_future_latents = any("future_latents" in feature for feature in features)
        future_latent_rows: list[torch.Tensor] = []

        for feature in features:
            texts = list(feature["texts"])
            label = int(feature["label"])
            labels.append(label)
            mask = [True] * len(texts)
            pair_weights = [float(value) for value in feature.get("pair_weights", [])]
            if pair_weights and len(pair_weights) != len(texts):
                raise ValueError("pair_weights must align with candidate texts")
            if not pair_weights:
                pair_weights = [0.0 if idx == label else 1.0 for idx in range(len(texts))]
            if has_future_latents:
                latents = list(feature.get("future_latents", []))
                if len(latents) != len(texts):
                    raise ValueError("future_latents must align with candidate texts")
                if latents:
                    zero_latent = torch.zeros_like(latents[0])
                else:
                    raise ValueError("future_latent mode received a sample with no latents")
            while len(texts) < max_candidates:
                texts.append(PADDED_CANDIDATE_TEXT)
                mask.append(False)
                pair_weights.append(0.0)
                if has_future_latents:
                    latents.append(zero_latent)
            flat_texts.extend(self._format_text(text) for text in texts)
            candidate_mask.append(mask)
            pair_weight_rows.append(pair_weights)
            if has_future_latents:
                future_latent_rows.append(torch.stack(latents, dim=0))

        tokenized = self.tokenizer(
            flat_texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch_size = len(features)
        input_ids = tokenized["input_ids"].view(batch_size, max_candidates, -1)
        attention_mask = tokenized["attention_mask"].view(batch_size, max_candidates, -1)
        batch = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "candidate_mask": torch.tensor(candidate_mask, dtype=torch.bool),
            "pair_weights": torch.tensor(pair_weight_rows, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
        if has_future_latents:
            batch["future_latents"] = torch.stack(future_latent_rows, dim=0)
        if self.include_metadata:
            batch["metadata"] = [feature["metadata"] for feature in features]
        return batch


def candidate_scores(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    candidate_mask: torch.Tensor,
    future_latents: torch.Tensor | None = None,
) -> torch.Tensor:
    batch_size, num_candidates, seq_len = input_ids.shape
    flattened_future_latents = None
    if future_latents is not None:
        flattened_future_latents = future_latents.view(batch_size * num_candidates, -1)
    model_inputs = {
        "input_ids": input_ids.view(batch_size * num_candidates, seq_len),
        "attention_mask": attention_mask.view(batch_size * num_candidates, seq_len),
    }
    if flattened_future_latents is not None:
        model_inputs["future_latents"] = flattened_future_latents
    outputs = model(**model_inputs)
    logits = outputs.logits
    if logits.ndim == 2 and logits.shape[-1] == 1:
        scores = logits[:, 0]
    else:
        scores = logits.view(logits.shape[0], -1)[:, 0]
    scores = scores.view(batch_size, num_candidates)
    return scores.masked_fill(~candidate_mask, torch.finfo(scores.dtype).min)


class ListwiseRewardTrainer(Trainer):
    def __init__(
        self,
        *args: Any,
        listwise_temperature: float = 1.0,
        loss_type: str = "listwise_ce",
        dpo_beta: float = 1.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.listwise_temperature = listwise_temperature
        self.loss_type = loss_type
        self.dpo_beta = dpo_beta

    def compute_loss(
        self,
        model: torch.nn.Module,
        inputs: dict[str, torch.Tensor],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ):
        labels = inputs.pop("labels")
        candidate_mask = inputs.pop("candidate_mask")
        pair_weights = inputs.pop("pair_weights", None)
        scores = candidate_scores(
            model,
            inputs["input_ids"],
            inputs["attention_mask"],
            candidate_mask,
            future_latents=inputs.get("future_latents"),
        )

        if self.loss_type == "listwise_ce":
            loss = torch.nn.functional.cross_entropy(scores / self.listwise_temperature, labels)
        elif self.loss_type == "pairwise_dpo":
            gold_scores = scores.gather(1, labels[:, None])
            negative_mask = candidate_mask.clone()
            negative_mask.scatter_(1, labels[:, None], False)
            if pair_weights is None:
                weights = negative_mask.to(dtype=scores.dtype)
            else:
                weights = pair_weights.to(device=scores.device, dtype=scores.dtype) * negative_mask.to(dtype=scores.dtype)
            pair_losses = torch.nn.functional.softplus(-self.dpo_beta * (gold_scores - scores))
            denominators = weights.sum(dim=1)
            sample_losses = (pair_losses * weights).sum(dim=1) / denominators.clamp_min(1.0)
            valid_samples = denominators > 0
            loss = sample_losses[valid_samples].mean() if valid_samples.any() else scores.sum() * 0.0
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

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


def compute_listwise_metrics(eval_pred) -> dict[str, float]:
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


@torch.no_grad()
def run_detailed_eval(
    model: torch.nn.Module,
    dataset: GoBrowseListwiseRewardDataset,
    collator: ListwiseRewardCollator,
    *,
    batch_size: int,
) -> dict[str, Any]:
    model.eval()
    device = next(model.parameters()).device
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collator)
    total = 0
    correct = 0
    ranks: list[int] = []
    margins: list[float] = []
    by_domain: dict[str, Counter[str]] = defaultdict(Counter)
    by_soft_count: dict[int, Counter[str]] = defaultdict(Counter)
    by_candidate_count: dict[int, Counter[str]] = defaultdict(Counter)
    by_negative_type: dict[str, Counter[str]] = defaultdict(Counter)
    pairwise_counts: Counter[str] = Counter()
    pairwise_by_negative_type: dict[str, Counter[str]] = defaultdict(Counter)
    pairwise_margins: list[float] = []
    pairwise_margins_by_negative_type: dict[str, list[float]] = defaultdict(list)

    for batch in loader:
        metadata = batch.pop("metadata")
        labels = batch["labels"].to(device)
        candidate_mask = batch["candidate_mask"].to(device)
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        future_latents = batch.get("future_latents")
        if future_latents is not None:
            future_latents = future_latents.to(device)
        scores = candidate_scores(model, input_ids, attention_mask, candidate_mask, future_latents=future_latents)
        pred = scores.argmax(dim=1)
        gold_scores = scores[torch.arange(scores.shape[0], device=device), labels]
        masked_scores = scores.clone()
        masked_scores[torch.arange(scores.shape[0], device=device), labels] = torch.finfo(scores.dtype).min
        best_negative_scores = masked_scores.max(dim=1).values
        batch_ranks = 1 + (scores > gold_scores[:, None]).sum(dim=1)

        for idx, meta in enumerate(metadata):
            is_correct = bool(pred[idx].item() == labels[idx].item())
            total += 1
            correct += int(is_correct)
            rank = int(batch_ranks[idx].item())
            ranks.append(rank)
            margins.append(float((gold_scores[idx] - best_negative_scores[idx]).item()))
            domain = str(meta.get("domain", "unknown"))
            soft_count = int(meta.get("num_soft_negatives", 0))
            candidate_count = int(meta.get("num_candidates", 0))
            by_domain[domain]["total"] += 1
            by_domain[domain]["correct"] += int(is_correct)
            by_soft_count[soft_count]["total"] += 1
            by_soft_count[soft_count]["correct"] += int(is_correct)
            by_candidate_count[candidate_count]["total"] += 1
            by_candidate_count[candidate_count]["correct"] += int(is_correct)
            for neg_type in meta.get("negative_types", []):
                by_negative_type[str(neg_type)]["total"] += 1
                by_negative_type[str(neg_type)]["sample_correct"] += int(is_correct)
            candidate_types = list(meta.get("candidate_types") or [])
            if not candidate_types:
                candidate_types = ["gold" if cand_idx == labels[idx].item() else "negative" for cand_idx in range(candidate_count)]
            for cand_idx, candidate_type in enumerate(candidate_types[: scores.shape[1]]):
                if cand_idx == labels[idx].item() or not bool(candidate_mask[idx, cand_idx].item()):
                    continue
                margin = float((gold_scores[idx] - scores[idx, cand_idx]).item())
                is_pair_correct = margin > 0.0
                pairwise_counts["total"] += 1
                pairwise_counts["correct"] += int(is_pair_correct)
                pairwise_margins.append(margin)
                neg_key = str(candidate_type)
                pairwise_by_negative_type[neg_key]["total"] += 1
                pairwise_by_negative_type[neg_key]["correct"] += int(is_pair_correct)
                pairwise_margins_by_negative_type[neg_key].append(margin)

    def accuracy_table(table: dict[Any, Counter[str]]) -> dict[str, dict[str, float]]:
        result: dict[str, dict[str, float]] = {}
        for key, counts in sorted(table.items(), key=lambda item: str(item[0])):
            denom = counts["total"]
            result[str(key)] = {"accuracy": counts["correct"] / denom if denom else 0.0, "total": int(denom)}
        return result

    negative_type_table: dict[str, dict[str, float]] = {}
    for key, counts in sorted(by_negative_type.items()):
        denom = counts["total"]
        negative_type_table[key] = {
            "sample_accuracy": counts["sample_correct"] / denom if denom else 0.0,
            "candidate_count": int(denom),
        }

    pairwise_negative_type_table: dict[str, dict[str, float]] = {}
    for key, counts in sorted(pairwise_by_negative_type.items()):
        denom = counts["total"]
        type_margins = pairwise_margins_by_negative_type.get(key, [])
        pairwise_negative_type_table[key] = {
            "accuracy": counts["correct"] / denom if denom else 0.0,
            "total": int(denom),
            "mean_margin": float(np.mean(type_margins)) if type_margins else 0.0,
        }

    return {
        "top1_accuracy": correct / total if total else 0.0,
        "total": total,
        "mean_gold_rank": float(np.mean(ranks)) if ranks else 0.0,
        "mrr": float(np.mean([1.0 / rank for rank in ranks])) if ranks else 0.0,
        "mean_margin": float(np.mean(margins)) if margins else 0.0,
        "pairwise_accuracy": pairwise_counts["correct"] / pairwise_counts["total"] if pairwise_counts["total"] else 0.0,
        "pairwise_total": int(pairwise_counts["total"]),
        "pairwise_mean_margin": float(np.mean(pairwise_margins)) if pairwise_margins else 0.0,
        "by_domain": accuracy_table(by_domain),
        "by_num_soft_negatives": accuracy_table(by_soft_count),
        "by_num_candidates": accuracy_table(by_candidate_count),
        "by_negative_type": negative_type_table,
        "pairwise_by_negative_type": pairwise_negative_type_table,
    }


def flatten_metrics(prefix: str, metrics: dict[str, Any]) -> dict[str, float | int]:
    flat: dict[str, float | int] = {}
    for key, value in metrics.items():
        metric_key = f"{prefix}/{key}"
        if isinstance(value, dict):
            flat.update(flatten_metrics(metric_key, value))
        elif isinstance(value, (int, float, np.integer, np.floating)):
            flat[metric_key] = float(value)
    return flat


def log_final_eval_to_wandb(metrics: dict[str, Any] | None) -> None:
    if not metrics:
        return
    try:
        import wandb
    except Exception as exc:
        print(f"[warning] could not import wandb for final detailed eval logging: {exc}")
        return
    if wandb.run is None:
        return
    wandb.log(flatten_metrics("final_detailed_eval", metrics))


class FutureLatentRewardModel(torch.nn.Module):
    def __init__(
        self,
        text_model: torch.nn.Module,
        *,
        latent_dim: int,
        latent_head_hidden_size: int,
        latent_dropout: float,
        latent_scale: float,
    ) -> None:
        super().__init__()
        self.text_model = text_model
        self.latent_dim = latent_dim
        self.latent_head_hidden_size = latent_head_hidden_size
        self.latent_scale = latent_scale
        self.config = text_model.config
        if hasattr(text_model, "generation_config"):
            self.generation_config = text_model.generation_config
        self.latent_head = torch.nn.Sequential(
            torch.nn.LayerNorm(latent_dim),
            torch.nn.Linear(latent_dim, latent_head_hidden_size),
            torch.nn.SiLU(),
            torch.nn.Dropout(latent_dropout),
            torch.nn.Linear(latent_head_hidden_size, 1),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        future_latents: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> SequenceClassifierOutput:
        if future_latents is None:
            raise ValueError("future_latents are required for FutureLatentRewardModel")
        outputs = self.text_model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        text_logits = outputs.logits
        latent_logits = self.latent_head(future_latents.float()).to(dtype=text_logits.dtype, device=text_logits.device)
        logits = text_logits + self.latent_scale * latent_logits
        return SequenceClassifierOutput(
            loss=None,
            logits=logits,
            hidden_states=getattr(outputs, "hidden_states", None),
            attentions=getattr(outputs, "attentions", None),
        )

    def gradient_checkpointing_enable(self, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self.text_model, "gradient_checkpointing_enable"):
            return self.text_model.gradient_checkpointing_enable(*args, **kwargs)
        return None

    def enable_input_require_grads(self) -> Any:
        if hasattr(self.text_model, "enable_input_require_grads"):
            return self.text_model.enable_input_require_grads()
        return None

    def get_input_embeddings(self) -> Any:
        if hasattr(self.text_model, "get_input_embeddings"):
            return self.text_model.get_input_embeddings()
        return None

    def print_trainable_parameters(self) -> None:
        if hasattr(self.text_model, "print_trainable_parameters"):
            self.text_model.print_trainable_parameters()
        trainable = sum(param.numel() for param in self.latent_head.parameters() if param.requires_grad)
        total = sum(param.numel() for param in self.latent_head.parameters())
        print(f"latent_head trainable params: {trainable:,} || total params: {total:,}")

    def save_pretrained(self, save_directory: str | os.PathLike[str], **kwargs: Any) -> None:
        save_path = Path(save_directory)
        save_path.mkdir(parents=True, exist_ok=True)
        if hasattr(self.text_model, "save_pretrained"):
            self.text_model.save_pretrained(save_path, **kwargs)
        else:
            torch.save(self.text_model.state_dict(), save_path / "text_model_state.pt")
        torch.save(
            {
                "latent_head": self.latent_head.state_dict(),
                "latent_dim": self.latent_dim,
                "latent_head_hidden_size": self.latent_head_hidden_size,
                "latent_scale": self.latent_scale,
            },
            save_path / "future_latent_head.pt",
        )


def configure_lora(
    model: torch.nn.Module,
    *,
    training_mode: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
    modules_to_save: list[str] | None,
) -> torch.nn.Module:
    if training_mode == "full":
        return model
    if training_mode != "lora":
        raise ValueError(f"Unknown training mode: {training_mode}")
    for param in model.parameters():
        param.requires_grad = False
    peft_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="SEQ_CLS",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"],
        modules_to_save=modules_to_save,
    )
    return get_peft_model(model, peft_config)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", type=Path, default=DEFAULT_DATASET_DIR / "train.jsonl")
    parser.add_argument("--eval_path", type=Path, default=DEFAULT_DATASET_DIR / "val.jsonl")
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=None,
        help="Output checkpoint directory. Defaults to /scratch/current/shang/checkpoints/<wandb_run_name>.",
    )
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--attn_impl", choices=["flash_attention_2", "sdpa", "eager"], default="sdpa")
    parser.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    parser.add_argument("--training_mode", choices=["lora", "full"], default="lora")
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--modules_to_save", type=str, default="score")
    parser.add_argument("--reward_input_mode", choices=["transition", "action", "future_latent", "future_text"], default="transition")
    parser.add_argument(
        "--latent_cache_dir",
        type=Path,
        default=None,
        help="Directory containing cached world-model future latents for reward_input_mode=future_latent.",
    )
    parser.add_argument(
        "--future_text_cache_dir",
        type=Path,
        default=None,
        help="File or directory containing cached natural-language world-model futures for reward_input_mode=future_text.",
    )
    parser.add_argument("--latent_head_hidden_size", type=int, default=1024)
    parser.add_argument("--latent_dropout", type=float, default=0.05)
    parser.add_argument("--latent_scale", type=float, default=1.0)
    parser.add_argument("--include_url", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--axtree_field", choices=["obs", "obs_visible"], default="obs")
    parser.add_argument("--next_axtree_field", choices=["next_obs", "next_obs_visible"], default="next_obs")
    parser.add_argument("--history_turns", type=int, default=-1)
    parser.add_argument("--max_current_obs_chars", type=int, default=8000)
    parser.add_argument("--max_next_obs_chars", type=int, default=8000)
    parser.add_argument("--max_future_text_chars", type=int, default=1200)
    parser.add_argument("--max_length", type=int, default=8192)
    parser.add_argument(
        "--max_soft_negatives",
        type=int,
        default=2,
        help="Transition mode only: drop grouped samples with more than this many soft negatives. Use -1 to disable.",
    )
    parser.add_argument("--min_candidates", type=int, default=2)
    parser.add_argument("--shuffle_candidates", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use_chat_template", action=argparse.BooleanOptionalAction, default=True)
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
    parser.add_argument("--listwise_temperature", type=float, default=1.0)
    parser.add_argument("--loss_type", choices=["listwise_ce", "pairwise_dpo"], default="listwise_ce")
    parser.add_argument("--dpo_beta", type=float, default=1.0)
    parser.add_argument(
        "--negative_type_weights",
        type=str,
        default="",
        help="Comma-separated weights for pairwise_dpo, e.g. hard_negative=1.5,detour_negative=1.5,easy_negative=1.0,soft_negative=0.5.",
    )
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
    parser.add_argument("--wandb_tags", type=str, default="go-browse,listwise-rm,qwen3")
    parser.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default="online")
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit_train_samples", type=int, default=None)
    parser.add_argument("--limit_eval_samples", type=int, default=None)
    parser.add_argument("--detailed_eval", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry_run", action="store_true")
    return parser.parse_args()


def print_dataset_summary(name: str, dataset: GoBrowseListwiseRewardDataset) -> None:
    summary = {
        "path": str(dataset.path),
        "usable_samples": len(dataset),
        "stats": dict(sorted(dataset.stats.items())),
        "source_soft_negative_histogram": dict(sorted(dataset.soft_hist.items())),
        "candidate_count_histogram": dict(sorted(dataset.candidate_count_hist.items())),
        "negative_type_counts": dict(sorted(dataset.negative_type_counts.items())),
    }
    print(f"[{name}] {json.dumps(summary, sort_keys=True)}")


def write_run_manifest(
    output_dir: Path,
    args: argparse.Namespace,
    train_dataset: GoBrowseListwiseRewardDataset,
    eval_dataset: GoBrowseListwiseRewardDataset | None,
    final_eval_metrics: dict[str, Any] | None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "train_dataset": {
            "path": str(train_dataset.path),
            "samples": len(train_dataset),
            "stats": dict(sorted(train_dataset.stats.items())),
            "source_soft_negative_histogram": dict(sorted(train_dataset.soft_hist.items())),
            "candidate_count_histogram": dict(sorted(train_dataset.candidate_count_hist.items())),
            "negative_type_counts": dict(sorted(train_dataset.negative_type_counts.items())),
        },
        "eval_dataset": None
        if eval_dataset is None
        else {
            "path": str(eval_dataset.path),
            "samples": len(eval_dataset),
            "stats": dict(sorted(eval_dataset.stats.items())),
            "source_soft_negative_histogram": dict(sorted(eval_dataset.soft_hist.items())),
            "candidate_count_histogram": dict(sorted(eval_dataset.candidate_count_hist.items())),
            "negative_type_counts": dict(sorted(eval_dataset.negative_type_counts.items())),
        },
        "final_detailed_eval": final_eval_metrics,
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir = resolve_output_dir(args)
    patch_peft_tensor_parallel_compat()
    setup_seed(args.seed)
    configure_wandb_env(args)

    latent_cache = None
    if args.reward_input_mode == "future_latent":
        if args.latent_cache_dir is None:
            raise ValueError("--latent_cache_dir is required for reward_input_mode=future_latent")
        latent_cache = FutureLatentCache(args.latent_cache_dir)
        print(f"[future_latents] {json.dumps(dict(sorted(latent_cache.stats.items())), sort_keys=True)}")

    future_text_cache = None
    if args.reward_input_mode == "future_text":
        if args.future_text_cache_dir is None:
            raise ValueError("--future_text_cache_dir is required for reward_input_mode=future_text")
        future_text_cache = FutureTextCache(args.future_text_cache_dir)
        print(f"[future_text_cache] {json.dumps(dict(sorted(future_text_cache.stats.items())), sort_keys=True)}")

    negative_type_weights = parse_negative_type_weights(args.negative_type_weights)
    if negative_type_weights:
        print(f"[negative_type_weights] {json.dumps(negative_type_weights, sort_keys=True)}")

    dataset_kwargs = dict(
        seed=args.seed,
        reward_input_mode=args.reward_input_mode,
        latent_cache=latent_cache,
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
        negative_type_weights=negative_type_weights,
    )
    train_dataset = GoBrowseListwiseRewardDataset(
        args.train_path,
        split_name="train",
        limit_samples=args.limit_train_samples,
        **dataset_kwargs,
    )
    eval_dataset = None
    if args.eval_path:
        eval_dataset = GoBrowseListwiseRewardDataset(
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
        print("[dry_run] loaded datasets and wrote run_manifest.json")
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

    if args.reward_input_mode == "action":
        system_prompt = ACTION_SYSTEM_PROMPT
    elif args.reward_input_mode == "future_latent":
        system_prompt = FUTURE_LATENT_SYSTEM_PROMPT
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
    trainer = ListwiseRewardTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        compute_metrics=compute_listwise_metrics if eval_dataset is not None else None,
        listwise_temperature=args.listwise_temperature,
        loss_type=args.loss_type,
        dpo_beta=args.dpo_beta,
    )

    train_kwargs = {}
    if args.resume_from_checkpoint:
        train_kwargs["resume_from_checkpoint"] = args.resume_from_checkpoint
    trainer.train(**train_kwargs)
    trainer.save_model(str(args.output_dir))
    tokenizer.save_pretrained(str(args.output_dir))

    final_detailed_eval = None
    if args.detailed_eval and eval_dataset is not None and trainer.is_world_process_zero():
        eval_collator = ListwiseRewardCollator(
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
        log_final_eval_to_wandb(final_detailed_eval)

    if trainer.is_world_process_zero():
        write_run_manifest(args.output_dir, args, train_dataset, eval_dataset, final_detailed_eval)
    print("Done.")


if __name__ == "__main__":
    main()
