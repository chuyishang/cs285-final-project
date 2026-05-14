#!/usr/bin/env python3
"""
Convert preference trees to grouped per-step training samples.

Each grouped output JSONL sample is one decision point:
  - gold history from the start through the current state
  - past gold actions embedded in the history
  - current state metadata
  - exactly one gold candidate and four negative candidates by default

The converter can also emit a pairwise-expanded JSONL file where each grouped
sample becomes four gold-vs-negative preference pairs. The pairwise file is the
2-choice training format with only `candidates: {"gold": ..., "negative": ...}`
for the choices; the grouped file is retained as the 5-choice source format
with one gold candidate and four negatives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from go_browse_paths import (
    DEFAULT_GROUPED_GRAPH_DATASET_PATH,
    DEFAULT_GROUPED_GRAPH_FORMAT_DIR,
    DEFAULT_PREFERENCE_TREES_DIR,
)


TRUE_NOOP_PREFIXES = ("noop(", "scroll(", "wait(")
NODE_ID_RE = re.compile(r"\[\d+\]")
RELATIVE_TIME_RE = re.compile(r"\b\d+\s+(seconds?|minutes?|hours?|days?|weeks?|months?|years?)\s+ago\b")
TOOLTIP_ID_RE = re.compile(r"__bv_tooltip_\d+__")
BUSY_FLAG_RE = re.compile(r",? ?busy=1")
SHOPPING_UENC_RE = re.compile(r"/uenc/[^/'\s]+")
VOLATILE_URL_PATTERNS = (
    re.compile(r"([?&]_)=\d+"),
    re.compile(r"(_=)\d+"),
    re.compile(r"(force_new_section_timestamp=)\d+"),
    re.compile(r"(feed_token=)[^&']+"),
)
DEFAULT_MIN_NEGATIVES_PER_STEP = 4
DEFAULT_MAX_NEGATIVES_PER_STEP = 4
DEFAULT_NEGATIVE_TYPE_PRIORITY = ("detour_negative", "hard_negative", "easy_negative")
DEFAULT_PAIRWISE_GROUPED_GRAPH_DATASET_NAME = "grouped_graph_pairwise_dataset.jsonl"
BASE_DEDUPE_NORMALIZATION_VERSION = "node_id_relative_time_v1"
SAFE_NOISE_DEDUPE_NORMALIZATION_VERSION = "node_id_relative_time_tooltip_busy_uenc_v1"


def is_true_noop(action: str) -> bool:
    return action.strip().lower().startswith(TRUE_NOOP_PREFIXES)


def normalize_obs_for_dedupe(obs: str, safe_noise_dedupe: bool = False) -> str:
    text = NODE_ID_RE.sub("[N]", obs or "")
    text = RELATIVE_TIME_RE.sub("N time ago", text)
    if safe_noise_dedupe:
        text = TOOLTIP_ID_RE.sub("__bv_tooltip_N__", text)
        text = BUSY_FLAG_RE.sub("", text)
        text = SHOPPING_UENC_RE.sub("/uenc/UENC", text)
        for pattern in VOLATILE_URL_PATTERNS:
            text = pattern.sub(lambda match: match.group(1) + "N", text)
    return text


def dedupe_normalization_version(safe_noise_dedupe: bool) -> str:
    if safe_noise_dedupe:
        return SAFE_NOISE_DEDUPE_NORMALIZATION_VERSION
    return BASE_DEDUPE_NORMALIZATION_VERSION


def parse_negative_type_priority(value: str) -> Dict[str, int]:
    priority = [item.strip() for item in value.split(",") if item.strip()]
    if not priority:
        raise ValueError("negative type priority cannot be empty")
    allowed = {"detour_negative", "hard_negative", "easy_negative"}
    unknown = sorted(set(priority) - allowed)
    if unknown:
        raise ValueError(f"unknown negative type(s) in priority: {unknown}")
    return {negative_type: index for index, negative_type in enumerate(priority)}


def state_dedupe_key(state_id: str, nodes: Dict[str, Any], safe_noise_dedupe: bool = False) -> str:
    node = nodes.get(state_id, {})
    obs = node.get("obs_visible_snippet") or node.get("obs_snippet") or ""
    if not obs:
        return state_id
    basis = (node.get("url", "") or "") + normalize_obs_for_dedupe(obs, safe_noise_dedupe)
    return hashlib.md5(basis.encode("utf-8")).hexdigest()[:12]


def load_jsonl(file_path: Path) -> Iterable[Dict[str, Any]]:
    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def make_task_id(example: Dict[str, Any]) -> str:
    basis = "\n".join([
        example.get("domain", ""),
        example.get("goal", ""),
        "|".join(example.get("gold_path", [])),
    ])
    return "T_" + hashlib.md5(basis.encode("utf-8")).hexdigest()[:12]


def compress_consecutive_repeats(path: List[str]) -> List[str]:
    compressed: List[str] = []
    for state_id in path:
        if not compressed or compressed[-1] != state_id:
            compressed.append(state_id)
    return compressed


def state_entry(state_id: str, nodes: Dict[str, Any]) -> Dict[str, Any]:
    node = nodes.get(state_id, {})
    return {
        "state_id": state_id,
        "screenshot": node.get("screenshot_path"),
        "url": node.get("url", ""),
        "obs": node.get("obs_snippet", ""),
        "obs_visible": node.get("obs_visible_snippet", ""),
    }


def edge_actions_by_pair(edges: List[Dict[str, Any]]) -> Dict[Tuple[str, str], List[str]]:
    by_pair: Dict[Tuple[str, str], List[str]] = {}
    for edge in edges:
        key = (edge.get("from"), edge.get("to"))
        actions = edge.get("all_actions") or [edge.get("action", "")]
        by_pair[key] = [action for action in actions if action]
    return by_pair


def first_action_for_edge(edges_by_pair: Dict[Tuple[str, str], List[str]], from_state: str, to_state: str) -> str:
    actions = edges_by_pair.get((from_state, to_state), [])
    return actions[0] if actions else ""


def build_adjacency(edges: List[Dict[str, Any]]) -> Dict[str, Set[str]]:
    adjacency: Dict[str, Set[str]] = defaultdict(set)
    for edge in edges:
        from_state = edge.get("from")
        to_state = edge.get("to")
        if from_state and to_state:
            adjacency[from_state].add(to_state)
    return adjacency


def shortest_path_length(start: str, target: str, adjacency: Dict[str, Set[str]]) -> Optional[int]:
    if start == target:
        return 0
    visited = {start}
    queue = deque([(start, 0)])
    while queue:
        state_id, dist = queue.popleft()
        for next_state in adjacency.get(state_id, set()):
            if next_state == target:
                return dist + 1
            if next_state not in visited:
                visited.add(next_state)
                queue.append((next_state, dist + 1))
    return None


def classify_negative(
    to_state: str,
    gold_next: str,
    successful_states: Set[str],
    goal_terminal: str,
    gold_remaining: int,
    adjacency: Dict[str, Set[str]],
) -> Tuple[str, str, Optional[int]]:
    if to_state == gold_next:
        return "gold", "gold next state", None
    if to_state not in successful_states:
        return "easy_negative", "next state is not on the compressed gold path", None

    detour_len = shortest_path_length(to_state, goal_terminal, adjacency)
    if detour_len is not None and detour_len > gold_remaining:
        return "detour_negative", "next state can still reach the goal but is longer than gold", detour_len
    return "hard_negative", "next state is on the gold path but not the correct next state", detour_len


class DomainIndex:
    def __init__(self, safe_noise_dedupe: bool = False) -> None:
        self.safe_noise_dedupe = safe_noise_dedupe
        self.transitions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.seen: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
        self.states: List[Dict[str, Any]] = []
        self.seen_states: Set[str] = set()

    def register(self, example: Dict[str, Any]) -> None:
        nodes = example.get("nodes", {})
        for state_id, node in nodes.items():
            if not state_id or state_id in self.seen_states:
                continue
            self.seen_states.add(state_id)
            self.states.append({
                "action": None,
                "next_state": state_id,
                "next_screenshot": node.get("screenshot_path"),
                "next_url": node.get("url", ""),
                "next_obs": node.get("obs_snippet", ""),
                "next_obs_visible": node.get("obs_visible_snippet", ""),
                "next_dedupe_key": state_dedupe_key(state_id, nodes, self.safe_noise_dedupe),
            })

        for edge in example.get("edges", []):
            from_state = edge.get("from")
            to_state = edge.get("to")
            if not from_state or not to_state:
                continue
            next_node = nodes.get(to_state, {})
            for action in edge.get("all_actions") or [edge.get("action", "")]:
                if not action:
                    continue
                pair = (action, to_state)
                if pair in self.seen[from_state]:
                    continue
                self.seen[from_state].add(pair)
                self.transitions[from_state].append({
                    "action": action,
                    "next_state": to_state,
                    "next_screenshot": next_node.get("screenshot_path"),
                    "next_url": next_node.get("url", ""),
                    "next_obs": next_node.get("obs_snippet", ""),
                    "next_obs_visible": next_node.get("obs_visible_snippet", ""),
                    "next_dedupe_key": state_dedupe_key(to_state, nodes, self.safe_noise_dedupe),
                })

    def sample_soft_negative_states(
        self,
        state_id: str,
        gold_next: str,
        exclude_states: Set[str],
        exclude_state_keys: Set[str],
        gold_dedupe_key: str,
        current_dedupe_key: str,
        max_count: int,
    ) -> List[Dict[str, Any]]:
        sampled: List[Dict[str, Any]] = []
        for state in self.states:
            to_state = state.get("next_state")
            if not to_state:
                continue
            state_key = state.get("next_dedupe_key") or to_state
            if to_state == gold_next or to_state == state_id:
                continue
            if state_key == gold_dedupe_key or state_key == current_dedupe_key:
                continue
            if to_state in exclude_states or state_key in exclude_state_keys:
                continue
            if not state.get("next_screenshot"):
                continue
            sampled.append(state)
            exclude_states.add(to_state)
            exclude_state_keys.add(state_key)
            if len(sampled) >= max_count:
                return sampled
        return sampled

def build_domain_indices(input_dir: Path, safe_noise_dedupe: bool = False) -> Dict[str, DomainIndex]:
    indices: Dict[str, DomainIndex] = {}
    for jsonl_file in sorted(input_dir.glob("*.jsonl")):
        for example in load_jsonl(jsonl_file):
            domain = example.get("domain", "unknown")
            if domain not in indices:
                indices[domain] = DomainIndex(safe_noise_dedupe=safe_noise_dedupe)
            indices[domain].register(example)
    return indices


def history_for_step(
    compressed_gold_path: List[str],
    edges_by_pair: Dict[Tuple[str, str], List[str]],
    nodes: Dict[str, Any],
    step_index: int,
) -> List[Dict[str, Any]]:
    history: List[Dict[str, Any]] = []
    for idx, state_id in enumerate(compressed_gold_path[: step_index + 1]):
        entry = state_entry(state_id, nodes)
        entry["action_from_prev"] = (
            None if idx == 0
            else first_action_for_edge(edges_by_pair, compressed_gold_path[idx - 1], state_id)
        )
        entry["action_to_next"] = (
            first_action_for_edge(edges_by_pair, state_id, compressed_gold_path[idx + 1])
            if idx < step_index
            else None
        )
        history.append(entry)
    return history


def candidate_from_transition(
    transition: Dict[str, Any],
    label: str,
    negative_type: Optional[str] = None,
    reason: str = "",
    detour_length: Optional[int] = None,
    negative_source: Optional[str] = None,
    soft_negative: bool = False,
) -> Dict[str, Any]:
    candidate = {
        "label": label,
        "action": transition.get("action"),
        "next_state": transition.get("next_state"),
        "next_screenshot": transition.get("next_screenshot"),
        "next_url": transition.get("next_url", ""),
        "next_obs": transition.get("next_obs", ""),
        "next_obs_visible": transition.get("next_obs_visible", ""),
    }
    if label == "negative":
        candidate.update({
            "negative_type": negative_type,
            "negative_source": negative_source,
            "reason": reason,
            "detour_length": detour_length,
        })
        if soft_negative:
            candidate["soft_negative"] = True
    return candidate


def convert_example(
    example: Dict[str, Any],
    source_file: Path,
    domain_index: DomainIndex,
    min_negatives_per_step: int = DEFAULT_MIN_NEGATIVES_PER_STEP,
    max_negatives_per_step: Optional[int] = DEFAULT_MAX_NEGATIVES_PER_STEP,
    safe_noise_dedupe: bool = False,
    negative_type_order: Optional[Dict[str, int]] = None,
    require_non_soft_negative: bool = False,
    allow_duplicate_fill: bool = True,
) -> List[Dict[str, Any]]:
    compressed_gold_path = compress_consecutive_repeats(example.get("gold_path", []))
    if len(compressed_gold_path) < 2:
        return []

    nodes = example.get("nodes", {})
    edges = example.get("edges", [])
    edges_by_pair = edge_actions_by_pair(edges)
    adjacency = build_adjacency(edges)
    successful_states = set(compressed_gold_path)
    goal_terminal = compressed_gold_path[-1]
    task_id = make_task_id(example)
    samples: List[Dict[str, Any]] = []

    for step_index in range(len(compressed_gold_path) - 1):
        state_id = compressed_gold_path[step_index]
        gold_next = compressed_gold_path[step_index + 1]
        gold_action = first_action_for_edge(edges_by_pair, state_id, gold_next)
        gold_next_entry = state_entry(gold_next, nodes)
        candidates = [candidate_from_transition({
            "action": gold_action,
            "next_state": gold_next,
            "next_screenshot": gold_next_entry["screenshot"],
            "next_url": gold_next_entry["url"],
            "next_obs": gold_next_entry["obs"],
            "next_obs_visible": gold_next_entry.get("obs_visible", ""),
        }, "gold")]

        current_dedupe_key = state_dedupe_key(state_id, nodes, safe_noise_dedupe)
        gold_dedupe_key = state_dedupe_key(gold_next, nodes, safe_noise_dedupe)
        seen_negative_pairs: Set[Tuple[str, str]] = set()
        seen_negative_states: Set[str] = set()
        seen_negative_state_keys: Set[str] = set()
        local_pairs = {
            (action, edge.get("to"))
            for edge in edges
            if edge.get("from") == state_id
            for action in (edge.get("all_actions") or [edge.get("action", "")])
            if action and edge.get("to")
        }
        gold_remaining = len(compressed_gold_path) - step_index - 1

        type_order = negative_type_order or parse_negative_type_priority(",".join(DEFAULT_NEGATIVE_TYPE_PRIORITY))
        source_order = {"within_task": 0, "cross_task": 1}
        same_state_candidates: List[Tuple[int, int, int, str, Dict[str, Any]]] = []
        for transition_index, transition in enumerate(domain_index.transitions.get(state_id, [])):
            action = transition.get("action", "")
            to_state = transition.get("next_state")
            pair = (action, to_state)
            if not action or not to_state:
                continue
            state_key = transition.get("next_dedupe_key") or state_dedupe_key(to_state, nodes, safe_noise_dedupe)
            if to_state == gold_next or to_state == state_id:
                continue
            if state_key == gold_dedupe_key or state_key == current_dedupe_key:
                continue
            if is_true_noop(action):
                continue
            if pair in seen_negative_pairs:
                continue
            seen_negative_pairs.add(pair)

            negative_type, reason, detour_length = classify_negative(
                to_state=to_state,
                gold_next=gold_next,
                successful_states=successful_states,
                goal_terminal=goal_terminal,
                gold_remaining=gold_remaining,
                adjacency=adjacency,
            )
            negative_source = "within_task" if pair in local_pairs else "cross_task"
            same_state_candidates.append((
                type_order.get(negative_type, 9),
                source_order.get(negative_source, 9),
                transition_index,
                state_key,
                candidate_from_transition(
                    transition,
                    "negative",
                    negative_type=negative_type,
                    negative_source=negative_source,
                    reason=reason,
                    detour_length=detour_length,
                ),
            ))

        same_state_candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        for _, _, _, state_key, candidate in same_state_candidates:
            next_state = candidate.get("next_state")
            if state_key in seen_negative_state_keys or next_state in seen_negative_states:
                continue
            candidates.append(candidate)
            seen_negative_state_keys.add(state_key)
            if next_state:
                seen_negative_states.add(next_state)
            if max_negatives_per_step is not None and len(candidates) - 1 >= max_negatives_per_step:
                break

        negative_count = len(candidates) - 1
        fallback_budget = min_negatives_per_step - negative_count
        if fallback_budget > 0:
            if max_negatives_per_step is not None:
                fallback_budget = min(fallback_budget, max_negatives_per_step - negative_count)
            if fallback_budget > 0:
                soft_transitions = domain_index.sample_soft_negative_states(
                    state_id=state_id,
                    gold_next=gold_next,
                    exclude_states=seen_negative_states,
                    exclude_state_keys=seen_negative_state_keys,
                    gold_dedupe_key=gold_dedupe_key,
                    current_dedupe_key=current_dedupe_key,
                    max_count=fallback_budget,
                )
                for transition in soft_transitions:
                    to_state = transition.get("next_state")
                    if not to_state:
                        continue
                    state_negative_type, state_reason, detour_length = classify_negative(
                        to_state=to_state,
                        gold_next=gold_next,
                        successful_states=successful_states,
                        goal_terminal=goal_terminal,
                        gold_remaining=gold_remaining,
                        adjacency=adjacency,
                    )
                    soft_reason = (
                        "soft sampled state; action is null because this candidate is not "
                        f"known to be executable from the current state; {state_reason}"
                    )
                    candidate = candidate_from_transition(
                        transition,
                        "negative",
                        negative_type="soft_negative",
                        negative_source="soft_sampled",
                        reason=soft_reason,
                        detour_length=detour_length,
                        soft_negative=True,
                    )
                    candidate["state_negative_type"] = state_negative_type
                    candidates.append(candidate)

        if require_non_soft_negative and not any(
            candidate.get("label") == "negative" and not candidate.get("soft_negative")
            for candidate in candidates
        ):
            continue

        duplicate_fill_count = 0
        original_negative_count = len(candidates) - 1
        while allow_duplicate_fill and len(candidates) - 1 < min_negatives_per_step and original_negative_count > 0:
            source_index = duplicate_fill_count % original_negative_count
            duplicate = dict(candidates[1 + source_index])
            duplicate["negative_source"] = "duplicate_fill"
            duplicate["duplicate_fill"] = True
            duplicate["duplicate_fill_source_index"] = source_index
            duplicate_reason = duplicate.get("reason") or ""
            duplicate["reason"] = (
                f"{duplicate_reason} duplicate fill to reach the configured negative count."
            ).strip()
            candidates.append(duplicate)
            duplicate_fill_count += 1

        if max_negatives_per_step is not None and len(candidates) - 1 > max_negatives_per_step:
            candidates = [candidates[0], *candidates[1 : max_negatives_per_step + 1]]

        if len(candidates) - 1 < min_negatives_per_step:
            continue

        history = history_for_step(compressed_gold_path, edges_by_pair, nodes, step_index)
        negatives = [candidate for candidate in candidates if candidate.get("label") == "negative"]
        samples.append({
            "task_id": task_id,
            "goal": example.get("goal", ""),
            "domain": example.get("domain", "unknown"),
            "step_index": step_index,
            "raw_step_index": step_index,
            "source_file": source_file.name,
            "history": history,
            "current_state": dict(history[-1]),
            "candidates": candidates,
            "num_candidates": len(candidates),
            "num_negatives": len(negatives),
            "num_soft_negatives": sum(1 for candidate in negatives if candidate.get("soft_negative")),
            "num_duplicate_fill_negatives": sum(1 for candidate in negatives if candidate.get("duplicate_fill")),
        })

    return samples

def pairwise_samples_from_grouped_sample(sample: Dict[str, Any]) -> List[Dict[str, Any]]:
    candidates = sample.get("candidates", [])
    gold = next((candidate for candidate in candidates if candidate.get("label") == "gold"), None)
    negatives = [candidate for candidate in candidates if candidate.get("label") == "negative"]
    if gold is None:
        return []

    source_sample_id = f"{sample.get('task_id', 'unknown')}:step_{sample.get('step_index', 0)}"
    pairwise_samples: List[Dict[str, Any]] = []
    for negative_index, negative in enumerate(negatives):
        pairwise_samples.append({
            "pair_id": f"{source_sample_id}:negative_{negative_index}",
            "source_sample_id": source_sample_id,
            "task_id": sample.get("task_id"),
            "goal": sample.get("goal", ""),
            "domain": sample.get("domain", "unknown"),
            "step_index": sample.get("step_index"),
            "raw_step_index": sample.get("raw_step_index"),
            "source_file": sample.get("source_file"),
            "history": sample.get("history", []),
            "current_state": sample.get("current_state", {}),
            "candidates": {
                "gold": gold,
                "negative": negative,
            },
        })
    return pairwise_samples


def process_all_jsonl_files(
    input_dir: str,
    output_file: str,
    min_negatives_per_step: int = DEFAULT_MIN_NEGATIVES_PER_STEP,
    max_negatives_per_step: Optional[int] = DEFAULT_MAX_NEGATIVES_PER_STEP,
    pairwise_output_file: Optional[str] = None,
    safe_noise_dedupe: bool = False,
    negative_type_order: Optional[Dict[str, int]] = None,
    require_non_soft_negative: bool = False,
    allow_duplicate_fill: bool = True,
) -> Dict[str, Any]:
    input_path = Path(input_dir)
    jsonl_files = sorted(input_path.glob("*.jsonl"))
    print(f"Found {len(jsonl_files)} preference-tree JSONL files in {input_dir}")
    print("Building domain transition indices...")
    domain_indices = build_domain_indices(input_path, safe_noise_dedupe=safe_noise_dedupe)

    exact_negatives_per_step = (
        min_negatives_per_step
        if max_negatives_per_step == min_negatives_per_step
        else None
    )
    stats = {
        "total_trajectories": 0,
        "total_tasks": 0,
        "total_grouped_samples": 0,
        "total_grouped_steps": 0,
        "total_candidates": 0,
        "total_negatives": 0,
        "target_negatives_per_sample": exact_negatives_per_step,
        "min_negatives_per_step": min_negatives_per_step,
        "max_negatives_per_step": 0,
        "configured_max_negatives_per_step": max_negatives_per_step,
        "samples_below_min_negatives": 0,
        "samples_not_exact_negatives": 0,
        "soft_sampled_negatives": 0,
        "duplicate_fill_negatives": 0,
        "sampled_negatives": 0,
        "total_pairwise_samples": 0,
        "pairwise_output_file": pairwise_output_file,
        "safe_noise_dedupe": safe_noise_dedupe,
        "dedupe_normalization_version": dedupe_normalization_version(safe_noise_dedupe),
        "negative_type_priority": sorted(
            (negative_type_order or parse_negative_type_priority(",".join(DEFAULT_NEGATIVE_TYPE_PRIORITY))).items(),
            key=lambda item: item[1],
        ),
        "require_non_soft_negative": require_non_soft_negative,
        "allow_duplicate_fill": allow_duplicate_fill,
        "domains": {},
    }

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    pairwise_handle = None
    try:
        if pairwise_output_file:
            Path(pairwise_output_file).parent.mkdir(parents=True, exist_ok=True)
            pairwise_handle = open(pairwise_output_file, "w", encoding="utf-8")

        with open(output_file, "w", encoding="utf-8") as fout:
            for jsonl_file in jsonl_files:
                print(f"\nProcessing {jsonl_file.name}...")
                file_samples = 0
                file_trajectories = 0
                for example in load_jsonl(jsonl_file):
                    domain = example.get("domain", "unknown")
                    grouped_samples = convert_example(
                        example,
                        jsonl_file,
                        domain_indices[domain],
                        min_negatives_per_step=min_negatives_per_step,
                        max_negatives_per_step=max_negatives_per_step,
                        safe_noise_dedupe=safe_noise_dedupe,
                        negative_type_order=negative_type_order,
                        require_non_soft_negative=require_non_soft_negative,
                        allow_duplicate_fill=allow_duplicate_fill,
                    )
                    if not grouped_samples:
                        continue
                    file_trajectories += 1
                    stats["total_trajectories"] += 1
                    stats["total_tasks"] += 1
                    stats["domains"][domain] = stats["domains"].get(domain, 0) + 1

                    for sample in grouped_samples:
                        fout.write(json.dumps(sample) + "\n")
                        stats["total_grouped_samples"] += 1
                        stats["total_grouped_steps"] += 1
                        stats["total_candidates"] += sample["num_candidates"]
                        stats["total_negatives"] += sample["num_negatives"]
                        if sample["num_negatives"] < min_negatives_per_step:
                            stats["samples_below_min_negatives"] += 1
                        if exact_negatives_per_step is not None and sample["num_negatives"] != exact_negatives_per_step:
                            stats["samples_not_exact_negatives"] += 1
                        soft_count = sample.get("num_soft_negatives", 0)
                        duplicate_count = sample.get("num_duplicate_fill_negatives", 0)
                        stats["soft_sampled_negatives"] += soft_count
                        stats["duplicate_fill_negatives"] += duplicate_count
                        stats["sampled_negatives"] += soft_count
                        stats["max_negatives_per_step"] = max(
                            stats["max_negatives_per_step"],
                            sample["num_negatives"],
                        )
                        if pairwise_handle is not None:
                            pairwise_samples = pairwise_samples_from_grouped_sample(sample)
                            for pairwise_sample in pairwise_samples:
                                pairwise_handle.write(json.dumps(pairwise_sample) + "\n")
                            stats["total_pairwise_samples"] += len(pairwise_samples)
                        file_samples += 1
                print(f"  Wrote {file_samples} grouped samples from {file_trajectories} trajectories")
    finally:
        if pairwise_handle is not None:
            pairwise_handle.close()

    stats_file = str(Path(output_file).parent / "grouped_conversion_stats.json")
    with open(stats_file, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"\nSaved grouped stats to {stats_file}")
    if pairwise_output_file:
        print(f"Saved pairwise-expanded samples to {pairwise_output_file}")
    return stats

def main() -> None:
    parser = argparse.ArgumentParser(description="Convert preference trees to grouped per-step training samples.")
    parser.add_argument("--input_dir", default=DEFAULT_PREFERENCE_TREES_DIR)
    parser.add_argument("--output_dir", default=DEFAULT_GROUPED_GRAPH_FORMAT_DIR)
    parser.add_argument("--output_file", default=DEFAULT_GROUPED_GRAPH_DATASET_PATH)
    parser.add_argument(
        "--negatives_per_step",
        type=int,
        default=None,
        help="Exact negatives per sample. When set, overrides min/max; default is 4.",
    )
    parser.add_argument(
        "--min_negatives_per_step",
        type=int,
        default=DEFAULT_MIN_NEGATIVES_PER_STEP,
        help="Minimum negatives per sample; soft negatives fill below this value.",
    )
    parser.add_argument(
        "--max_negatives_per_step",
        type=int,
        default=DEFAULT_MAX_NEGATIVES_PER_STEP,
        help="Maximum negatives per sample. Use 0 or a negative value for no cap.",
    )
    parser.add_argument(
        "--pairwise_output_file",
        default=None,
        help="Optional pairwise-expanded JSONL output path. Defaults next to the grouped output.",
    )
    parser.add_argument(
        "--no_pairwise_output",
        action="store_true",
        help="Disable writing the pairwise-expanded JSONL file.",
    )
    parser.add_argument(
        "--safe_noise_dedupe",
        action="store_true",
        help=(
            "Use extra state-dedupe normalization for known non-semantic noise: "
            "GitLab tooltip ids, loading busy flags, and volatile shopping URL tokens."
        ),
    )
    parser.add_argument(
        "--negative_type_priority",
        default=",".join(DEFAULT_NEGATIVE_TYPE_PRIORITY),
        help=(
            "Comma-separated priority for action-grounded negative types. "
            "Example: detour_negative,hard_negative,easy_negative."
        ),
    )
    parser.add_argument(
        "--require_non_soft_negative",
        action="store_true",
        help="Discard samples whose kept negatives would all be soft sampled states.",
    )
    parser.add_argument(
        "--no_duplicate_fill",
        action="store_true",
        help="Do not duplicate existing negatives to satisfy the requested negative count.",
    )
    args = parser.parse_args()

    negative_type_order = parse_negative_type_priority(args.negative_type_priority)

    if args.negatives_per_step is not None:
        if args.negatives_per_step < 0:
            raise ValueError("--negatives_per_step must be non-negative")
        min_negatives_per_step = args.negatives_per_step
        max_negatives_per_step = args.negatives_per_step
    else:
        min_negatives_per_step = max(args.min_negatives_per_step, 0)
        max_negatives_per_step = args.max_negatives_per_step if args.max_negatives_per_step > 0 else None
        if max_negatives_per_step is not None and max_negatives_per_step < min_negatives_per_step:
            raise ValueError("--max_negatives_per_step must be >= --min_negatives_per_step")

    output_file = args.output_file
    default_parent = Path(DEFAULT_GROUPED_GRAPH_DATASET_PATH).parent
    if args.output_dir and Path(output_file).parent == default_parent:
        output_file = str(Path(args.output_dir) / Path(output_file).name)

    pairwise_output_file = None
    if not args.no_pairwise_output:
        pairwise_output_file = args.pairwise_output_file or str(
            Path(output_file).with_name(DEFAULT_PAIRWISE_GROUPED_GRAPH_DATASET_NAME)
        )

    stats = process_all_jsonl_files(
        args.input_dir,
        output_file,
        min_negatives_per_step=min_negatives_per_step,
        max_negatives_per_step=max_negatives_per_step,
        pairwise_output_file=pairwise_output_file,
        safe_noise_dedupe=args.safe_noise_dedupe,
        negative_type_order=negative_type_order,
        require_non_soft_negative=args.require_non_soft_negative,
        allow_duplicate_fill=not args.no_duplicate_fill,
    )
    print("\nGrouped dataset summary:")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
