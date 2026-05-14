#!/usr/bin/env python3
"""Split grouped graph samples by trajectory, optionally including pairwise samples."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


DEFAULT_VAL_FRACTION = 0.2
DEFAULT_SEED = 42


def load_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_task_ids(path: Path) -> Set[str]:
    with path.open("r", encoding="utf-8") as handle:
        return {line.strip() for line in handle if line.strip()}


def write_task_ids(path: Path, task_ids: Set[str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for task_id in sorted(task_ids):
            handle.write(f"{task_id}\n")


def length_bucket(num_samples: int) -> str:
    if num_samples <= 2:
        return "1-2"
    if num_samples <= 4:
        return "3-4"
    if num_samples <= 6:
        return "5-6"
    return "7+"


def avg_negatives_bucket(avg_negatives: float) -> str:
    if avg_negatives <= 3:
        return "3"
    if avg_negatives <= 5:
        return "4-5"
    if avg_negatives <= 8:
        return "6-8"
    return "9+"


def collect_trajectory_info(grouped_dataset: Path) -> Dict[str, Dict[str, Any]]:
    trajectories: Dict[str, Dict[str, Any]] = {}
    for sample in load_jsonl(grouped_dataset):
        task_id = sample.get("task_id")
        if not task_id:
            raise ValueError("Grouped sample is missing task_id")
        info = trajectories.setdefault(
            task_id,
            {
                "task_id": task_id,
                "domain": sample.get("domain", "unknown"),
                "num_samples": 0,
                "total_negatives": 0,
            },
        )
        info["num_samples"] += 1
        info["total_negatives"] += int(sample.get("num_negatives", 0) or 0)
    for info in trajectories.values():
        info["avg_negatives"] = (
            info["total_negatives"] / info["num_samples"]
            if info["num_samples"]
            else 0.0
        )
        info["length_bucket"] = length_bucket(info["num_samples"])
        info["avg_negatives_bucket"] = avg_negatives_bucket(info["avg_negatives"])
    return trajectories


def allocate_stratified_split(
    trajectories: Dict[str, Dict[str, Any]],
    val_fraction: float,
    seed: int,
) -> Tuple[Set[str], Set[str], List[Dict[str, Any]]]:
    strata: Dict[Tuple[str, str, str], List[str]] = defaultdict(list)
    for task_id, info in trajectories.items():
        key = (
            info["domain"],
            info["length_bucket"],
            info["avg_negatives_bucket"],
        )
        strata[key].append(task_id)

    rng = random.Random(seed)
    target_val = int(math.floor(len(trajectories) * val_fraction + 0.5))
    allocations: List[Dict[str, Any]] = []
    selected_by_stratum: Dict[Tuple[str, str, str], List[str]] = {}

    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        raw = len(ids) * val_fraction
        count = int(math.floor(raw + 0.5))
        count = max(0, min(count, len(ids)))
        selected_by_stratum[key] = ids[:count]
        allocations.append({
            "stratum": list(key),
            "total_trajectories": len(ids),
            "val_trajectories_initial": count,
            "raw_val_target": raw,
        })

    current_val = sum(len(ids) for ids in selected_by_stratum.values())
    if current_val != target_val:
        if current_val < target_val:
            candidates = []
            for key in sorted(strata):
                selected = set(selected_by_stratum[key])
                remaining = [task_id for task_id in sorted(strata[key]) if task_id not in selected]
                if remaining:
                    raw = len(strata[key]) * val_fraction
                    candidates.append((raw - math.floor(raw), key, remaining))
            candidates.sort(key=lambda item: (-item[0], item[1]))
            needed = target_val - current_val
            for _, key, remaining in candidates:
                if needed <= 0:
                    break
                selected_by_stratum[key].append(remaining[0])
                needed -= 1
        else:
            candidates = []
            for key in sorted(strata):
                selected = sorted(selected_by_stratum[key])
                if selected:
                    raw = len(strata[key]) * val_fraction
                    candidates.append((raw - math.floor(raw), key, selected))
            candidates.sort(key=lambda item: (item[0], item[1]))
            extra = current_val - target_val
            for _, key, selected in candidates:
                if extra <= 0:
                    break
                selected_by_stratum[key].remove(selected[-1])
                extra -= 1

    val_ids = {task_id for ids in selected_by_stratum.values() for task_id in ids}
    train_ids = set(trajectories) - val_ids
    return train_ids, val_ids, allocations


def split_from_existing_ids(
    trajectories: Dict[str, Dict[str, Any]],
    split_dir: Path,
) -> Tuple[Set[str], Set[str]]:
    train_ids = load_task_ids(split_dir / "train_task_ids.txt")
    val_ids = load_task_ids(split_dir / "val_task_ids.txt")
    if train_ids & val_ids:
        raise ValueError("Existing train/val task ids overlap")
    expected = set(trajectories)
    provided = train_ids | val_ids
    missing = expected - provided
    extra = provided - expected
    if missing or extra:
        raise ValueError(
            f"Existing split ids do not match dataset trajectories: "
            f"missing={len(missing)}, extra={len(extra)}"
        )
    return train_ids, val_ids


def update_grouped_stats(stats: Dict[str, Any], sample: Dict[str, Any]) -> None:
    stats["samples"] += 1
    stats["task_ids"].add(sample["task_id"])
    domain = sample.get("domain", "unknown")
    stats["domain_samples"][domain] += 1
    stats["history_steps"][str(len(sample.get("history", [])))] += 1
    stats["num_candidates"][str(sample.get("num_candidates", 0))] += 1
    stats["num_negatives"][str(sample.get("num_negatives", 0))] += 1
    stats["total_negatives"] += int(sample.get("num_negatives", 0) or 0)
    for candidate in sample.get("candidates", []):
        if candidate.get("label") != "negative":
            continue
        stats["negative_source"][candidate.get("negative_source", "unknown")] += 1
        stats["negative_type"][candidate.get("negative_type", "unknown")] += 1
        if candidate.get("soft_negative"):
            stats["soft_negatives"] += 1


def new_grouped_stats() -> Dict[str, Any]:
    return {
        "samples": 0,
        "task_ids": set(),
        "domain_samples": Counter(),
        "history_steps": Counter(),
        "num_candidates": Counter(),
        "num_negatives": Counter(),
        "negative_source": Counter(),
        "negative_type": Counter(),
        "total_negatives": 0,
        "soft_negatives": 0,
    }


def finalize_grouped_stats(name: str, stats: Dict[str, Any], trajectories: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    task_ids = stats.pop("task_ids")
    domain_trajectories = Counter(trajectories[task_id]["domain"] for task_id in task_ids)
    samples = stats["samples"]
    return {
        "split": name,
        "trajectories": len(task_ids),
        "samples": samples,
        "domain_trajectories": dict(sorted(domain_trajectories.items())),
        "domain_samples": dict(sorted(stats["domain_samples"].items())),
        "history_steps": dict(sorted(stats["history_steps"].items(), key=lambda item: int(item[0]))),
        "num_candidates": dict(sorted(stats["num_candidates"].items(), key=lambda item: int(item[0]))),
        "num_negatives": dict(sorted(stats["num_negatives"].items(), key=lambda item: int(item[0]))),
        "negative_source": dict(sorted(stats["negative_source"].items())),
        "negative_type": dict(sorted(stats["negative_type"].items())),
        "soft_negatives": stats["soft_negatives"],
        "avg_samples_per_trajectory": round(samples / len(task_ids), 6) if task_ids else 0,
        "avg_negatives_per_sample": round(stats["total_negatives"] / samples, 6) if samples else 0,
    }


def write_grouped_splits(
    grouped_dataset: Path,
    output_dir: Path,
    train_ids: Set[str],
    val_ids: Set[str],
    trajectories: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    train_path = output_dir / "train.jsonl"
    val_path = output_dir / "val.jsonl"
    stats = {
        "train": new_grouped_stats(),
        "val": new_grouped_stats(),
    }
    with train_path.open("w", encoding="utf-8") as train_handle, val_path.open("w", encoding="utf-8") as val_handle:
        for sample in load_jsonl(grouped_dataset):
            task_id = sample.get("task_id")
            if task_id in train_ids:
                train_handle.write(json.dumps(sample) + "\n")
                update_grouped_stats(stats["train"], sample)
            elif task_id in val_ids:
                val_handle.write(json.dumps(sample) + "\n")
                update_grouped_stats(stats["val"], sample)
            else:
                raise ValueError(f"Sample has unsplit task_id: {task_id}")

    return {
        "train": finalize_grouped_stats("train", stats["train"], trajectories),
        "val": finalize_grouped_stats("val", stats["val"], trajectories),
    }


def write_pairwise_splits(
    pairwise_dataset: Path,
    output_dir: Path,
    train_ids: Set[str],
    val_ids: Set[str],
) -> Dict[str, Any]:
    train_path = output_dir / "train_pairwise.jsonl"
    val_path = output_dir / "val_pairwise.jsonl"
    stats = {
        "train": {"samples": 0, "task_ids": set()},
        "val": {"samples": 0, "task_ids": set()},
    }
    with train_path.open("w", encoding="utf-8") as train_handle, val_path.open("w", encoding="utf-8") as val_handle:
        for sample in load_jsonl(pairwise_dataset):
            task_id = sample.get("task_id")
            if task_id in train_ids:
                train_handle.write(json.dumps(sample) + "\n")
                stats["train"]["samples"] += 1
                stats["train"]["task_ids"].add(task_id)
            elif task_id in val_ids:
                val_handle.write(json.dumps(sample) + "\n")
                stats["val"]["samples"] += 1
                stats["val"]["task_ids"].add(task_id)
            else:
                raise ValueError(f"Pairwise sample has unsplit task_id: {task_id}")
    return {
        split: {
            "samples": values["samples"],
            "trajectories": len(values["task_ids"]),
        }
        for split, values in stats.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grouped_dataset", type=Path, required=True)
    parser.add_argument("--pairwise_dataset", type=Path, default=None)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--reuse_task_ids_from", type=Path, default=None)
    parser.add_argument("--val_fraction", type=float, default=DEFAULT_VAL_FRACTION)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 < args.val_fraction < 1:
        raise ValueError("--val_fraction must be between 0 and 1")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    trajectories = collect_trajectory_info(args.grouped_dataset)
    if args.reuse_task_ids_from:
        train_ids, val_ids = split_from_existing_ids(trajectories, args.reuse_task_ids_from)
        allocations: List[Dict[str, Any]] = []
        split_source = str(args.reuse_task_ids_from)
    else:
        train_ids, val_ids, allocations = allocate_stratified_split(
            trajectories,
            val_fraction=args.val_fraction,
            seed=args.seed,
        )
        split_source = "generated"

    if train_ids & val_ids:
        raise ValueError("Train/val trajectory ids overlap")

    write_task_ids(args.output_dir / "train_task_ids.txt", train_ids)
    write_task_ids(args.output_dir / "val_task_ids.txt", val_ids)
    grouped_stats = write_grouped_splits(args.grouped_dataset, args.output_dir, train_ids, val_ids, trajectories)
    pairwise_stats = None
    if args.pairwise_dataset:
        pairwise_stats = write_pairwise_splits(args.pairwise_dataset, args.output_dir, train_ids, val_ids)

    manifest = {
        "source_dataset": str(args.grouped_dataset),
        "pairwise_source_dataset": str(args.pairwise_dataset) if args.pairwise_dataset else None,
        "output_dir": str(args.output_dir),
        "split_unit": "task_id",
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "split_task_id_source": split_source,
        "stratification": ["domain", "trajectory_length_bucket", "avg_negatives_bucket"],
        "target_val_trajectories": len(val_ids),
        "train_task_ids": sorted(train_ids),
        "val_task_ids": sorted(val_ids),
        "stratum_allocations": allocations,
    }
    stats = {
        "source_dataset": str(args.grouped_dataset),
        "pairwise_source_dataset": str(args.pairwise_dataset) if args.pairwise_dataset else None,
        "output_dir": str(args.output_dir),
        "split_unit": "task_id",
        "val_fraction": args.val_fraction,
        "seed": args.seed,
        "split_task_id_source": split_source,
        "files": {
            "train": str(args.output_dir / "train.jsonl"),
            "val": str(args.output_dir / "val.jsonl"),
            "train_pairwise": str(args.output_dir / "train_pairwise.jsonl") if args.pairwise_dataset else None,
            "val_pairwise": str(args.output_dir / "val_pairwise.jsonl") if args.pairwise_dataset else None,
            "train_task_ids": str(args.output_dir / "train_task_ids.txt"),
            "val_task_ids": str(args.output_dir / "val_task_ids.txt"),
            "manifest": str(args.output_dir / "split_manifest.json"),
            "stats": str(args.output_dir / "split_stats.json"),
        },
        "all": {
            "trajectories": len(trajectories),
            "samples": grouped_stats["train"]["samples"] + grouped_stats["val"]["samples"],
        },
        "train": grouped_stats["train"],
        "val": grouped_stats["val"],
        "pairwise": pairwise_stats,
        "integrity": {
            "task_overlap": len(train_ids & val_ids),
            "grouped_sample_total_matches_source": (
                grouped_stats["train"]["samples"] + grouped_stats["val"]["samples"]
                == sum(info["num_samples"] for info in trajectories.values())
            ),
        },
    }
    (args.output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.output_dir / "split_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
