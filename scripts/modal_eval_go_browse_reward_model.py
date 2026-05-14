#!/usr/bin/env python3
"""Modal entrypoint for Go-Browse reward-model offline validation."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal


APP_NAME = "go-browse-rm-eval"
GPU = os.environ.get("MODAL_GPU", "A100-80GB")
OPENAI_SECRET_NAME = os.environ.get("OPENAI_SECRET_NAME", "")
HF_SECRET_NAME = os.environ.get("HF_SECRET_NAME", "")

DATA_VOLUME_NAME = os.environ.get("GO_BROWSE_MODAL_DATA_VOLUME", "go-browse-wa-raw-text")
CHECKPOINT_VOLUME_NAME = os.environ.get("GO_BROWSE_RM_CHECKPOINT_VOLUME", "go-browse-rm-checkpoints")
HF_CACHE_VOLUME_NAME = os.environ.get("GO_BROWSE_HF_CACHE_VOLUME", "go-browse-hf-cache")

DATA_MOUNT = "/mnt/go-browse-wa-raw-text"
CHECKPOINT_MOUNT = "/scratch/current/shang/checkpoints"
HF_CACHE_MOUNT = "/mnt/hf-cache"

TRAINER_REMOTE_PATH = "/root/VLAWebAgents/scripts/train_go_browse_listwise_rm.py"
EVAL_REMOTE_PATH = "/root/VLAWebAgents/scripts/eval_go_browse_reward_model.py"
LOCAL_TRAINER_PATH = Path(__file__).parent / "train_go_browse_listwise_rm.py"
LOCAL_EVAL_PATH = Path(__file__).parent / "eval_go_browse_reward_model.py"

DEFAULT_SPLIT_DIR = (
    f"{DATA_MOUNT}/2026_04/shang/go-browse-wa-raw/"
    "grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/"
    "splits/task_80_20_seed42"
)
DEFAULT_EVAL_PATH = f"{DEFAULT_SPLIT_DIR}/val.jsonl"
DEFAULT_CHECKPOINT_DIR = f"{CHECKPOINT_MOUNT}/qwen3-1.7b-action-rm-neg4-no-url"
DEFAULT_OUTPUT_DIR = f"{DEFAULT_CHECKPOINT_DIR}/offline_eval"


app = modal.App(APP_NAME)

data_volume = modal.Volume.from_name(DATA_VOLUME_NAME)
checkpoint_volume = modal.Volume.from_name(CHECKPOINT_VOLUME_NAME, create_if_missing=True)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)

secrets: list[modal.Secret] = []
if OPENAI_SECRET_NAME:
    secrets.append(modal.Secret.from_name(OPENAI_SECRET_NAME))
if HF_SECRET_NAME:
    secrets.append(modal.Secret.from_name(HF_SECRET_NAME))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch>=2.6.0",
        "transformers>=4.51.0,<5.0.0",
        "accelerate>=1.4.0",
        "peft>=0.10.0",
        "numpy>=2,<2.3.0",
        "openai>=1.99.0",
        "safetensors>=0.4.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "wandb==0.18.3",
        "hf-transfer>=0.1.8",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_MOUNT,
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_file(LOCAL_TRAINER_PATH, remote_path=TRAINER_REMOTE_PATH)
    .add_local_file(LOCAL_EVAL_PATH, remote_path=EVAL_REMOTE_PATH)
)


def _add_flag(command: list[str], flag: str, value: object | None) -> None:
    if value is None:
        return
    if isinstance(value, str) and not value:
        return
    command.extend([flag, str(value)])


@app.function(
    image=image,
    gpu=GPU,
    timeout=60 * 60 * 6,
    volumes={
        DATA_MOUNT: data_volume,
        CHECKPOINT_MOUNT: checkpoint_volume,
        HF_CACHE_MOUNT: hf_cache_volume,
    },
    secrets=secrets,
)
def eval_reward_model(
    eval_path: str = DEFAULT_EVAL_PATH,
    checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    model_name: str = "Qwen/Qwen3-1.7B",
    reward_input_mode: str = "action",
    future_text_cache_dir: str = "",
    include_url: bool = False,
    axtree_field: str = "obs",
    max_current_obs_chars: int = 4000,
    max_next_obs_chars: int = 0,
    max_future_text_chars: int = 1200,
    max_length: int = 4096,
    limit_eval_samples: int = 0,
    per_device_eval_batch_size: int = 1,
    gpt_judge: bool = False,
    gpt_judge_model: str = "gpt-5-mini",
    gpt_judge_limit: int = 100,
    gpt_max_obs_chars: int = 3000,
    attn_impl: str = "sdpa",
    precision: str = "bf16",
    seed: int = 42,
    wandb_project: str = "",
    wandb_run_id: str = "",
    wandb_run_name: str = "",
    wandb_group: str = "",
    wandb_entity: str = "",
    wandb_tags: str = "",
    wandb_mode: str = "online",
) -> dict[str, object]:
    command = [
        sys.executable,
        EVAL_REMOTE_PATH,
        "--eval_path",
        eval_path,
        "--checkpoint_dir",
        checkpoint_dir,
        "--output_dir",
        output_dir,
        "--model_name",
        model_name,
        "--reward_input_mode",
        reward_input_mode,
        "--axtree_field",
        axtree_field,
        "--max_current_obs_chars",
        str(max_current_obs_chars),
        "--max_next_obs_chars",
        str(max_next_obs_chars),
        "--max_future_text_chars",
        str(max_future_text_chars),
        "--max_length",
        str(max_length),
        "--per_device_eval_batch_size",
        str(per_device_eval_batch_size),
        "--gpt_judge_model",
        gpt_judge_model,
        "--gpt_judge_limit",
        str(gpt_judge_limit),
        "--gpt_max_obs_chars",
        str(gpt_max_obs_chars),
        "--attn_impl",
        attn_impl,
        "--precision",
        precision,
        "--seed",
        str(seed),
    ]
    command.append("--include_url" if include_url else "--no-include_url")
    command.append("--gpt_judge" if gpt_judge else "--no-gpt_judge")
    if future_text_cache_dir:
        _add_flag(command, "--future_text_cache_dir", future_text_cache_dir)
    if wandb_project:
        _add_flag(command, "--wandb_project", wandb_project)
    if wandb_run_id:
        _add_flag(command, "--wandb_run_id", wandb_run_id)
    if wandb_run_name:
        _add_flag(command, "--wandb_run_name", wandb_run_name)
    if wandb_group:
        _add_flag(command, "--wandb_group", wandb_group)
    if wandb_entity:
        _add_flag(command, "--wandb_entity", wandb_entity)
    if wandb_tags:
        _add_flag(command, "--wandb_tags", wandb_tags)
    _add_flag(command, "--wandb_mode", wandb_mode)
    if limit_eval_samples > 0:
        _add_flag(command, "--limit_eval_samples", limit_eval_samples)

    print("[modal] gpu=", GPU)
    print("[modal] command=", " ".join(shlex.quote(part) for part in command))
    subprocess.run(command, check=True, env=os.environ.copy())
    checkpoint_volume.commit()

    metrics_path = Path(output_dir) / "metrics.json"
    metrics: dict[str, object] = {}
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "eval_path": eval_path,
        "checkpoint_dir": checkpoint_dir,
        "output_dir": output_dir,
        "metrics_path": str(metrics_path),
        "predictions_path": str(Path(output_dir) / "predictions.jsonl"),
        "metrics": metrics,
    }


@app.local_entrypoint()
def main(
    eval_path: str = DEFAULT_EVAL_PATH,
    checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    model_name: str = "Qwen/Qwen3-1.7B",
    reward_input_mode: str = "action",
    future_text_cache_dir: str = "",
    include_url: bool = False,
    axtree_field: str = "obs",
    max_current_obs_chars: int = 4000,
    max_next_obs_chars: int = 0,
    max_future_text_chars: int = 1200,
    max_length: int = 4096,
    limit_eval_samples: int = 0,
    per_device_eval_batch_size: int = 1,
    gpt_judge: bool = False,
    gpt_judge_model: str = "gpt-5-mini",
    gpt_judge_limit: int = 100,
    gpt_max_obs_chars: int = 3000,
    wandb_project: str = "",
    wandb_run_id: str = "",
    wandb_run_name: str = "",
    wandb_group: str = "",
    wandb_entity: str = "",
    wandb_tags: str = "",
    wandb_mode: str = "online",
) -> None:
    result = eval_reward_model.remote(
        eval_path=eval_path,
        checkpoint_dir=checkpoint_dir,
        output_dir=output_dir,
        model_name=model_name,
        reward_input_mode=reward_input_mode,
        future_text_cache_dir=future_text_cache_dir,
        include_url=include_url,
        axtree_field=axtree_field,
        max_current_obs_chars=max_current_obs_chars,
        max_next_obs_chars=max_next_obs_chars,
        max_future_text_chars=max_future_text_chars,
        max_length=max_length,
        limit_eval_samples=limit_eval_samples,
        per_device_eval_batch_size=per_device_eval_batch_size,
        gpt_judge=gpt_judge,
        gpt_judge_model=gpt_judge_model,
        gpt_judge_limit=gpt_judge_limit,
        gpt_max_obs_chars=gpt_max_obs_chars,
        wandb_project=wandb_project,
        wandb_run_id=wandb_run_id,
        wandb_run_name=wandb_run_name,
        wandb_group=wandb_group,
        wandb_entity=wandb_entity,
        wandb_tags=wandb_tags,
        wandb_mode=wandb_mode,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
