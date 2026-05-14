#!/usr/bin/env python3
"""Modal entrypoint for Go-Browse grouped/listwise reward-model training."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal


APP_NAME = "go-browse-listwise-rm"
GPU = os.environ.get("MODAL_GPU", "A100-80GB")
WANDB_SECRET_NAME = os.environ.get("WANDB_SECRET_NAME", "wandb-secret-chuyi")
HF_SECRET_NAME = os.environ.get("HF_SECRET_NAME")

DATA_VOLUME_NAME = os.environ.get("GO_BROWSE_MODAL_DATA_VOLUME", "go-browse-wa-raw-text")
CHECKPOINT_VOLUME_NAME = os.environ.get("GO_BROWSE_RM_CHECKPOINT_VOLUME", "go-browse-rm-checkpoints")
HF_CACHE_VOLUME_NAME = os.environ.get("GO_BROWSE_HF_CACHE_VOLUME", "go-browse-hf-cache")

DATA_MOUNT = "/mnt/go-browse-wa-raw-text"
CHECKPOINT_MOUNT = "/scratch/current/shang/checkpoints"
HF_CACHE_MOUNT = "/mnt/hf-cache"
TRAINER_REMOTE_PATH = "/root/VLAWebAgents/scripts/train_go_browse_listwise_rm.py"
LOCAL_TRAINER_PATH = Path(__file__).parent / "train_go_browse_listwise_rm.py"

DEFAULT_SPLIT_DIR = (
    f"{DATA_MOUNT}/2026_04/shang/go-browse-wa-raw/"
    "grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/"
    "splits/task_80_20_seed42"
)
DEFAULT_TRAIN_PATH = f"{DEFAULT_SPLIT_DIR}/train.jsonl"
DEFAULT_EVAL_PATH = f"{DEFAULT_SPLIT_DIR}/val.jsonl"
DEFAULT_LATENT_CACHE_DIR = (
    f"{DATA_MOUNT}/2026_04/shang/go-browse-wa-raw/"
    "world_model_latents/qwen3-8b-lang-rl-lora-1760steps_prompt_last"
)
DEFAULT_RUN_NAME = "qwen3-1.7b-action-rm-neg4-no-url"

app = modal.App(APP_NAME)

data_volume = modal.Volume.from_name(DATA_VOLUME_NAME)
checkpoint_volume = modal.Volume.from_name(CHECKPOINT_VOLUME_NAME, create_if_missing=True)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)

secrets = [modal.Secret.from_name(WANDB_SECRET_NAME)]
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
        "wandb==0.18.3",
        "safetensors>=0.4.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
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
)


def _safe_run_name(run_name: str) -> str:
    safe = run_name.strip().replace("/", "_").replace(" ", "_")
    return safe or DEFAULT_RUN_NAME


def _add_flag(command: list[str], flag: str, value: object | None) -> None:
    if value is None:
        return
    if isinstance(value, str) and not value:
        return
    command.extend([flag, str(value)])


@app.function(
    image=image,
    gpu=GPU,
    timeout=60 * 60 * 18,
    volumes={
        DATA_MOUNT: data_volume,
        CHECKPOINT_MOUNT: checkpoint_volume,
        HF_CACHE_MOUNT: hf_cache_volume,
    },
    secrets=secrets,
)
def train_listwise_rm(
    train_path: str = DEFAULT_TRAIN_PATH,
    eval_path: str = DEFAULT_EVAL_PATH,
    run_name: str = DEFAULT_RUN_NAME,
    output_dir: str = "",
    model_name: str = "Qwen/Qwen3-1.7B",
    report_to: str = "wandb",
    wandb_project: str = "go-browse-rm",
    wandb_group: str = "listwise-rm",
    wandb_entity: str = "chuyishang",
    wandb_tags: str = "go-browse,listwise-rm,qwen3,modal",
    wandb_mode: str = "online",
    wandb_run_id: str = "",
    num_train_epochs: float = 3.0,
    max_steps: int = -1,
    per_device_train_batch_size: int = 1,
    per_device_eval_batch_size: int = 1,
    gradient_accumulation_steps: int = 8,
    learning_rate: float = 2e-4,
    max_length: int = 8192,
    max_current_obs_chars: int = 4000,
    max_next_obs_chars: int = 4000,
    max_future_text_chars: int = 1200,
    max_soft_negatives: int = 2,
    reward_input_mode: str = "action",
    latent_cache_dir: str = "",
    future_text_cache_dir: str = "",
    loss_type: str = "listwise_ce",
    dpo_beta: float = 1.0,
    negative_type_weights: str = "",
    latent_head_hidden_size: int = 1024,
    latent_dropout: float = 0.05,
    latent_scale: float = 1.0,
    include_url: bool = False,
    axtree_field: str = "obs",
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.05,
    attn_impl: str = "sdpa",
    precision: str = "bf16",
    seed: int = 42,
    dry_run: bool = False,
    limit_train_samples: int = 0,
    limit_eval_samples: int = 0,
) -> dict[str, str | int | float | bool]:
    safe_name = _safe_run_name(run_name)
    resolved_output_dir = output_dir or f"{CHECKPOINT_MOUNT}/{safe_name}"
    wandb_run_name = safe_name

    Path(resolved_output_dir).mkdir(parents=True, exist_ok=True)
    Path(resolved_output_dir, "wandb").mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "WANDB_PROJECT": wandb_project,
            "WANDB_RUN_NAME": wandb_run_name,
            "WANDB_RUN_GROUP": wandb_group,
            "WANDB_ENTITY": wandb_entity,
            "WANDB_TAGS": wandb_tags,
            "WANDB_MODE": wandb_mode,
            "WANDB_DIR": f"{resolved_output_dir}/wandb",
            "WANDB_RESUME": "allow",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    if wandb_run_id:
        env["WANDB_RUN_ID"] = wandb_run_id

    command = [
        sys.executable,
        TRAINER_REMOTE_PATH,
        "--train_path",
        train_path,
        "--eval_path",
        eval_path,
        "--output_dir",
        resolved_output_dir,
        "--model_name",
        model_name,
        "--report_to",
        report_to,
        "--wandb_project",
        wandb_project,
        "--wandb_run_name",
        wandb_run_name,
        "--wandb_group",
        wandb_group,
        "--wandb_entity",
        wandb_entity,
        "--wandb_tags",
        wandb_tags,
        "--wandb_mode",
        wandb_mode,
        "--num_train_epochs",
        str(num_train_epochs),
        "--per_device_train_batch_size",
        str(per_device_train_batch_size),
        "--per_device_eval_batch_size",
        str(per_device_eval_batch_size),
        "--gradient_accumulation_steps",
        str(gradient_accumulation_steps),
        "--learning_rate",
        str(learning_rate),
        "--max_length",
        str(max_length),
        "--max_current_obs_chars",
        str(max_current_obs_chars),
        "--max_next_obs_chars",
        str(max_next_obs_chars),
        "--max_future_text_chars",
        str(max_future_text_chars),
        "--loss_type",
        loss_type,
        "--dpo_beta",
        str(dpo_beta),
        "--reward_input_mode",
        reward_input_mode,
        "--axtree_field",
        axtree_field,
        "--max_soft_negatives",
        str(max_soft_negatives),
        "--lora_r",
        str(lora_r),
        "--lora_alpha",
        str(lora_alpha),
        "--lora_dropout",
        str(lora_dropout),
        "--attn_impl",
        attn_impl,
        "--precision",
        precision,
        "--seed",
        str(seed),
    ]
    if latent_cache_dir:
        _add_flag(command, "--latent_cache_dir", latent_cache_dir)
    if future_text_cache_dir:
        _add_flag(command, "--future_text_cache_dir", future_text_cache_dir)
    if negative_type_weights:
        _add_flag(command, "--negative_type_weights", negative_type_weights)
    _add_flag(command, "--latent_head_hidden_size", latent_head_hidden_size)
    _add_flag(command, "--latent_dropout", latent_dropout)
    _add_flag(command, "--latent_scale", latent_scale)
    command.append("--include_url" if include_url else "--no-include_url")
    if max_steps > 0:
        _add_flag(command, "--max_steps", max_steps)
    if limit_train_samples > 0:
        _add_flag(command, "--limit_train_samples", limit_train_samples)
    if limit_eval_samples > 0:
        _add_flag(command, "--limit_eval_samples", limit_eval_samples)
    if dry_run:
        command.append("--dry_run")

    print("[modal] gpu=", GPU)
    print("[modal] output_dir=", resolved_output_dir)
    print("[modal] command=", " ".join(shlex.quote(part) for part in command))

    try:
        subprocess.run(command, check=True, env=env)
    finally:
        checkpoint_volume.commit()
        hf_cache_volume.commit()

    return {
        "run_name": safe_name,
        "output_dir": resolved_output_dir,
        "train_path": train_path,
        "eval_path": eval_path,
        "model_name": model_name,
        "dry_run": dry_run,
    }


@app.local_entrypoint()
def main(
    run_name: str = DEFAULT_RUN_NAME,
    model_name: str = "Qwen/Qwen3-1.7B",
    train_path: str = DEFAULT_TRAIN_PATH,
    eval_path: str = DEFAULT_EVAL_PATH,
    output_dir: str = "",
    report_to: str = "wandb",
    wandb_project: str = "go-browse-rm",
    wandb_group: str = "listwise-rm",
    wandb_entity: str = "chuyishang",
    wandb_tags: str = "go-browse,listwise-rm,qwen3,modal",
    wandb_mode: str = "online",
    wandb_run_id: str = "",
    num_train_epochs: float = 3.0,
    max_steps: int = -1,
    max_length: int = 8192,
    max_current_obs_chars: int = 4000,
    max_next_obs_chars: int = 4000,
    max_future_text_chars: int = 1200,
    max_soft_negatives: int = 2,
    reward_input_mode: str = "action",
    latent_cache_dir: str = "",
    future_text_cache_dir: str = "",
    loss_type: str = "listwise_ce",
    dpo_beta: float = 1.0,
    negative_type_weights: str = "",
    latent_head_hidden_size: int = 1024,
    latent_dropout: float = 0.05,
    latent_scale: float = 1.0,
    include_url: bool = False,
    axtree_field: str = "obs",
    learning_rate: float = 2e-4,
    gradient_accumulation_steps: int = 8,
    lora_r: int = 32,
    lora_alpha: int = 64,
    limit_train_samples: int = 0,
    limit_eval_samples: int = 0,
    dry_run: bool = False,
    detach: bool = False,
) -> None:
    kwargs = dict(
        train_path=train_path,
        eval_path=eval_path,
        run_name=run_name,
        output_dir=output_dir,
        model_name=model_name,
        report_to=report_to,
        wandb_project=wandb_project,
        wandb_group=wandb_group,
        wandb_entity=wandb_entity,
        wandb_tags=wandb_tags,
        wandb_mode=wandb_mode,
        wandb_run_id=wandb_run_id,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        max_length=max_length,
        max_current_obs_chars=max_current_obs_chars,
        max_next_obs_chars=max_next_obs_chars,
        max_future_text_chars=max_future_text_chars,
        max_soft_negatives=max_soft_negatives,
        reward_input_mode=reward_input_mode,
        latent_cache_dir=latent_cache_dir,
        future_text_cache_dir=future_text_cache_dir,
        loss_type=loss_type,
        dpo_beta=dpo_beta,
        negative_type_weights=negative_type_weights,
        latent_head_hidden_size=latent_head_hidden_size,
        latent_dropout=latent_dropout,
        latent_scale=latent_scale,
        include_url=include_url,
        axtree_field=axtree_field,
        learning_rate=learning_rate,
        gradient_accumulation_steps=gradient_accumulation_steps,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        limit_train_samples=limit_train_samples,
        limit_eval_samples=limit_eval_samples,
        dry_run=dry_run,
    )
    if detach:
        call = train_listwise_rm.spawn(**kwargs)
        result = {
            "function_call_id": call.object_id,
            "function_call_dashboard_url": call.get_dashboard_url(),
            "run_name": run_name,
            "output_dir": output_dir or f"{CHECKPOINT_MOUNT}/{_safe_run_name(run_name)}",
            "train_path": train_path,
            "eval_path": eval_path,
            "model_name": model_name,
            "dry_run": dry_run,
            "detach": detach,
        }
    else:
        result = train_listwise_rm.remote(**kwargs)
    print(json.dumps(result, indent=2, sort_keys=True))
