#!/usr/bin/env python3
"""Modal entrypoint for Go-Browse next-state DPO training."""

from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys

import modal


APP_NAME = "go-browse-next-state-dpo"
GPU = os.environ.get("MODAL_GPU", "A100-80GB:8")
WANDB_SECRET_NAME = os.environ.get("WANDB_SECRET_NAME", "")
HF_SECRET_NAME = os.environ.get("HF_SECRET_NAME")

DATA_VOLUME_NAME = os.environ.get("GO_BROWSE_MODAL_DATA_VOLUME", "go-browse-wa-raw-text")
CHECKPOINT_VOLUME_NAME = os.environ.get(
    "GO_BROWSE_DPO_CHECKPOINT_VOLUME",
    os.environ.get("GO_BROWSE_RM_CHECKPOINT_VOLUME", "go-browse-rm-checkpoints"),
)
HF_CACHE_VOLUME_NAME = os.environ.get("GO_BROWSE_HF_CACHE_VOLUME", "go-browse-hf-cache")

DATA_MOUNT = "/mnt/go-browse-wa-raw-text"
CHECKPOINT_MOUNT = "/scratch/current/shang/checkpoints"
HF_CACHE_MOUNT = "/mnt/hf-cache"

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER_REMOTE_PATH = "/root/VLAWebAgents/src/dpo_trainer_next_state.py"
LOCAL_TRAINER_PATH = REPO_ROOT / "src" / "dpo_trainer_next_state.py"

SFT_CHECKPOINT_NAME = "qwen3-8b-go-browse-sft-full-32768-liger/checkpoint-330"
DEFAULT_LOCAL_SFT_CHECKPOINT = REPO_ROOT / "checkpoints" / SFT_CHECKPOINT_NAME
DEFAULT_MODEL_NAME = f"{CHECKPOINT_MOUNT}/{SFT_CHECKPOINT_NAME}"

DEFAULT_SPLIT_DIR = (
    f"{DATA_MOUNT}/2026_04/shang/go-browse-wa-raw/"
    "grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/"
    "splits/task_80_20_seed42"
)
DEFAULT_TRAIN_PATH = f"{DEFAULT_SPLIT_DIR}/train_pairwise.jsonl"
DEFAULT_EVAL_PATH = f"{DEFAULT_SPLIT_DIR}/val_pairwise.jsonl"
DEFAULT_RUN_NAME = "qwen3-8b-next-state-dpo-from-sft330"

SKIP_UPLOAD_NAMES = {
    "optimizer.pt",
    "scheduler.pt",
    "training_args.bin",
    "trainer_state.json",
}
SKIP_UPLOAD_PATTERNS = ("rng_state_*.pth",)

app = modal.App(APP_NAME)

data_volume = modal.Volume.from_name(DATA_VOLUME_NAME)
checkpoint_volume = modal.Volume.from_name(CHECKPOINT_VOLUME_NAME, create_if_missing=True)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)

secrets: list[modal.Secret] = []
if WANDB_SECRET_NAME:
    secrets.append(modal.Secret.from_name(WANDB_SECRET_NAME))
if HF_SECRET_NAME:
    secrets.append(modal.Secret.from_name(HF_SECRET_NAME))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch>=2.6.0",
        "transformers>=4.51.0,<5.0.0",
        "accelerate>=1.4.0",
        "datasets>=3.0.0",
        "pyarrow>=15.0.0",
        "peft>=0.10.0",
        "trl>=1.1.0",
        "bitsandbytes>=0.43.0",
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


def _should_upload(path: Path) -> bool:
    if path.name in SKIP_UPLOAD_NAMES:
        return False
    return not any(fnmatch.fnmatch(path.name, pattern) for pattern in SKIP_UPLOAD_PATTERNS)


def upload_checkpoint_dir(local_checkpoint: Path, remote_model_name: str, force: bool) -> dict[str, int | str]:
    if not local_checkpoint.is_dir():
        raise FileNotFoundError(f"Local checkpoint does not exist: {local_checkpoint}")
    if not remote_model_name.startswith(CHECKPOINT_MOUNT + "/"):
        raise ValueError(
            f"remote_model_name must be under {CHECKPOINT_MOUNT}; got {remote_model_name}"
        )

    remote_root = PurePosixPath("/") / PurePosixPath(
        remote_model_name.removeprefix(CHECKPOINT_MOUNT + "/")
    )
    files = [p for p in local_checkpoint.rglob("*") if p.is_file() and _should_upload(p)]
    total_bytes = sum(p.stat().st_size for p in files)
    print(
        "[modal-upload] "
        f"local={local_checkpoint} remote={remote_root} files={len(files)} bytes={total_bytes}"
    )
    with checkpoint_volume.batch_upload(force=force) as batch:
        for path in files:
            rel = path.relative_to(local_checkpoint)
            batch.put_file(path, remote_root / PurePosixPath(rel.as_posix()))
    return {
        "local_checkpoint": str(local_checkpoint),
        "remote_model_name": remote_model_name,
        "files": len(files),
        "bytes": total_bytes,
    }


@app.function(
    image=image,
    gpu=GPU,
    timeout=60 * 60 * 24,
    volumes={
        DATA_MOUNT: data_volume,
        CHECKPOINT_MOUNT: checkpoint_volume,
        HF_CACHE_MOUNT: hf_cache_volume,
    },
    secrets=secrets,
)
def train_next_state_dpo(
    dataset_name: str = DEFAULT_TRAIN_PATH,
    eval_dataset_name: str = DEFAULT_EVAL_PATH,
    run_name: str = DEFAULT_RUN_NAME,
    output_dir: str = "",
    model_name: str = DEFAULT_MODEL_NAME,
    reference_model_name: str = "",
    report_to: str = "none",
    wandb_project: str = "go-browse-dpo",
    wandb_group: str = "next-state-dpo-baselines",
    wandb_tags: str = "go-browse,next-state,dpo,qwen3,8b,modal",
    wandb_mode: str = "disabled",
    attn_impl: str = "sdpa",
    precision: str = "bf16",
    grad_checkpointing: bool = True,
    num_train_epochs: float = 1.0,
    max_steps: int = -1,
    per_device_train_batch_size: int = 1,
    per_device_eval_batch_size: int = 1,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 5e-6,
    weight_decay: float = 0.0,
    warmup_ratio: float = 0.03,
    beta: float = 0.1,
    max_prompt_length: int = 8192,
    max_completion_length: int = 8192,
    max_length: int = 16384,
    history_turns: int = 4,
    state_source: str = "raw",
    state_repr: str = "full",
    max_obs_chars: int = 8000,
    max_next_obs_chars: int = 8000,
    exclude_soft_negatives: bool = False,
    logging_steps: int = 1,
    eval_strategy: str = "no",
    save_strategy: str = "epoch",
    save_total_limit: int = 2,
    seed: int = 42,
    num_processes: int = 8,
    master_port: int = 29503,
    limit_train_samples: int = 0,
    limit_eval_samples: int = 0,
    dry_run: bool = False,
) -> dict[str, str | int | float | bool]:
    safe_name = _safe_run_name(run_name)
    resolved_output_dir = output_dir or f"{CHECKPOINT_MOUNT}/{safe_name}"
    Path(resolved_output_dir).mkdir(parents=True, exist_ok=True)
    Path(resolved_output_dir, "wandb").mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env.update(
        {
            "WANDB_PROJECT": wandb_project,
            "WANDB_RUN_NAME": safe_name,
            "WANDB_RUN_GROUP": wandb_group,
            "WANDB_TAGS": wandb_tags,
            "WANDB_MODE": wandb_mode,
            "WANDB_DIR": f"{resolved_output_dir}/wandb",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )

    command = [
        "accelerate",
        "launch",
        "--num_processes",
        str(num_processes),
        "--main_process_port",
        str(master_port),
        TRAINER_REMOTE_PATH,
        "--dataset_name",
        dataset_name,
        "--eval_dataset_name",
        eval_dataset_name,
        "--model_name",
        model_name,
        "--attn_impl",
        attn_impl,
        "--precision",
        precision,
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
        "--weight_decay",
        str(weight_decay),
        "--warmup_ratio",
        str(warmup_ratio),
        "--beta",
        str(beta),
        "--max_prompt_length",
        str(max_prompt_length),
        "--max_completion_length",
        str(max_completion_length),
        "--max_length",
        str(max_length),
        "--history_turns",
        str(history_turns),
        "--state_source",
        state_source,
        "--state_repr",
        state_repr,
        "--max_obs_chars",
        str(max_obs_chars),
        "--max_next_obs_chars",
        str(max_next_obs_chars),
        "--logging_steps",
        str(logging_steps),
        "--eval_strategy",
        eval_strategy,
        "--save_strategy",
        save_strategy,
        "--output_dir",
        resolved_output_dir,
        "--report_to",
        report_to,
        "--save_safetensors",
        "--seed",
        str(seed),
    ]
    if reference_model_name:
        _add_flag(command, "--reference_model_name", reference_model_name)
    if grad_checkpointing:
        command.append("--grad_checkpointing")
    if max_steps > 0:
        _add_flag(command, "--max_steps", max_steps)
    if save_total_limit > 0:
        _add_flag(command, "--save_total_limit", save_total_limit)
    if exclude_soft_negatives:
        command.append("--exclude_soft_negatives")
    if limit_train_samples > 0:
        _add_flag(command, "--limit_train_samples", limit_train_samples)
    if limit_eval_samples > 0:
        _add_flag(command, "--limit_eval_samples", limit_eval_samples)

    print("[modal] gpu=", GPU)
    print("[modal] output_dir=", resolved_output_dir)
    print("[modal] command=", " ".join(shlex.quote(part) for part in command))

    if not dry_run:
        try:
            subprocess.run(command, check=True, env=env)
        finally:
            checkpoint_volume.commit()
            hf_cache_volume.commit()

    return {
        "run_name": safe_name,
        "output_dir": resolved_output_dir,
        "dataset_name": dataset_name,
        "eval_dataset_name": eval_dataset_name,
        "model_name": model_name,
        "reference_model_name": reference_model_name or model_name,
        "dry_run": dry_run,
        "state_source": state_source,
        "state_repr": state_repr,
    }


@app.local_entrypoint()
def main(
    run_name: str = DEFAULT_RUN_NAME,
    dataset_name: str = DEFAULT_TRAIN_PATH,
    eval_dataset_name: str = DEFAULT_EVAL_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    reference_model_name: str = "",
    output_dir: str = "",
    local_sft_checkpoint: str = str(DEFAULT_LOCAL_SFT_CHECKPOINT),
    upload_local_checkpoint: bool = True,
    force_upload: bool = False,
    report_to: str = "none",
    wandb_project: str = "go-browse-dpo",
    wandb_group: str = "next-state-dpo-baselines",
    wandb_tags: str = "go-browse,next-state,dpo,qwen3,8b,modal",
    wandb_mode: str = "disabled",
    num_train_epochs: float = 1.0,
    max_steps: int = -1,
    learning_rate: float = 5e-6,
    beta: float = 0.1,
    gradient_accumulation_steps: int = 4,
    max_prompt_length: int = 8192,
    max_completion_length: int = 8192,
    max_length: int = 16384,
    history_turns: int = 4,
    state_source: str = "raw",
    state_repr: str = "full",
    max_obs_chars: int = 8000,
    max_next_obs_chars: int = 8000,
    exclude_soft_negatives: bool = False,
    limit_train_samples: int = 0,
    limit_eval_samples: int = 0,
    num_processes: int = 8,
    dry_run: bool = False,
    detach: bool = False,
) -> None:
    upload_result: dict[str, int | str] | None = None
    if upload_local_checkpoint:
        upload_result = upload_checkpoint_dir(Path(local_sft_checkpoint), model_name, force_upload)

    kwargs = dict(
        dataset_name=dataset_name,
        eval_dataset_name=eval_dataset_name,
        run_name=run_name,
        output_dir=output_dir,
        model_name=model_name,
        reference_model_name=reference_model_name,
        report_to=report_to,
        wandb_project=wandb_project,
        wandb_group=wandb_group,
        wandb_tags=wandb_tags,
        wandb_mode=wandb_mode,
        num_train_epochs=num_train_epochs,
        max_steps=max_steps,
        learning_rate=learning_rate,
        beta=beta,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_prompt_length=max_prompt_length,
        max_completion_length=max_completion_length,
        max_length=max_length,
        history_turns=history_turns,
        state_source=state_source,
        state_repr=state_repr,
        max_obs_chars=max_obs_chars,
        max_next_obs_chars=max_next_obs_chars,
        exclude_soft_negatives=exclude_soft_negatives,
        limit_train_samples=limit_train_samples,
        limit_eval_samples=limit_eval_samples,
        num_processes=num_processes,
        dry_run=dry_run,
    )

    if detach:
        call = train_next_state_dpo.spawn(**kwargs)
        result = {
            "function_call_id": call.object_id,
            "function_call_dashboard_url": call.get_dashboard_url(),
            "run_name": run_name,
            "output_dir": output_dir or f"{CHECKPOINT_MOUNT}/{_safe_run_name(run_name)}",
            "dataset_name": dataset_name,
            "eval_dataset_name": eval_dataset_name,
            "model_name": model_name,
            "dry_run": dry_run,
            "detach": detach,
            "state_source": state_source,
            "state_repr": state_repr,
        }
    else:
        result = train_next_state_dpo.remote(**kwargs)
    if upload_result is not None:
        result = {**result, "upload": upload_result}
    print(json.dumps(result, indent=2, sort_keys=True))
