#!/usr/bin/env python3
"""Modal entrypoint for Go-Browse action-choice GRPO training."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal


APP_NAME = "go-browse-action-grpo"
GPU = os.environ.get("MODAL_GPU", "A100-80GB:8")
WANDB_SECRET_NAME = os.environ.get("WANDB_SECRET_NAME", "wandb-secret-chuyi")
HF_SECRET_NAME = os.environ.get("HF_SECRET_NAME")

DATA_VOLUME_NAME = os.environ.get("GO_BROWSE_MODAL_DATA_VOLUME", "go-browse-wa-raw-text")
CHECKPOINT_VOLUME_NAME = os.environ.get(
    "GO_BROWSE_RL_CHECKPOINT_VOLUME",
    os.environ.get("GO_BROWSE_RM_CHECKPOINT_VOLUME", "go-browse-rm-checkpoints"),
)
HF_CACHE_VOLUME_NAME = os.environ.get("GO_BROWSE_HF_CACHE_VOLUME", "go-browse-hf-cache")

DATA_MOUNT = "/mnt/go-browse-wa-raw-text"
CHECKPOINT_MOUNT = "/scratch/current/shang/checkpoints"
HF_CACHE_MOUNT = "/mnt/hf-cache"
TRAINER_REMOTE_PATH = "/root/VLAWebAgents/src/rl_trainer_action.py"
LOCAL_TRAINER_PATH = Path(__file__).resolve().parents[1] / "src" / "rl_trainer_action.py"

DEFAULT_TRAIN_PATH = (
    f"{DATA_MOUNT}/2026_04/shang/go-browse-wa-raw/"
    "action_rm_pairwise_neg4_safe_no_soft/train.jsonl"
)
DEFAULT_RUN_NAME = "qwen3-4b-action-grpo-short-answer"

app = modal.App(APP_NAME)

data_volume = modal.Volume.from_name(DATA_VOLUME_NAME)
checkpoint_volume = modal.Volume.from_name(CHECKPOINT_VOLUME_NAME, create_if_missing=True)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)

secrets = [modal.Secret.from_name(WANDB_SECRET_NAME)]
if HF_SECRET_NAME:
    secrets.append(modal.Secret.from_name(HF_SECRET_NAME))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "procps")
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
        "vllm==0.18.0",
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


def _poll_vllm_health(port: int, timeout_s: int, process: subprocess.Popen) -> None:
    deadline = time.time() + timeout_s
    health_url = f"http://127.0.0.1:{port}/health"
    while time.time() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {process.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=5) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f"vLLM server did not become healthy within {timeout_s} seconds")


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
def train_action_grpo(
    dataset_name: str = DEFAULT_TRAIN_PATH,
    run_name: str = DEFAULT_RUN_NAME,
    output_dir: str = "",
    model_name: str = "Qwen/Qwen3-4B",
    report_to: str = "wandb",
    wandb_project: str = "webrm-rl",
    wandb_group: str = "action-grpo-baselines",
    wandb_tags: str = "go-browse,action-grpo,qwen3,4b,short-answer,modal",
    wandb_mode: str = "online",
    training_mode: str = "lora",
    init_lora_checkpoint: str = "",
    lora_r: int = 64,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    attn_impl: str = "sdpa",
    precision: str = "bf16",
    grad_checkpointing: bool = True,
    num_train_epochs: float = 1.0,
    max_steps: int = -1,
    per_device_train_batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    learning_rate: float = 9e-6,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    num_generations: int = 8,
    max_completion_length: int = 96,
    max_prompt_length: int = 8192,
    temperature: float = 1.0,
    beta: float = 0.01,
    max_obs_chars: int = 6000,
    response_mode: str = "short_answer",
    format_reward_weight: float = 0.2,
    answer_reward_weight: float = 1.0,
    logging_steps: int = 1,
    save_strategy: str = "epoch",
    seed: int = 42,
    use_vllm: bool = True,
    vllm_gpu: str = "0,1",
    train_gpus: str = "2,3,4,5,6,7",
    num_processes: int = 6,
    master_port: int = 29502,
    vllm_server_port: int = 8000,
    vllm_server_timeout: int = 300,
    vllm_tensor_parallel_size: int = 2,
    vllm_max_model_len: int = 32768,
    vllm_gpu_memory_utilization: float = 0.90,
    dry_run: bool = False,
    smoke_test: bool = False,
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

    trainer_cmd = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--num_processes",
        str(num_processes),
        "--main_process_port",
        str(master_port),
        TRAINER_REMOTE_PATH,
        "--dataset_name",
        dataset_name,
        "--dataset_split",
        "train",
        "--model_name",
        model_name,
        "--attn_impl",
        attn_impl,
        "--training_mode",
        training_mode,
        "--lora_r",
        str(lora_r),
        "--lora_alpha",
        str(lora_alpha),
        "--lora_dropout",
        str(lora_dropout),
        "--precision",
        precision,
        "--num_train_epochs",
        str(num_train_epochs),
        "--per_device_train_batch_size",
        str(per_device_train_batch_size),
        "--gradient_accumulation_steps",
        str(gradient_accumulation_steps),
        "--num_generations",
        str(num_generations),
        "--max_completion_length",
        str(max_completion_length),
        "--max_prompt_length",
        str(max_prompt_length),
        "--temperature",
        str(temperature),
        "--beta",
        str(beta),
        "--max_obs_chars",
        str(max_obs_chars),
        "--response_mode",
        response_mode,
        "--format_reward_weight",
        str(format_reward_weight),
        "--answer_reward_weight",
        str(answer_reward_weight),
        "--learning_rate",
        str(learning_rate),
        "--weight_decay",
        str(weight_decay),
        "--max_grad_norm",
        str(max_grad_norm),
        "--logging_steps",
        str(logging_steps),
        "--report_to",
        report_to,
        "--save_strategy",
        save_strategy,
        "--output_dir",
        resolved_output_dir,
        "--seed",
        str(seed),
    ]
    if grad_checkpointing:
        trainer_cmd.append("--grad_checkpointing")
    if init_lora_checkpoint:
        _add_flag(trainer_cmd, "--init_lora_checkpoint", init_lora_checkpoint)
    if max_steps > 0:
        _add_flag(trainer_cmd, "--max_steps", max_steps)
    if use_vllm:
        trainer_cmd.extend(
            [
                "--use_vllm",
                "--vllm_server_host",
                "0.0.0.0",
                "--vllm_server_port",
                str(vllm_server_port),
                "--vllm_server_timeout",
                str(vllm_server_timeout),
            ]
        )
    if smoke_test:
        trainer_cmd.append("--smoke_test")

    vllm_cmd = [
        "trl",
        "vllm-serve",
        "--model",
        model_name,
        "--port",
        str(vllm_server_port),
        "--host",
        "0.0.0.0",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(vllm_max_model_len),
        "--tensor-parallel-size",
        str(vllm_tensor_parallel_size),
        "--gpu-memory-utilization",
        str(vllm_gpu_memory_utilization),
        "--enable-prefix-caching",
        "true",
    ]

    print("[modal] gpu=", GPU)
    print("[modal] dataset_name=", dataset_name)
    print("[modal] output_dir=", resolved_output_dir)
    print("[modal] model_name=", model_name)
    print("[modal] init_lora_checkpoint=", init_lora_checkpoint or "(none)")
    print("[modal] action_rm_checkpoint= (none)")
    print("[modal] response_mode=", response_mode)
    print("[modal] rewards= format_reward + answer_reward")
    print("[modal] trainer_command=", " ".join(shlex.quote(part) for part in trainer_cmd))
    if use_vllm:
        print("[modal] vllm_command=", " ".join(shlex.quote(part) for part in vllm_cmd))

    if dry_run:
        return {
            "run_name": safe_name,
            "output_dir": resolved_output_dir,
            "dataset_name": dataset_name,
            "model_name": model_name,
            "dry_run": True,
        }

    vllm_process: subprocess.Popen | None = None
    try:
        if use_vllm:
            vllm_env = env.copy()
            vllm_env["CUDA_VISIBLE_DEVICES"] = vllm_gpu
            vllm_env["PYTORCH_CUDA_ALLOC_CONF"] = ""
            print(f"[modal] starting vLLM on CUDA_VISIBLE_DEVICES={vllm_gpu}")
            vllm_process = subprocess.Popen(vllm_cmd, env=vllm_env)
            _poll_vllm_health(vllm_server_port, vllm_server_timeout, vllm_process)
            print("[modal] vLLM server is healthy")

        train_env = env.copy()
        if use_vllm:
            train_env["CUDA_VISIBLE_DEVICES"] = train_gpus
            print(f"[modal] training on CUDA_VISIBLE_DEVICES={train_gpus}")
        subprocess.run(trainer_cmd, check=True, env=train_env)
    finally:
        if vllm_process is not None and vllm_process.poll() is None:
            print(f"[modal] stopping vLLM server pid={vllm_process.pid}")
            vllm_process.terminate()
            try:
                vllm_process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                vllm_process.kill()
        checkpoint_volume.commit()
        hf_cache_volume.commit()

    return {
        "run_name": safe_name,
        "output_dir": resolved_output_dir,
        "dataset_name": dataset_name,
        "model_name": model_name,
        "dry_run": False,
    }


@app.local_entrypoint()
def main(
    run_name: str = DEFAULT_RUN_NAME,
    dataset_name: str = DEFAULT_TRAIN_PATH,
    output_dir: str = "",
    model_name: str = "Qwen/Qwen3-4B",
    report_to: str = "wandb",
    wandb_project: str = "webrm-rl",
    wandb_group: str = "action-grpo-baselines",
    wandb_tags: str = "go-browse,action-grpo,qwen3,4b,short-answer,modal",
    wandb_mode: str = "online",
    max_steps: int = -1,
    dry_run: bool = False,
    smoke_test: bool = False,
) -> None:
    call = train_action_grpo.spawn(
        dataset_name=dataset_name,
        run_name=run_name,
        output_dir=output_dir,
        model_name=model_name,
        report_to=report_to,
        wandb_project=wandb_project,
        wandb_group=wandb_group,
        wandb_tags=wandb_tags,
        wandb_mode=wandb_mode,
        max_steps=max_steps,
        dry_run=dry_run,
        smoke_test=smoke_test,
    )
    result = {
        "function_call_id": call.object_id,
        "function_call_dashboard_url": call.get_dashboard_url(),
        "run_name": run_name,
        "output_dir": output_dir or f"{CHECKPOINT_MOUNT}/{_safe_run_name(run_name)}",
        "dataset_name": dataset_name,
        "model_name": model_name,
        "dry_run": dry_run,
        "smoke_test": smoke_test,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
