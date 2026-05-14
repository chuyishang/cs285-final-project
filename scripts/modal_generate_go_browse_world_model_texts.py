#!/usr/bin/env python3
"""Modal entrypoint for Go-Browse world-model text generation."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import modal


APP_NAME = "go-browse-world-model-texts"
GPU = os.environ.get("MODAL_GPU", "A100-80GB")
HF_SECRET_NAME = os.environ.get("HF_SECRET_NAME", "")

DATA_VOLUME_NAME = os.environ.get("GO_BROWSE_MODAL_DATA_VOLUME", "go-browse-wa-raw-text")
CHECKPOINT_VOLUME_NAME = os.environ.get(
    "GO_BROWSE_DPO_CHECKPOINT_VOLUME",
    os.environ.get("GO_BROWSE_RM_CHECKPOINT_VOLUME", "go-browse-rm-checkpoints"),
)
HF_CACHE_VOLUME_NAME = os.environ.get("GO_BROWSE_HF_CACHE_VOLUME", "go-browse-hf-cache")

DATA_MOUNT = "/mnt/go-browse-wa-raw-text"
CHECKPOINT_MOUNT = "/scratch/current/shang/checkpoints"
HF_CACHE_MOUNT = "/mnt/hf-cache"
GENERATOR_REMOTE_PATH = "/root/VLAWebAgents/scripts/generate_go_browse_world_model_texts.py"
LATENT_HELPER_REMOTE_PATH = "/root/VLAWebAgents/scripts/generate_go_browse_world_model_latents.py"
LOCAL_GENERATOR_PATH = Path(__file__).parent / "generate_go_browse_world_model_texts.py"
LOCAL_LATENT_HELPER_PATH = Path(__file__).parent / "generate_go_browse_world_model_latents.py"

DEFAULT_ROOT = f"{DATA_MOUNT}/2026_04/shang/go-browse-wa-raw"
DEFAULT_SPLIT_DIR = f"{DEFAULT_ROOT}/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42"
DEFAULT_TRAIN_PATH = f"{DEFAULT_SPLIT_DIR}/train.jsonl"
DEFAULT_EVAL_PATH = f"{DEFAULT_SPLIT_DIR}/val.jsonl"
DEFAULT_OUTPUT_DIR = f"{DEFAULT_ROOT}/world_model_texts/qwen3-8b-lang-rl-lora-1760steps_prompt_generate192_20260513"
DEFAULT_MODEL_NAME = "Anish13/qwen3-8b-lang-rl-lora-1760steps"

app = modal.App(APP_NAME)

data_volume = modal.Volume.from_name(DATA_VOLUME_NAME)
checkpoint_volume = modal.Volume.from_name(CHECKPOINT_VOLUME_NAME, create_if_missing=True)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)

secrets: list[modal.Secret] = []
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
        "safetensors>=0.4.0",
        "sentencepiece>=0.2.0",
        "protobuf>=4.25.0",
        "tqdm>=4.66.0",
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
    .add_local_file(LOCAL_GENERATOR_PATH, remote_path=GENERATOR_REMOTE_PATH)
    .add_local_file(LOCAL_LATENT_HELPER_PATH, remote_path=LATENT_HELPER_REMOTE_PATH)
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
    timeout=60 * 60 * 18,
    volumes={
        DATA_MOUNT: data_volume,
        CHECKPOINT_MOUNT: checkpoint_volume,
        HF_CACHE_MOUNT: hf_cache_volume,
    },
    secrets=secrets,
)
def generate_texts(
    train_path: str = DEFAULT_TRAIN_PATH,
    eval_path: str = DEFAULT_EVAL_PATH,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    model_name: str = DEFAULT_MODEL_NAME,
    axtree_field: str = "obs",
    history_turns: int = -1,
    max_obs_chars: int = 8000,
    max_prompt_tokens: int = 8192,
    max_new_tokens: int = 192,
    batch_size: int = 1,
    precision: str = "bf16",
    attn_impl: str = "sdpa",
    enable_thinking: bool = False,
    include_no_action: bool = False,
    limit_train_samples: int = 0,
    limit_eval_samples: int = 0,
    limit_candidates: int = 0,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.95,
    overwrite: bool = False,
    dry_run: bool = False,
    seed: int = 42,
) -> dict[str, object]:
    command = [
        sys.executable,
        GENERATOR_REMOTE_PATH,
        "--train_path",
        train_path,
        "--eval_path",
        eval_path,
        "--output_dir",
        output_dir,
        "--model_name",
        model_name,
        "--axtree_field",
        axtree_field,
        "--history_turns",
        str(history_turns),
        "--max_obs_chars",
        str(max_obs_chars),
        "--max_prompt_tokens",
        str(max_prompt_tokens),
        "--max_new_tokens",
        str(max_new_tokens),
        "--batch_size",
        str(batch_size),
        "--precision",
        precision,
        "--attn_impl",
        attn_impl,
        "--temperature",
        str(temperature),
        "--top_p",
        str(top_p),
        "--seed",
        str(seed),
    ]
    command.append("--enable_thinking" if enable_thinking else "--no-enable_thinking")
    command.append("--include_no_action" if include_no_action else "--no-include_no_action")
    command.append("--do_sample" if do_sample else "--no-do_sample")
    if limit_train_samples > 0:
        _add_flag(command, "--limit_train_samples", limit_train_samples)
    if limit_eval_samples > 0:
        _add_flag(command, "--limit_eval_samples", limit_eval_samples)
    if limit_candidates > 0:
        _add_flag(command, "--limit_candidates", limit_candidates)
    if overwrite:
        command.append("--overwrite")
    if dry_run:
        command.append("--dry_run")

    print("[modal] gpu=", GPU)
    print("[modal] output_dir=", output_dir)
    print("[modal] command=", " ".join(shlex.quote(part) for part in command))
    try:
        subprocess.run(command, check=True, env=os.environ.copy())
    finally:
        data_volume.commit()
        hf_cache_volume.commit()

    return {
        "train_path": train_path,
        "eval_path": eval_path,
        "output_dir": output_dir,
        "model_name": model_name,
        "dry_run": dry_run,
        "overwrite": overwrite,
    }


@app.local_entrypoint()
def main(
    train_path: str = DEFAULT_TRAIN_PATH,
    eval_path: str = DEFAULT_EVAL_PATH,
    output_dir: str = DEFAULT_OUTPUT_DIR,
    model_name: str = DEFAULT_MODEL_NAME,
    axtree_field: str = "obs",
    history_turns: int = -1,
    max_obs_chars: int = 8000,
    max_prompt_tokens: int = 8192,
    max_new_tokens: int = 192,
    batch_size: int = 1,
    precision: str = "bf16",
    attn_impl: str = "sdpa",
    enable_thinking: bool = False,
    include_no_action: bool = False,
    limit_train_samples: int = 0,
    limit_eval_samples: int = 0,
    limit_candidates: int = 0,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.95,
    overwrite: bool = False,
    dry_run: bool = False,
    seed: int = 42,
    detach: bool = False,
) -> None:
    kwargs = dict(
        train_path=train_path,
        eval_path=eval_path,
        output_dir=output_dir,
        model_name=model_name,
        axtree_field=axtree_field,
        history_turns=history_turns,
        max_obs_chars=max_obs_chars,
        max_prompt_tokens=max_prompt_tokens,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        precision=precision,
        attn_impl=attn_impl,
        enable_thinking=enable_thinking,
        include_no_action=include_no_action,
        limit_train_samples=limit_train_samples,
        limit_eval_samples=limit_eval_samples,
        limit_candidates=limit_candidates,
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        overwrite=overwrite,
        dry_run=dry_run,
        seed=seed,
    )
    if detach:
        call = generate_texts.spawn(**kwargs)
        result = {
            "function_call_id": call.object_id,
            "function_call_dashboard_url": call.get_dashboard_url(),
            "detach": True,
            **kwargs,
        }
    else:
        result = generate_texts.remote(**kwargs)
    print(json.dumps(result, indent=2, sort_keys=True))
