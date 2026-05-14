#!/usr/bin/env python3
"""Modal entrypoint for Go-Browse held-out world-model evaluation."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import modal


APP_NAME = "go-browse-world-model-eval"
GPU = os.environ.get("MODAL_GPU", "A100-80GB:4")
OPENAI_SECRET_NAME = os.environ.get("OPENAI_SECRET_NAME", "")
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

REPO_ROOT = Path(__file__).resolve().parents[1]
EVAL_REMOTE_PATH = "/root/VLAWebAgents/src/eval_world_model.py"
LOCAL_EVAL_PATH = REPO_ROOT / "src" / "eval_world_model.py"

DEFAULT_SPLIT_DIR = (
    f"{DATA_MOUNT}/2026_04/shang/go-browse-wa-raw/"
    "grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/"
    "splits/task_80_20_seed42"
)
DEFAULT_DATASET = f"{DEFAULT_SPLIT_DIR}/val_pairwise.jsonl"
DEFAULT_MODEL_NAME = f"{CHECKPOINT_MOUNT}/qwen3-8b-next-state-dpo-from-sft330-compact4096"
DEFAULT_OUTPUT_DIR = f"{CHECKPOINT_MOUNT}/qwen3-8b-next-state-dpo-from-sft330-compact4096/eval_results"


def _dotenv_value(name: str) -> str:
    env_value = os.environ.get(name, "")
    if env_value:
        return env_value
    dotenv = REPO_ROOT / ".env"
    if not dotenv.is_file():
        return ""
    for line in dotenv.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() == name:
            return value.strip().strip("'\"")
    return ""


app = modal.App(APP_NAME)

data_volume = modal.Volume.from_name(DATA_VOLUME_NAME)
checkpoint_volume = modal.Volume.from_name(CHECKPOINT_VOLUME_NAME, create_if_missing=True)
hf_cache_volume = modal.Volume.from_name(HF_CACHE_VOLUME_NAME, create_if_missing=True)

secrets: list[modal.Secret] = []
if OPENAI_SECRET_NAME:
    secrets.append(modal.Secret.from_name(OPENAI_SECRET_NAME))
elif _dotenv_value("OPENAI_API_KEY"):
    secrets.append(modal.Secret.from_dict({"OPENAI_API_KEY": _dotenv_value("OPENAI_API_KEY")}))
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
        "openai>=1.100.0",
        "numpy>=2,<2.3.0",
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
    timeout=60 * 60 * 18,
    volumes={
        DATA_MOUNT: data_volume,
        CHECKPOINT_MOUNT: checkpoint_volume,
        HF_CACHE_MOUNT: hf_cache_volume,
    },
    secrets=secrets,
)
def eval_world_model(
    dataset: str = DEFAULT_DATASET,
    model_name: str = DEFAULT_MODEL_NAME,
    output_file: str = "",
    eval_mode: str = "generative",
    model_backend: str = "hf",
    state_source: str = "visible",
    state_repr: str = "compact",
    history_turns: int = 2,
    max_obs_chars: int = 3000,
    max_next_obs_chars: int = 1200,
    max_new_tokens: int = 1024,
    max_prompt_tokens: int = 4096,
    batch_size: int = 1,
    num_gpus: int = 4,
    judge_model: str = "gpt-4o",
    max_examples: int = 0,
    exclude_soft_negatives: bool = False,
    sanity_check_n: int = 2,
) -> dict[str, object]:
    if not output_file:
        timestamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
        output_file = (
            f"{DEFAULT_OUTPUT_DIR}/"
            f"{eval_mode}_{state_repr}_{state_source}_val_pairwise_{timestamp}.json"
        )
    Path(output_file).parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable,
        EVAL_REMOTE_PATH,
        "--dataset",
        dataset,
        "--dataset_split",
        "train",
        "--eval_mode",
        eval_mode,
        "--model_backend",
        model_backend,
        "--model_name",
        model_name,
        "--state_source",
        state_source,
        "--state_repr",
        state_repr,
        "--history_turns",
        str(history_turns),
        "--max_obs_chars",
        str(max_obs_chars),
        "--max_next_obs_chars",
        str(max_next_obs_chars),
        "--max_new_tokens",
        str(max_new_tokens),
        "--max_prompt_tokens",
        str(max_prompt_tokens),
        "--output_file",
        output_file,
        "--batch_size",
        str(batch_size),
        "--num_gpus",
        str(num_gpus),
        "--judge_model",
        judge_model,
        "--sanity_check_n",
        str(sanity_check_n),
    ]
    if max_examples > 0:
        _add_flag(command, "--max_examples", max_examples)
    if exclude_soft_negatives:
        command.append("--exclude_soft_negatives")

    print("[modal] gpu=", GPU)
    print("[modal] dataset=", dataset)
    print("[modal] model_name=", model_name)
    print("[modal] output_file=", output_file)
    print("[modal] command=", " ".join(shlex.quote(part) for part in command))
    try:
        subprocess.run(command, check=True, env=os.environ.copy())
    finally:
        checkpoint_volume.commit()
        hf_cache_volume.commit()

    return {
        "dataset": dataset,
        "model_name": model_name,
        "output_file": output_file,
        "eval_mode": eval_mode,
        "state_source": state_source,
        "state_repr": state_repr,
        "max_examples": max_examples,
    }


@app.local_entrypoint()
def main(
    dataset: str = DEFAULT_DATASET,
    model_name: str = DEFAULT_MODEL_NAME,
    output_file: str = "",
    eval_mode: str = "generative",
    model_backend: str = "hf",
    state_source: str = "visible",
    state_repr: str = "compact",
    history_turns: int = 2,
    max_obs_chars: int = 3000,
    max_next_obs_chars: int = 1200,
    max_new_tokens: int = 1024,
    max_prompt_tokens: int = 4096,
    batch_size: int = 1,
    num_gpus: int = 4,
    judge_model: str = "gpt-4o",
    max_examples: int = 0,
    exclude_soft_negatives: bool = False,
    sanity_check_n: int = 2,
    detach: bool = False,
) -> None:
    kwargs = dict(
        dataset=dataset,
        model_name=model_name,
        output_file=output_file,
        eval_mode=eval_mode,
        model_backend=model_backend,
        state_source=state_source,
        state_repr=state_repr,
        history_turns=history_turns,
        max_obs_chars=max_obs_chars,
        max_next_obs_chars=max_next_obs_chars,
        max_new_tokens=max_new_tokens,
        max_prompt_tokens=max_prompt_tokens,
        batch_size=batch_size,
        num_gpus=num_gpus,
        judge_model=judge_model,
        max_examples=max_examples,
        exclude_soft_negatives=exclude_soft_negatives,
        sanity_check_n=sanity_check_n,
    )
    if detach:
        call = eval_world_model.spawn(**kwargs)
        result = {
            "function_call_id": call.object_id,
            "function_call_dashboard_url": call.get_dashboard_url(),
            "detach": True,
            **kwargs,
        }
    else:
        result = eval_world_model.remote(**kwargs)
    print(json.dumps(result, indent=2, sort_keys=True))
