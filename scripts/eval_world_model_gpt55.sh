#!/usr/bin/env bash
set -euo pipefail

cd /home/shang/VLAWebAgents

export PATH=/home/shang/VLAWebAgents/.venv/bin:${PATH}

export MODEL_BACKEND=openai
export OPENAI_MODEL="${OPENAI_MODEL:-gpt-5.5}"
export OPENAI_REASONING_EFFORT="${OPENAI_REASONING_EFFORT:-none}"
export OPENAI_CONCURRENCY="${OPENAI_CONCURRENCY:-4}"
export OPENAI_NUM_WORKERS="${OPENAI_NUM_WORKERS:-4}"
export OPENAI_MAX_RETRIES="${OPENAI_MAX_RETRIES:-3}"
export EVAL_MODE="${EVAL_MODE:-generative}"
export BATCH_SIZE="${BATCH_SIZE:-4}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
export MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-8192}"
export MAX_OBS_CHARS="${MAX_OBS_CHARS:-8000}"
export HISTORY_TURNS="${HISTORY_TURNS:-4}"
export OUTDIR="${OUTDIR:-eval_results/gpt55_generative_val_neg2}"
export OPENAI_RESUME_DIR="${OPENAI_RESUME_DIR:-${OUTDIR}/partials}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-gpt55-${EVAL_MODE}}"

exec /bin/bash scripts/eval_world_model.sh
