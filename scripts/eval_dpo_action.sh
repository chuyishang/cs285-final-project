#!/usr/bin/env bash
set -euo pipefail

SCRIPT="${SCRIPT:-./scripts/eval_go_browse_action_policy.py}"
PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
if [ ! -x "${PYTHON_BIN}" ]; then
  PYTHON_BIN="python3"
fi

EVAL_PATH="${EVAL_PATH:-/scratch/2026_04/shang/go-browse-wa-raw/action_rm_pairwise_neg4_safe_no_soft/eval.jsonl}"
MODEL_NAME="${MODEL_NAME:-checkpoints/qwen3_4b_action_dpo_lora_r64_lr5e-6_beta0.1_seed42}"
BASE_MODEL_NAME="${BASE_MODEL_NAME:-Qwen/Qwen3-4B}"
TOKENIZER_NAME="${TOKENIZER_NAME:-}"
OUTPUT_DIR="${OUTPUT_DIR:-eval_results/go_browse_action_policy/dpo_answer}"
EVAL_GPUS="${EVAL_GPUS:-0}"

MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
MAX_OBS_CHARS="${MAX_OBS_CHARS:-6000}"
EVAL_BSZ="${EVAL_BSZ:-1}"
LIMIT_EVAL_SAMPLES="${LIMIT_EVAL_SAMPLES:-0}"
PRECISION="${PRECISION:-bf16}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"
PRINT_FIRST="${PRINT_FIRST:-0}"
SAVE_PROMPTS="${SAVE_PROMPTS:-}"

ARGS=(
  "${SCRIPT}"
  --eval_path "${EVAL_PATH}"
  --model_name "${MODEL_NAME}"
  --base_model_name "${BASE_MODEL_NAME}"
  --prompt_mode dpo_answer
  --max_new_tokens 1
  --max_prompt_length "${MAX_PROMPT_LENGTH}"
  --max_obs_chars "${MAX_OBS_CHARS}"
  --per_device_eval_batch_size "${EVAL_BSZ}"
  --output_dir "${OUTPUT_DIR}"
  --precision "${PRECISION}"
  --attn_impl "${ATTN_IMPL}"
  --print_first "${PRINT_FIRST}"
)

if [ -n "${TOKENIZER_NAME}" ]; then
  ARGS+=(--tokenizer_name "${TOKENIZER_NAME}")
fi
if [ "${LIMIT_EVAL_SAMPLES}" != "0" ]; then
  ARGS+=(--limit_eval_samples "${LIMIT_EVAL_SAMPLES}")
fi
if [ -n "${SAVE_PROMPTS}" ]; then
  ARGS+=(--save_prompts)
fi

CUDA_VISIBLE_DEVICES="${EVAL_GPUS}" "${PYTHON_BIN}" "${ARGS[@]}"
