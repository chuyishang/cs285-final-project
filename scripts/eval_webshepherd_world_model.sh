#!/usr/bin/env bash
set -euo pipefail

# ----------------------------
# User config
# ----------------------------
SCRIPT="./src/eval_webshepherd_world_model.py"

DATASET="/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg2_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/val.jsonl"
DATASET_SPLIT="train"
DATASET_SUBSET=""

MODEL_NAME="osunlp/Dreamer-7B"

# How many history steps to include as context (0 = none)
HISTORY_TURNS=4

# Max characters taken from each accessibility tree (for the GPT judge)
MAX_OBS_CHARS=10000

# Max tokens generated per example
MAX_NEW_TOKENS=2048

# Set to a number to run a quick sanity check (e.g. MAX_EXAMPLES=20)
MAX_EXAMPLES=""

# Filter flags (leave empty to use the full dataset)
EXCLUDE_SOFT_NEGATIVES=""          # set to "--exclude_soft_negatives" to enable
NEGATIVE_TYPES=""                  # e.g. "random_action detour" (space-separated)

# Set to "--judge_with_current_ax" to also provide the current state accessibility
# tree to the GPT judge alongside the model's predicted changes.
JUDGE_WITH_CURRENT_AX="--judge_with_current_ax"

# Screenshot path prefix remap (leave both empty to disable)
# Set these when the paths stored in the dataset don't match the actual filesystem.
SCREENSHOT_PREFIX_OLD="/scratch/current/shang"
SCREENSHOT_PREFIX_NEW="/scratch/2026_04/shang"

# ----------------------------
# Judge (GPT-4o)
# ----------------------------
JUDGE_MODEL="gpt-4o"
# Falls back to OPENAI_API_KEY env var if left empty
OPENAI_API_KEY="${OPENAI_API_KEY:-}"

# GPU(s) to use — set to e.g. "0,1,2,3" to expose 4 GPUs
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-6,7}"

# Number of GPUs for data-parallel eval (must be <= visible GPUs above).
# Set to "" to auto-detect from available CUDA devices.
NUM_GPUS=""

# Examples per forward pass per GPU. Larger = faster but more VRAM.
# Note: Qwen2-VL uses dynamic image resolution; keep batch_size small (1-2)
# if images vary significantly in size to avoid OOM.
BATCH_SIZE=1

# Output
OUTDIR="eval_results"
mkdir -p "${OUTDIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
_SUFFIX=""
[ -n "${JUDGE_WITH_CURRENT_AX}" ] && _SUFFIX="_with_current_ax"
OUTPUT_FILE="${OUTDIR}/webshepherd${_SUFFIX}_${TIMESTAMP}.json"

# ----------------------------
# W&B (optional — remove if not using)
# ----------------------------
export WANDB_PROJECT="${WANDB_PROJECT:-webrm-eval}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-${MODEL_NAME##*/}-webshepherd}"

export TOKENIZERS_PARALLELISM=false

# ----------------------------
# Build optional flag strings
# ----------------------------
EXTRA_FLAGS=""

if [ -n "${MAX_EXAMPLES}" ]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} --max_examples ${MAX_EXAMPLES}"
fi

if [ -n "${EXCLUDE_SOFT_NEGATIVES}" ]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} ${EXCLUDE_SOFT_NEGATIVES}"
fi

if [ -n "${NEGATIVE_TYPES}" ]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} --negative_types ${NEGATIVE_TYPES}"
fi

if [ -n "${DATASET_SUBSET}" ]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} --dataset_subset ${DATASET_SUBSET}"
fi

if [ -n "${NUM_GPUS}" ]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} --num_gpus ${NUM_GPUS}"
fi

if [ -n "${OPENAI_API_KEY}" ]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} --openai_api_key ${OPENAI_API_KEY}"
fi

if [ -n "${SCREENSHOT_PREFIX_OLD}" ] && [ -n "${SCREENSHOT_PREFIX_NEW}" ]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} --screenshot_remap ${SCREENSHOT_PREFIX_OLD} ${SCREENSHOT_PREFIX_NEW}"
fi

if [ -n "${JUDGE_WITH_CURRENT_AX}" ]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} ${JUDGE_WITH_CURRENT_AX}"
fi

# ----------------------------
# Run
# ----------------------------
echo "Model         : ${MODEL_NAME}"
echo "Dataset       : ${DATASET} (split=${DATASET_SPLIT})"
echo "Output file   : ${OUTPUT_FILE}"
echo "GPU(s)        : ${CUDA_DEVICES}"
echo "Num GPUs      : ${NUM_GPUS:-auto}"
echo "Batch size    : ${BATCH_SIZE}"
echo "Judge model   : ${JUDGE_MODEL}"

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" python "${SCRIPT}" \
  --dataset         "${DATASET}" \
  --dataset_split   "${DATASET_SPLIT}" \
  --model_name      "${MODEL_NAME}" \
  --history_turns   "${HISTORY_TURNS}" \
  --max_obs_chars   "${MAX_OBS_CHARS}" \
  --max_new_tokens  "${MAX_NEW_TOKENS}" \
  --judge_model     "${JUDGE_MODEL}" \
  --output_file     "${OUTPUT_FILE}" \
  --batch_size      "${BATCH_SIZE}" \
  ${EXTRA_FLAGS}

echo ""
echo "Done. Results: ${OUTPUT_FILE}"
