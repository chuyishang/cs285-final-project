#!/usr/bin/env bash
set -euo pipefail

# ----------------------------
# User config
# ----------------------------
SCRIPT="${SCRIPT:-./src/eval_world_model.py}"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

DATASET="${DATASET:-/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg2_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/val.jsonl}"    # path to .jsonl file, dir of .jsonl/.parquet, or HF dataset name
DATASET_SPLIT="${DATASET_SPLIT:-train}"                   # only used for HF hub datasets
DATASET_SUBSET="${DATASET_SUBSET:-}"                       # only used for HF hub datasets

MODEL_BACKEND="${MODEL_BACKEND:-hf}"
OPENAI_MODEL="${OPENAI_MODEL:-gpt-5.5}"
OPENAI_REASONING_EFFORT="${OPENAI_REASONING_EFFORT:-}"
OPENAI_CONCURRENCY="${OPENAI_CONCURRENCY:-8}"
OPENAI_NUM_WORKERS="${OPENAI_NUM_WORKERS:-1}"
OPENAI_RESUME_DIR="${OPENAI_RESUME_DIR:-}"
OPENAI_MAX_RETRIES="${OPENAI_MAX_RETRIES:-3}"

if [ "${MODEL_BACKEND}" = "openai" ]; then
  MODEL_NAME="${MODEL_NAME:-${OPENAI_MODEL}}"
else
  MODEL_NAME="${MODEL_NAME:-checkpoints/qwen3-8b-go-browse-sft-full-32768-liger/checkpoint-330}"
fi

# discriminative | generative
EVAL_MODE="${EVAL_MODE:-generative}"

# How many history steps to include as context (0 = none)
HISTORY_TURNS="${HISTORY_TURNS:-4}"

# Max characters taken from each accessibility tree
MAX_OBS_CHARS="${MAX_OBS_CHARS:-8000}"

# Max tokens generated per example
# generative mode needs more headroom for <predicted_state>
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"

# Hard token cap on the full prompt
MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-8192}"

# Set to a number to run a quick sanity check (e.g. MAX_EXAMPLES=20)
MAX_EXAMPLES="${MAX_EXAMPLES:-}"

# Filter flags (leave empty to use the full dataset)
EXCLUDE_SOFT_NEGATIVES="${EXCLUDE_SOFT_NEGATIVES:-}"          # set to "--exclude_soft_negatives" to enable
NEGATIVE_TYPES="${NEGATIVE_TYPES:-}"                  # e.g. "random_action detour" (space-separated)

# ----------------------------
# Generative mode judge (GPT-4o)
# ----------------------------
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4o}"
# Falls back to OPENAI_API_KEY env var if left empty
OPENAI_API_KEY="${OPENAI_API_KEY:-}"

# GPU(s) to use — set to e.g. "0,1,2,3" to expose 4 GPUs
CUDA_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"

# Number of GPUs for data-parallel eval (must be <= visible GPUs above).
# Set to "" to auto-detect from available CUDA devices.
NUM_GPUS="${NUM_GPUS:-}"

# Examples per forward pass per GPU. Larger = faster but more VRAM.
BATCH_SIZE="${BATCH_SIZE:-4}"

# Output
OUTDIR="${OUTDIR:-eval_results}"
mkdir -p "${OUTDIR}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_FILE="${OUTDIR}/${EVAL_MODE}_${TIMESTAMP}.json"

# ----------------------------
# W&B (optional — remove if not using)
# ----------------------------
export WANDB_PROJECT="${WANDB_PROJECT:-webrm-eval}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-${MODEL_NAME##*/}-${EVAL_MODE}}"

export TOKENIZERS_PARALLELISM=false

# ----------------------------
# Build optional flag strings
# ----------------------------
EXTRA_FLAGS=" --model_backend ${MODEL_BACKEND}"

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

if [ "${MODEL_BACKEND}" = "openai" ]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} --openai_model ${OPENAI_MODEL} --openai_concurrency ${OPENAI_CONCURRENCY} --openai_num_workers ${OPENAI_NUM_WORKERS} --openai_max_retries ${OPENAI_MAX_RETRIES}"
  if [ -n "${OPENAI_RESUME_DIR}" ]; then
    EXTRA_FLAGS="${EXTRA_FLAGS} --openai_resume_dir ${OPENAI_RESUME_DIR}"
  fi
  if [ -n "${OPENAI_REASONING_EFFORT}" ]; then
    EXTRA_FLAGS="${EXTRA_FLAGS} --openai_reasoning_effort ${OPENAI_REASONING_EFFORT}"
  fi
fi

if [ "${EVAL_MODE}" = "generative" ]; then
  EXTRA_FLAGS="${EXTRA_FLAGS} --judge_model ${JUDGE_MODEL}"
fi

# ----------------------------
# Run
# ----------------------------
echo "Model backend : ${MODEL_BACKEND}"
echo "Model         : ${MODEL_NAME}"
echo "Eval mode     : ${EVAL_MODE}"
echo "Dataset       : ${DATASET} (split=${DATASET_SPLIT})"
echo "Output file   : ${OUTPUT_FILE}"
if [ "${MODEL_BACKEND}" = "openai" ]; then
  echo "OpenAI model  : ${OPENAI_MODEL}"
  echo "OpenAI concur.: ${OPENAI_CONCURRENCY}"
  echo "OpenAI workers: ${OPENAI_NUM_WORKERS}"
  echo "OpenAI resume : ${OPENAI_RESUME_DIR:-auto}"
  echo "Reasoning     : ${OPENAI_REASONING_EFFORT:-default}"
else
  echo "GPU(s)        : ${CUDA_DEVICES}"
  echo "Num GPUs      : ${NUM_GPUS:-auto}"
fi
echo "Batch size    : ${BATCH_SIZE}"
if [ "${EVAL_MODE}" = "generative" ]; then
  echo "Judge model   : ${JUDGE_MODEL}"
fi

CUDA_VISIBLE_DEVICES="${CUDA_DEVICES}" python "${SCRIPT}" \
  --dataset         "${DATASET}" \
  --dataset_split   "${DATASET_SPLIT}" \
  --eval_mode       "${EVAL_MODE}" \
  --model_backend   "${MODEL_BACKEND}" \
  --model_name      "${MODEL_NAME}" \
  --history_turns   "${HISTORY_TURNS}" \
  --max_obs_chars   "${MAX_OBS_CHARS}" \
  --max_new_tokens  "${MAX_NEW_TOKENS}" \
  --max_prompt_tokens "${MAX_PROMPT_TOKENS}" \
  --output_file     "${OUTPUT_FILE}" \
  --batch_size      "${BATCH_SIZE}" \
  ${EXTRA_FLAGS}

echo ""
echo "Done. Results: ${OUTPUT_FILE}"
