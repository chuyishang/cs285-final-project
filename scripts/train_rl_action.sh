#!/usr/bin/env bash
set -euo pipefail

# ----------------------------
# User config
# ----------------------------
SCRIPT="./src/rl_trainer_action.py"

DATASET_NAME="${DATASET_NAME:-/scratch/2026_04/shang/go-browse-wa-raw/action_rm_pairwise_neg4_safe_no_soft/train.jsonl}"
DATASET_SPLIT="train"
DATASET_SUBSET=""

MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

TRAINING_MODE="lora"
INIT_LORA_CHECKPOINT="${INIT_LORA_CHECKPOINT:-}"

# LoRA hyperparams
LORA_R=64
LORA_ALPHA=32
LORA_DROPOUT=0.05

# Precision / speed
PRECISION="bf16"

GRAD_CHECKPOINTING="--grad_checkpointing"

NUM_EPOCHS="${NUM_EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:-}"  # set to override NUM_EPOCHS for a short debug run (e.g. MAX_STEPS=50)

LR="9e-6"
WEIGHT_DECAY="0.01"
MAX_GRAD_NORM="1.0"

LOG_EVERY_N=1
BSZ="${BSZ:-2}"
GRAD_ACC="${GRAD_ACC:-4}"

# GRPO-specific
NUM_GENERATIONS="${NUM_GENERATIONS:-8}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-96}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
TEMPERATURE=1.0
BETA=0.01

# Prompt construction
MAX_OBS_CHARS="${MAX_OBS_CHARS:-6000}"     # max chars per accessibility tree string (0 = no limit)
RESPONSE_MODE="${RESPONSE_MODE:-short_answer}"
FORMAT_REWARD_WEIGHT="${FORMAT_REWARD_WEIGHT:-0.2}"
ANSWER_REWARD_WEIGHT="${ANSWER_REWARD_WEIGHT:-1.0}"

# Optional frozen action-only reward model. Leave ACTION_RM_CHECKPOINT empty for
# vanilla answer-only GRPO.
ACTION_RM_CHECKPOINT="${ACTION_RM_CHECKPOINT:-}"
ACTION_RM_MODEL_NAME="${ACTION_RM_MODEL_NAME:-Qwen/Qwen3-1.7B}"
ACTION_RM_TOKENIZER_NAME="${ACTION_RM_TOKENIZER_NAME:-}"
ACTION_RM_ATTN_IMPL="${ACTION_RM_ATTN_IMPL:-sdpa}"
ACTION_RM_PRECISION="${ACTION_RM_PRECISION:-bf16}"
ACTION_RM_DEVICE="${ACTION_RM_DEVICE:-auto}"
ACTION_RM_MAX_LENGTH="${ACTION_RM_MAX_LENGTH:-8192}"
ACTION_RM_MAX_OBS_CHARS="${ACTION_RM_MAX_OBS_CHARS:-8000}"
ACTION_RM_HISTORY_TURNS="${ACTION_RM_HISTORY_TURNS:--1}"
ACTION_RM_BATCH_SIZE="${ACTION_RM_BATCH_SIZE:-4}"
ACTION_RM_REWARD_TYPE="${ACTION_RM_REWARD_TYPE:-margin}"
ACTION_RM_REWARD_WEIGHT="${ACTION_RM_REWARD_WEIGHT:-0.25}"
ACTION_RM_REWARD_CLIP="${ACTION_RM_REWARD_CLIP:-1.0}"

REPORT_TO="${REPORT_TO:-wandb}"
SAVE_STRATEGY="${SAVE_STRATEGY:-epoch}"
SKIP_FINAL_SAVE="${SKIP_FINAL_SAVE:-}"
SANITY_LOG_EXAMPLES="${SANITY_LOG_EXAMPLES:-0}"

SEED=42

# Smoke test: set to "1" (or any non-empty value) to run a quick sanity check.
# Override via env: SMOKE_TEST=1 bash train_rl_action.sh
SMOKE_TEST="${SMOKE_TEST:-}"

# ----------------------------
# vLLM server config
# ----------------------------
VLLM_GPU="${VLLM_GPU:-0,1}"
TRAIN_GPUS="${TRAIN_GPUS:-2,3,4,5,6,7}"

if [ "${USE_VLLM+x}" != "x" ]; then
  USE_VLLM="--use_vllm"
fi
VLLM_SERVER_HOST="0.0.0.0"
VLLM_SERVER_PORT="${VLLM_SERVER_PORT:-8000}"
VLLM_SERVER_TIMEOUT=300

# ----------------------------
# Accelerate / DDP config
# ----------------------------
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NUM_PROCESSES="${NUM_PROCESSES:-6}"

MASTER_PORT="${MASTER_PORT:-29502}"

# ----------------------------
# Smoke test overrides
# ----------------------------
if [ -n "${SMOKE_TEST}" ]; then
  echo ">>> SMOKE TEST MODE <<<"
  USE_VLLM=""
  TRAIN_GPUS="${SMOKE_GPU:-0}"
  NUM_PROCESSES=1
  REPORT_TO="none"
  OUTDIR="checkpoints/smoke_test_action"
else
  # Output dir
  RM_SUFFIX=""
  if [ -n "${ACTION_RM_CHECKPOINT}" ]; then
    RM_SUFFIX="_actionrm_${ACTION_RM_REWARD_TYPE}_w${ACTION_RM_REWARD_WEIGHT}"
  fi
  VLLM_SUFFIX=""
  if [ -n "${USE_VLLM}" ]; then
    VLLM_SUFFIX="_vllm"
  fi
  OUTDIR="checkpoints/qwen3_4b_action_grpo_short_lora_r${LORA_R}_a${LORA_ALPHA}_d${LORA_DROPOUT}_lr${LR}_bsz${BSZ}_ga${GRAD_ACC}_g${NUM_GENERATIONS}_epochs${NUM_EPOCHS}_seed${SEED}_ddp${NUM_PROCESSES}${VLLM_SUFFIX}${RM_SUFFIX}"
fi
mkdir -p "${OUTDIR}"

# ----------------------------
# W&B
# ----------------------------
export WANDB_PROJECT="${WANDB_PROJECT:-webrm-rl}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-qwen3-4b-action-grpo-short-lora}"

export TOKENIZERS_PARALLELISM=false

ACTION_RM_ARGS=()
if [ -n "${ACTION_RM_CHECKPOINT}" ]; then
  ACTION_RM_ARGS+=(
    --action_rm_checkpoint "${ACTION_RM_CHECKPOINT}"
    --action_rm_model_name "${ACTION_RM_MODEL_NAME}"
    --action_rm_attn_impl "${ACTION_RM_ATTN_IMPL}"
    --action_rm_precision "${ACTION_RM_PRECISION}"
    --action_rm_device "${ACTION_RM_DEVICE}"
    --action_rm_max_length "${ACTION_RM_MAX_LENGTH}"
    --action_rm_max_obs_chars "${ACTION_RM_MAX_OBS_CHARS}"
    --action_rm_history_turns "${ACTION_RM_HISTORY_TURNS}"
    --action_rm_batch_size "${ACTION_RM_BATCH_SIZE}"
    --action_rm_reward_type "${ACTION_RM_REWARD_TYPE}"
    --action_rm_reward_weight "${ACTION_RM_REWARD_WEIGHT}"
    --action_rm_reward_clip "${ACTION_RM_REWARD_CLIP}"
  )
  if [ -n "${ACTION_RM_TOKENIZER_NAME}" ]; then
    ACTION_RM_ARGS+=(--action_rm_tokenizer_name "${ACTION_RM_TOKENIZER_NAME}")
  fi
fi

INIT_LORA_ARGS=()
if [ -n "${INIT_LORA_CHECKPOINT}" ]; then
  INIT_LORA_ARGS+=(--init_lora_checkpoint "${INIT_LORA_CHECKPOINT}")
fi

# ----------------------------
# Dependency setup
# ----------------------------
echo "Verifying dependencies..."

if [ "${SKIP_DEP_INSTALL:-1}" = "1" ]; then
  echo "Skipping dependency installation (SKIP_DEP_INSTALL=1)."
else
  pip install -q \
    "transformers>=4.51.0" \
    "trl>=1.1.0" \
    "peft>=0.10.0" \
    "accelerate>=0.30.0" \
    "fsspec[http]>=2023.1.0,<=2025.3.0" \
    "numpy>=2,<2.3.0" \
    "vllm==0.18.0"
fi

VLLM_PID=""
trap '[ -n "${VLLM_PID}" ] && { echo "Shutting down vLLM server (PID ${VLLM_PID})..."; kill "${VLLM_PID}" 2>/dev/null || true; }' EXIT

if [ -n "${USE_VLLM}" ]; then
  # ----------------------------
  # Kill any stale vLLM server processes
  # ----------------------------
  pkill -9 -f "trl vllm-serve" 2>/dev/null || true
  EXISTING_PID=$(lsof -ti tcp:"${VLLM_SERVER_PORT}" 2>/dev/null || true)
  if [ -n "${EXISTING_PID}" ]; then
    echo "Port ${VLLM_SERVER_PORT} is in use by PID(s) ${EXISTING_PID}. Killing..."
    kill -9 ${EXISTING_PID} 2>/dev/null || true
  fi
  sleep 3

  # ----------------------------
  # Start vLLM server on dedicated GPU
  # ----------------------------
  echo "Starting vLLM server on GPU ${VLLM_GPU} at port ${VLLM_SERVER_PORT}..."

  CUDA_VISIBLE_DEVICES="${VLLM_GPU}" PYTORCH_CUDA_ALLOC_CONF="" trl vllm-serve --model "${MODEL_NAME}" \
    --port "${VLLM_SERVER_PORT}" \
    --host "${VLLM_SERVER_HOST}" \
    --dtype bfloat16 \
    --max-model-len 32768 \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching true \
    &
  VLLM_PID=$!
  echo "vLLM server PID: ${VLLM_PID}"

  echo "Waiting for vLLM server to be ready..."
  for i in $(seq 1 60); do
    if curl -sf "http://localhost:${VLLM_SERVER_PORT}/health" > /dev/null 2>&1; then
      echo "vLLM server is ready."
      break
    fi
    if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
      echo "ERROR: vLLM server process (PID ${VLLM_PID}) exited prematurely." >&2
      exit 1
    fi
    if [ "$i" -eq 60 ]; then
      echo "ERROR: vLLM server did not start within 300 seconds." >&2
      kill "${VLLM_PID}" 2>/dev/null || true
      exit 1
    fi
    sleep 5
  done
fi

# ----------------------------
# Run (Accelerate DDP)
# ----------------------------
echo "TRAIN_GPUS=${TRAIN_GPUS}"
echo "NUM_PROCESSES=${NUM_PROCESSES}"
echo "VLLM_GPU=${VLLM_GPU} (dedicated inference)"
echo "OUTDIR=${OUTDIR}"

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" accelerate launch \
  --num_processes "${NUM_PROCESSES}" \
  --main_process_port "${MASTER_PORT}" \
  "${SCRIPT}" \
  --dataset_name "${DATASET_NAME}" \
  ${DATASET_SUBSET:+--dataset_subset "${DATASET_SUBSET}"} \
  --dataset_split "${DATASET_SPLIT}" \
  --model_name "${MODEL_NAME}" \
  --attn_impl "${ATTN_IMPL}" \
  --training_mode "${TRAINING_MODE}" \
  "${INIT_LORA_ARGS[@]}" \
  --lora_r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --lora_dropout "${LORA_DROPOUT}" \
  --precision "${PRECISION}" \
  ${GRAD_CHECKPOINTING} \
  ${MAX_STEPS:+--max_steps "${MAX_STEPS}"} \
  --num_train_epochs "${NUM_EPOCHS}" \
  --per_device_train_batch_size "${BSZ}" \
  --gradient_accumulation_steps "${GRAD_ACC}" \
  --num_generations "${NUM_GENERATIONS}" \
  --max_completion_length "${MAX_COMPLETION_LENGTH}" \
  --max_prompt_length "${MAX_PROMPT_LENGTH}" \
  --temperature "${TEMPERATURE}" \
  --beta "${BETA}" \
  --max_obs_chars "${MAX_OBS_CHARS}" \
  --response_mode "${RESPONSE_MODE}" \
  --format_reward_weight "${FORMAT_REWARD_WEIGHT}" \
  --answer_reward_weight "${ANSWER_REWARD_WEIGHT}" \
  --learning_rate "${LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --max_grad_norm "${MAX_GRAD_NORM}" \
  --logging_steps "${LOG_EVERY_N}" \
  --report_to "${REPORT_TO}" \
  --sanity_log_examples "${SANITY_LOG_EXAMPLES}" \
  --save_strategy "${SAVE_STRATEGY}" \
  --output_dir "${OUTDIR}" \
  --seed "${SEED}" \
  ${SKIP_FINAL_SAVE:+--skip_final_save} \
  "${ACTION_RM_ARGS[@]}" \
  ${USE_VLLM} \
  --vllm_server_host "${VLLM_SERVER_HOST}" \
  --vllm_server_port "${VLLM_SERVER_PORT}" \
  --vllm_server_timeout "${VLLM_SERVER_TIMEOUT}" \
  ${SMOKE_TEST:+--smoke_test}
