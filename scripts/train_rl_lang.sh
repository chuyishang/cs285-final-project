#!/usr/bin/env bash
set -euo pipefail

# ----------------------------
# User config
# ----------------------------
SCRIPT="./src/rl_trainer_lang.py"

DATASET_NAME="/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg2_pairwise_rel_time_safe_dedup/grouped_graph_pairwise_dataset.jsonl"
DATASET_SPLIT="train"
DATASET_SUBSET=""

MODEL_NAME=""
ATTN_IMPL="flash_attention_2"

TRAINING_MODE="lora"

# LoRA hyperparams
LORA_R=64
LORA_ALPHA=32
LORA_DROPOUT=0.05

# Precision / speed
PRECISION="bf16"

GRAD_CHECKPOINTING="--grad_checkpointing"

NUM_EPOCHS=1
MAX_STEPS=""  # set to override NUM_EPOCHS for a short debug run (e.g. MAX_STEPS=50)

LR="9e-6"
WEIGHT_DECAY="0.01"
MAX_GRAD_NORM="1.0"

LOG_EVERY_N=1
BSZ=2
GRAD_ACC=4

# GRPO-specific
NUM_GENERATIONS=12
MAX_COMPLETION_LENGTH=2048
MAX_PROMPT_LENGTH=8192
TEMPERATURE=1.0
BETA=0.01

# Prompt construction
HISTORY_TURNS=2         # number of history steps to include (0 = none)
MAX_OBS_CHARS=4000      # max chars per accessibility tree string
EXCLUDE_SOFT_NEG=""     # set to "--exclude_soft_negatives" to skip soft negatives

REPORT_TO="wandb"
SAVE_STRATEGY="epoch"

SEED=42

# Smoke test: set to "1" (or any non-empty value) to run a quick sanity check.
# Override via env: SMOKE_TEST=1 bash train_rl_lang.sh
SMOKE_TEST="${SMOKE_TEST:-}"

# ----------------------------
# vLLM server config
# ----------------------------
VLLM_GPU="${VLLM_GPU:-0,1}"
TRAIN_GPUS="${TRAIN_GPUS:-2,3,4,5,6,7}"

USE_VLLM="--use_vllm"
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
  OUTDIR="checkpoints/smoke_test"
else
  # Output dir
  OUTDIR="checkpoints/qwen3_8b_lang_rl_lora_r${LORA_R}_a${LORA_ALPHA}_d${LORA_DROPOUT}_lr${LR}_bsz${BSZ}_ga${GRAD_ACC}_g${NUM_GENERATIONS}_epochs${NUM_EPOCHS}_seed${SEED}_ddp${NUM_PROCESSES}_vllm"
fi
mkdir -p "${OUTDIR}"

# ----------------------------
# W&B
# ----------------------------
export WANDB_PROJECT="${WANDB_PROJECT:-webrm-rl}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-qwen3-8b-lang-grpo-lora-ddp-vllm}"

export TOKENIZERS_PARALLELISM=false

# ----------------------------
# Dependency setup
# ----------------------------
echo "Verifying dependencies..."

pip install -q \
  "transformers>=4.51.0" \
  "trl>=1.1.0" \
  "peft>=0.10.0" \
  "accelerate>=0.30.0" \
  "fsspec[http]>=2023.1.0,<=2025.3.0" \
  "numpy>=2,<2.3.0" \
  "vllm==0.18.0"

VLLM_PID=""
trap '[ -n "${VLLM_PID}" ] && { echo "Shutting down vLLM server (PID ${VLLM_PID})..."; kill "${VLLM_PID}" 2>/dev/null || true; }' EXIT

if [ -n "${USE_VLLM}" ]; then
  # ----------------------------
  # Kill any stale vLLM server processes
  # ----------------------------
  # Kill by name first (catches processes still loading, not yet bound to the port)
  pkill -9 -f "trl vllm-serve" 2>/dev/null || true
  # Kill by port (catches any other process squatting on the port)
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
    --max-model-len 12288 \
    --tensor-parallel-size 2 \
    --gpu-memory-utilization 0.90 \
    --enable-prefix-caching true \
    &
  VLLM_PID=$!
  echo "vLLM server PID: ${VLLM_PID}"

  # Wait for server to be ready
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
  --history_turns "${HISTORY_TURNS}" \
  --max_obs_chars "${MAX_OBS_CHARS}" \
  ${EXCLUDE_SOFT_NEG} \
  --learning_rate "${LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --max_grad_norm "${MAX_GRAD_NORM}" \
  --logging_steps "${LOG_EVERY_N}" \
  --report_to "${REPORT_TO}" \
  --save_strategy "${SAVE_STRATEGY}" \
  --output_dir "${OUTDIR}" \
  --seed "${SEED}" \
  ${USE_VLLM} \
  --vllm_server_host "${VLLM_SERVER_HOST}" \
  --vllm_server_port "${VLLM_SERVER_PORT}" \
  --vllm_server_timeout "${VLLM_SERVER_TIMEOUT}" \
  ${SMOKE_TEST:+--smoke_test}
