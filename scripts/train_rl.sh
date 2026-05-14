#!/usr/bin/env bash
set -euo pipefail

# ----------------------------
# User config
# ----------------------------
SCRIPT="./src/rl_trainer.py"

DATASET_NAME="rl_dataset/data"
DATASET_SPLIT="train"
DATASET_SUBSET=""

MODEL_NAME="Qwen/Qwen3-VL-4B-Instruct"
ATTN_IMPL="flash_attention_2"

TRAINING_MODE="lora"

# LoRA hyperparams
LORA_R=64
LORA_ALPHA=32
LORA_DROPOUT=0.05

# Precision / speed
PRECISION="bf16"

GRAD_CHECKPOINTING="--grad_checkpointing"

NUM_EPOCHS=3
MAX_STEPS=""  # set to override NUM_EPOCHS for a short debug run (e.g. MAX_STEPS=50)

LR="9e-6"
WEIGHT_DECAY="0.01"
MAX_GRAD_NORM="1.0"

LOG_EVERY_N=1
BSZ=1   # ppo_micro_batch_size_per_gpu from verl config
GRAD_ACC=8

# GRPO-specific
NUM_GENERATIONS=8           # actor_rollout_ref.rollout.n
MAX_COMPLETION_LENGTH=1024  # data.max_response_length
MAX_PROMPT_LENGTH=7168      # data.max_prompt_length
TEMPERATURE=1.0
BETA=0.01

REPORT_TO="wandb"
SAVE_STRATEGY="no"

SEED=42

# ----------------------------
# vLLM server config
# ----------------------------
# GPU layout: VLLM_GPU is dedicated to inference; TRAIN_GPUS are for DDP training.
VLLM_GPU="${VLLM_GPU:-0}"
TRAIN_GPUS="${TRAIN_GPUS:-1,2,3,6,7}"

USE_VLLM="--use_vllm"
VLLM_SERVER_HOST="0.0.0.0"
VLLM_SERVER_PORT="${VLLM_SERVER_PORT:-8000}"
VLLM_SERVER_TIMEOUT=300

# ----------------------------
# Accelerate / DDP config
# ----------------------------
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NUM_PROCESSES="${NUM_PROCESSES:-4}"   # one per training GPU

MASTER_PORT="${MASTER_PORT:-29502}"

# Output dir
OUTDIR="checkpoints/qwen3vl4b_rl_lora_r${LORA_R}_a${LORA_ALPHA}_d${LORA_DROPOUT}_lr${LR}_bsz${BSZ}_ga${GRAD_ACC}_g${NUM_GENERATIONS}_epochs${NUM_EPOCHS}_seed${SEED}_ddp${NUM_PROCESSES}_vllm"
mkdir -p "${OUTDIR}"

# ----------------------------
# W&B
# ----------------------------
export WANDB_PROJECT="${WANDB_PROJECT:-webrm-rl}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-qwen3vl4b-grpo-lora-ddp-vllm}"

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
  "liger-kernel" \
  "vllm==0.18.0"

pip install -q torchvision

# ----------------------------
# Start vLLM server on dedicated GPU
# ----------------------------
echo "Starting vLLM server on GPU ${VLLM_GPU} at port ${VLLM_SERVER_PORT}..."

CUDA_VISIBLE_DEVICES="${VLLM_GPU}" PYTORCH_CUDA_ALLOC_CONF="" trl vllm-serve --model "${MODEL_NAME}" \
  --port "${VLLM_SERVER_PORT}" \
  --host "${VLLM_SERVER_HOST}" \
  --dtype bfloat16 \
  --max-model-len "${MAX_PROMPT_LENGTH}" \
  --tensor-parallel-size 1 \
  --gpu-memory-utilization 0.90 \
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
  if [ "$i" -eq 60 ]; then
    echo "ERROR: vLLM server did not start within 60 seconds." >&2
    kill "${VLLM_PID}" 2>/dev/null || true
    exit 1
  fi
  sleep 5
done

# Ensure vLLM server is killed when this script exits
trap 'echo "Shutting down vLLM server (PID ${VLLM_PID})..."; kill "${VLLM_PID}" 2>/dev/null || true' EXIT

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
  --vllm_server_timeout "${VLLM_SERVER_TIMEOUT}"
