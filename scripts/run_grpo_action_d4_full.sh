#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs

LOG="${LOG:-logs/grpo_action_d4_full_$(date +%Y%m%d_%H%M%S).log}"
GPU_MEMORY_READY_MIB="${GPU_MEMORY_READY_MIB:-8000}"
GPU_WAIT_SECONDS="${GPU_WAIT_SECONDS:-300}"

exec > >(tee -a "${LOG}") 2>&1

echo "[start] $(date -Is)"
echo "[log] ${LOG}"
echo "[mode] waiting for all GPUs to have <= ${GPU_MEMORY_READY_MIB} MiB used"

while true; do
  if nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits \
    | awk -v threshold="${GPU_MEMORY_READY_MIB}" 'BEGIN { ok=1 } { if ($1 > threshold) ok=0 } END { exit ok ? 0 : 1 }'; then
    echo "[gpu-ready] $(date -Is)"
    nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
    break
  fi

  echo "[gpu-wait] $(date -Is)"
  nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits
  sleep "${GPU_WAIT_SECONDS}"
done

PATH="/home/shang/VLAWebAgents/.venv/bin:${PATH}" \
SKIP_DEP_INSTALL=1 \
USE_VLLM= \
TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3,4,5,6,7}" \
NUM_PROCESSES="${NUM_PROCESSES:-8}" \
MASTER_PORT="${MASTER_PORT:-29547}" \
NUM_GENERATIONS="${NUM_GENERATIONS:-8}" \
BSZ="${BSZ:-1}" \
GRAD_ACC="${GRAD_ACC:-4}" \
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}" \
MAX_OBS_CHARS="${MAX_OBS_CHARS:-6000}" \
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-96}" \
SANITY_LOG_EXAMPLES=0 \
WANDB_PROJECT="${WANDB_PROJECT:-webrm-rl}" \
WANDB_RUN_NAME="${WANDB_RUN_NAME:-qwen3-4b-action-grpo-short-d4-full-no-vllm}" \
bash scripts/train_rl_action.sh
