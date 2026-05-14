#!/usr/bin/env bash
set -euo pipefail

cd /home/shang/VLAWebAgents

export PATH=/home/shang/VLAWebAgents/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

echo "[$(date -Is)] Waiting for physical GPU 5 to become free..."

while true; do
  stats=$(nvidia-smi --id=5 --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  mem=$(printf "%s" "$stats" | awk -F, '{gsub(/ /, "", $1); print $1}')
  util=$(printf "%s" "$stats" | awk -F, '{gsub(/ /, "", $2); print $2}')
  echo "[$(date -Is)] gpu5 memory_used=${mem}MiB utilization=${util}%"

  if [ "$mem" -lt 5000 ] && [ "$util" -lt 20 ]; then
    break
  fi

  sleep 60
done

echo "[$(date -Is)] Starting evals on physical GPU 5"

export CUDA_VISIBLE_DEVICES=5
export NUM_GPUS=1
export BATCH_SIZE=1
export WANDB_PROJECT=webrm-eval

MODEL_NAME=checkpoints/qwen3-8b-go-browse-sft-full-32768-liger/checkpoint-110 \
OUTDIR=eval_results/sft_checkpoint_110_generative_d5 \
WANDB_RUN_NAME=checkpoint-110-generative-d5 \
/bin/bash scripts/eval_world_model.sh

MODEL_NAME=checkpoints/qwen3-8b-go-browse-sft-full-32768-liger/checkpoint-220 \
OUTDIR=eval_results/sft_checkpoint_220_generative_d5 \
WANDB_RUN_NAME=checkpoint-220-generative-d5 \
/bin/bash scripts/eval_world_model.sh

echo "[$(date -Is)] Completed device-5 eval queue"
