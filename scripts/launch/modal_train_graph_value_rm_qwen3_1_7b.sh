#!/usr/bin/env bash
set -euo pipefail

RUN_NAME="${RUN_NAME:-qwen3-1.7b-graph-value-rm-neg4-transition-gamma095}"
MODAL_GPU="${MODAL_GPU:-A100-80GB}"

modal run scripts/modal_train_go_browse_graph_value_rm.py \
  --run-name "$RUN_NAME" \
  --model-name "${MODEL_NAME:-Qwen/Qwen3-1.7B}" \
  --reward-input-mode "${REWARD_INPUT_MODE:-transition}" \
  --discount-gamma "${DISCOUNT_GAMMA:-0.95}" \
  --target-temperature "${TARGET_TEMPERATURE:-0.1}" \
  --hard-ce-weight "${HARD_CE_WEIGHT:-0.0}" \
  --max-soft-negatives "${MAX_SOFT_NEGATIVES:--1}" \
  --soft-negative-value-mode "${SOFT_NEGATIVE_VALUE_MODE:-zero}" \
  --max-current-obs-chars "${MAX_CURRENT_OBS_CHARS:-4000}" \
  --max-next-obs-chars "${MAX_NEXT_OBS_CHARS:-4000}" \
  --max-length "${MAX_LENGTH:-8192}" \
  --num-train-epochs "${NUM_TRAIN_EPOCHS:-3}" \
  --learning-rate "${LEARNING_RATE:-2e-4}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-8}" \
  --lora-r "${LORA_R:-32}" \
  --lora-alpha "${LORA_ALPHA:-64}" \
  --report-to "${REPORT_TO:-none}" \
  --wandb-mode "${WANDB_MODE:-disabled}" \
  ${DRY_RUN:+--dry-run} \
  ${DETACH:+--detach}
