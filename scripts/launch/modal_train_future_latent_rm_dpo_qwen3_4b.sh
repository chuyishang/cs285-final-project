#!/usr/bin/env bash
set -euo pipefail

RUN_NAME="${RUN_NAME:-qwen3-4b-future-latent-rm-dpo-next-state-compact4096-no-url}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
LATENT_CACHE_DIR="${LATENT_CACHE_DIR:-/mnt/go-browse-wa-raw-text/2026_04/shang/go-browse-wa-raw/world_model_latents/qwen3-8b-next-state-dpo-from-sft330-compact4096_prompt_last}"
MODAL_GPU="${MODAL_GPU:-A100-80GB}"
export MODAL_GPU

uvx --from modal modal run scripts/modal_train_go_browse_listwise_rm.py \
  --run-name "${RUN_NAME}" \
  --model-name "${MODEL_NAME}" \
  --reward-input-mode future_latent \
  --latent-cache-dir "${LATENT_CACHE_DIR}" \
  --wandb-project go-browse-rm \
  --wandb-group listwise-rm \
  --wandb-entity "${WANDB_ENTITY:-chuyishang}" \
  --wandb-tags go-browse,listwise-rm,qwen3,modal,future-latent,dpo-world-model \
  --max-current-obs-chars 4000 \
  --max-next-obs-chars 0 \
  --max-length 8192 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-4 \
  --lora-r 32 \
  --lora-alpha 64 \
  ${DRY_RUN:+--dry-run} \
  ${DETACH:+--detach}
