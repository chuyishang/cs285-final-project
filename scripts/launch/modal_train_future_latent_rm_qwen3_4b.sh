#!/usr/bin/env bash
set -euo pipefail

RUN_NAME="${RUN_NAME:-qwen3-4b-future-latent-rm-neg4-no-url}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
LATENT_CACHE_DIR="${LATENT_CACHE_DIR:-/mnt/go-browse-wa-raw-text/2026_04/shang/go-browse-wa-raw/world_model_latents/qwen3-8b-lang-rl-lora-1760steps_prompt_last}"

uvx --from modal modal run scripts/modal_train_go_browse_listwise_rm.py \
  --run-name "${RUN_NAME}" \
  --model-name "${MODEL_NAME}" \
  --reward-input-mode future_latent \
  --latent-cache-dir "${LATENT_CACHE_DIR}" \
  --wandb-project go-browse-rm \
  --wandb-group listwise-rm \
  --wandb-entity chuyishang \
  --wandb-tags go-browse,listwise-rm,qwen3,modal,future-latent \
  --max-current-obs-chars 4000 \
  --max-next-obs-chars 0 \
  --max-length 8192 \
  --gradient-accumulation-steps 8 \
  --learning-rate 2e-4 \
  --lora-r 32 \
  --lora-alpha 64
