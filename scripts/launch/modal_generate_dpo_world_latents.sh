#!/usr/bin/env bash
set -euo pipefail

MODEL_NAME="${MODEL_NAME:-/scratch/current/shang/checkpoints/qwen3-8b-next-state-dpo-from-sft330-compact4096}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/go-browse-wa-raw-text/2026_04/shang/go-browse-wa-raw/world_model_latents/qwen3-8b-next-state-dpo-from-sft330-compact4096_prompt_last}"
TRAIN_PATH="${TRAIN_PATH:-/mnt/go-browse-wa-raw-text/2026_04/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/train.jsonl}"
EVAL_PATH="${EVAL_PATH:-/mnt/go-browse-wa-raw-text/2026_04/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/val.jsonl}"
MODAL_GPU="${MODAL_GPU:-A100-80GB}"
export MODAL_GPU

uvx --from modal modal run scripts/modal_generate_go_browse_world_model_latents.py \
  --train-path "${TRAIN_PATH}" \
  --eval-path "${EVAL_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --model-name "${MODEL_NAME}" \
  --axtree-field obs \
  --history-turns -1 \
  --max-obs-chars 8000 \
  --max-prompt-tokens 8192 \
  --batch-size "${BATCH_SIZE:-1}" \
  --shard-size "${SHARD_SIZE:-1024}" \
  --precision bf16 \
  --attn-impl sdpa \
  --no-enable-thinking \
  --no-l2-normalize \
  --no-include-no-action \
  ${OVERWRITE:+--overwrite} \
  ${DRY_RUN:+--dry-run} \
  ${DETACH:+--detach}
