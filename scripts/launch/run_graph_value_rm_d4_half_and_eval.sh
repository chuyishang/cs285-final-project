#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

RUN_NAME="${RUN_NAME:-qwen3-4b-graph-value-rm-transition-d4half-gamma095}"
TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3}"
EVAL_GPUS="${EVAL_GPUS:-0}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
MASTER_PORT="${MASTER_PORT:-29573}"

TRAIN_PATH="${TRAIN_PATH:-/scratch/2026_04/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/train.jsonl}"
EVAL_PATH="${EVAL_PATH:-/scratch/2026_04/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/val.jsonl}"
PREFERENCE_TREE_DIR="${PREFERENCE_TREE_DIR:-/scratch/2026_04/shang/go-browse-wa-raw/preference_trees_rel_time_norm}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
OUTPUT_DIR="${OUTPUT_DIR:-checkpoints/${RUN_NAME}}"
EVAL_OUTPUT_DIR="${EVAL_OUTPUT_DIR:-eval_results/go_browse_graph_value_rm/${RUN_NAME}}"

NUM_EPOCHS="${NUM_EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:-}"
BSZ="${BSZ:-1}"
EVAL_BSZ="${EVAL_BSZ:-1}"
GRAD_ACC="${GRAD_ACC:-8}"
LR="${LR:-2e-4}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-64}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
MAX_CURRENT_OBS_CHARS="${MAX_CURRENT_OBS_CHARS:-4000}"
MAX_NEXT_OBS_CHARS="${MAX_NEXT_OBS_CHARS:-4000}"
DISCOUNT_GAMMA="${DISCOUNT_GAMMA:-0.95}"
TARGET_TEMPERATURE="${TARGET_TEMPERATURE:-0.1}"
HARD_CE_WEIGHT="${HARD_CE_WEIGHT:-0.0}"
MAX_SOFT_NEGATIVES="${MAX_SOFT_NEGATIVES:--1}"
REPORT_TO="${REPORT_TO:-none}"
WANDB_MODE="${WANDB_MODE:-disabled}"
WANDB_PROJECT="${WANDB_PROJECT:-go-browse-rm}"
WANDB_GROUP="${WANDB_GROUP:-graph-value-rm}"
WANDB_ENTITY="${WANDB_ENTITY:-chuyishang}"
WANDB_TAGS="${WANDB_TAGS:-go-browse,graph-value-rm,qwen3,d4}"

mkdir -p logs "${OUTPUT_DIR}" "${EVAL_OUTPUT_DIR}"
LOG="${LOG:-logs/${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log}"

exec > >(tee -a "${LOG}") 2>&1

echo "[start] $(date -Is)"
echo "[log] ${LOG}"
echo "[run_name] ${RUN_NAME}"
echo "[train_gpus] ${TRAIN_GPUS}"
echo "[eval_gpus] ${EVAL_GPUS}"
echo "[output_dir] ${OUTPUT_DIR}"
echo "[eval_output_dir] ${EVAL_OUTPUT_DIR}"
echo "[preference_tree_dir] ${PREFERENCE_TREE_DIR}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" uv run --no-sync accelerate launch \
  --num_processes "${NUM_PROCESSES}" \
  --main_process_port "${MASTER_PORT}" \
  scripts/train_go_browse_graph_value_rm.py \
  --train_path "${TRAIN_PATH}" \
  --eval_path "${EVAL_PATH}" \
  --preference_tree_dir "${PREFERENCE_TREE_DIR}" \
  --output_dir "${OUTPUT_DIR}" \
  --model_name "${MODEL_NAME}" \
  --reward_input_mode transition \
  --max_current_obs_chars "${MAX_CURRENT_OBS_CHARS}" \
  --max_next_obs_chars "${MAX_NEXT_OBS_CHARS}" \
  --max_length "${MAX_LENGTH}" \
  --max_soft_negatives "${MAX_SOFT_NEGATIVES}" \
  --soft_negative_value_mode zero \
  --discount_gamma "${DISCOUNT_GAMMA}" \
  --target_temperature "${TARGET_TEMPERATURE}" \
  --hard_ce_weight "${HARD_CE_WEIGHT}" \
  --num_train_epochs "${NUM_EPOCHS}" \
  ${MAX_STEPS:+--max_steps "${MAX_STEPS}"} \
  --per_device_train_batch_size "${BSZ}" \
  --per_device_eval_batch_size "${EVAL_BSZ}" \
  --gradient_accumulation_steps "${GRAD_ACC}" \
  --learning_rate "${LR}" \
  --lora_r "${LORA_R}" \
  --lora_alpha "${LORA_ALPHA}" \
  --report_to "${REPORT_TO}" \
  --wandb_project "${WANDB_PROJECT}" \
  --wandb_run_name "${RUN_NAME}" \
  --wandb_group "${WANDB_GROUP}" \
  --wandb_entity "${WANDB_ENTITY}" \
  --wandb_tags "${WANDB_TAGS}" \
  --wandb_mode "${WANDB_MODE}" \
  --no-gradient_checkpointing \
  --eval_strategy epoch \
  --save_strategy epoch \
  --save_total_limit 2

echo "[train-finished] $(date -Is)"

CUDA_VISIBLE_DEVICES="${EVAL_GPUS}" uv run --no-sync python scripts/eval_go_browse_reward_model.py \
  --eval_path "${EVAL_PATH}" \
  --checkpoint_dir "${OUTPUT_DIR}" \
  --output_dir "${EVAL_OUTPUT_DIR}" \
  --model_name "${MODEL_NAME}" \
  --reward_input_mode transition \
  --max_current_obs_chars "${MAX_CURRENT_OBS_CHARS}" \
  --max_next_obs_chars "${MAX_NEXT_OBS_CHARS}" \
  --max_length "${MAX_LENGTH}" \
  --max_soft_negatives "${MAX_SOFT_NEGATIVES}" \
  --per_device_eval_batch_size "${EVAL_BSZ}" \
  --no-gpt_judge

echo "[eval-finished] $(date -Is)"
