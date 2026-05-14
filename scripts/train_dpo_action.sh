#!/usr/bin/env bash
set -euo pipefail

SCRIPT="./src/dpo_trainer_action.py"

DATASET_NAME="${DATASET_NAME:-/scratch/2026_04/shang/go-browse-wa-raw/action_rm_pairwise_neg4_safe_no_soft/train.jsonl}"
EVAL_DATASET_NAME="${EVAL_DATASET_NAME:-/scratch/2026_04/shang/go-browse-wa-raw/action_rm_pairwise_neg4_safe_no_soft/eval.jsonl}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-4B}"
ATTN_IMPL="${ATTN_IMPL:-sdpa}"

TRAINING_MODE="${TRAINING_MODE:-lora}"
LORA_R="${LORA_R:-64}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_DROPOUT="${LORA_DROPOUT:-0.05}"

PRECISION="${PRECISION:-bf16}"
GRAD_CHECKPOINTING="${GRAD_CHECKPOINTING:---grad_checkpointing}"

NUM_EPOCHS="${NUM_EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:-}"
LR="${LR:-5e-6}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
BETA="${BETA:-0.1}"

BSZ="${BSZ:-1}"
EVAL_BSZ="${EVAL_BSZ:-1}"
GRAD_ACC="${GRAD_ACC:-8}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
MAX_LENGTH="${MAX_LENGTH:-8448}"
MAX_OBS_CHARS="${MAX_OBS_CHARS:-6000}"

REPORT_TO="${REPORT_TO:-wandb}"
SAVE_STRATEGY="${SAVE_STRATEGY:-epoch}"
EVAL_STRATEGY="${EVAL_STRATEGY:-epoch}"
LOG_EVERY_N="${LOG_EVERY_N:-10}"
SEED="${SEED:-42}"
SKIP_FINAL_SAVE="${SKIP_FINAL_SAVE:-}"

TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
MASTER_PORT="${MASTER_PORT:-29503}"

OUTDIR="${OUTDIR:-checkpoints/qwen3_4b_action_dpo_lora_r${LORA_R}_lr${LR}_beta${BETA}_seed${SEED}}"
mkdir -p "${OUTDIR}"

export WANDB_PROJECT="${WANDB_PROJECT:-webrm-rl}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-qwen3-4b-action-dpo-answer-lora}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "TRAIN_GPUS=${TRAIN_GPUS}"
echo "NUM_PROCESSES=${NUM_PROCESSES}"
echo "OUTDIR=${OUTDIR}"

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" accelerate launch \
  --num_processes "${NUM_PROCESSES}" \
  --main_process_port "${MASTER_PORT}" \
  "${SCRIPT}" \
  --dataset_name "${DATASET_NAME}" \
  --dataset_split train \
  --eval_dataset_name "${EVAL_DATASET_NAME}" \
  --eval_dataset_split train \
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
  --per_device_eval_batch_size "${EVAL_BSZ}" \
  --gradient_accumulation_steps "${GRAD_ACC}" \
  --max_prompt_length "${MAX_PROMPT_LENGTH}" \
  --max_length "${MAX_LENGTH}" \
  --max_obs_chars "${MAX_OBS_CHARS}" \
  --beta "${BETA}" \
  --learning_rate "${LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --max_grad_norm "${MAX_GRAD_NORM}" \
  --logging_steps "${LOG_EVERY_N}" \
  --report_to "${REPORT_TO}" \
  --eval_strategy "${EVAL_STRATEGY}" \
  --save_strategy "${SAVE_STRATEGY}" \
  --save_safetensors \
  --output_dir "${OUTDIR}" \
  --seed "${SEED}" \
  ${SKIP_FINAL_SAVE:+--skip_final_save}
