#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../.."

mkdir -p logs eval_results/go_browse_world_model

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

RUN_NAME="${RUN_NAME:-qwen3-8b-next-state-dpo-grouped-compact4096}"
OUTDIR="${OUTDIR:-checkpoints/${RUN_NAME}}"
LOG="${LOG:-logs/${RUN_NAME}_$(date +%Y%m%d_%H%M%S).log}"

TRAIN_DATASET="${TRAIN_DATASET:-/scratch/2026_04/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/train.jsonl}"
EVAL_DATASET="${EVAL_DATASET:-/scratch/2026_04/shang/go-browse-wa-raw/grouped_graph_format_neg4_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/val.jsonl}"
MODEL_NAME="${MODEL_NAME:-checkpoints/qwen3-8b-go-browse-sft-full-32768-liger/checkpoint-330}"

TRAIN_GPUS="${TRAIN_GPUS:-0,1,2,3}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
MASTER_PORT="${MASTER_PORT:-29531}"

NUM_EPOCHS="${NUM_EPOCHS:-1}"
MAX_STEPS="${MAX_STEPS:-}"
BSZ="${BSZ:-1}"
EVAL_BSZ="${EVAL_BSZ:-1}"
GRAD_ACC="${GRAD_ACC:-4}"
LR="${LR:-5e-6}"
BETA="${BETA:-0.1}"

HISTORY_TURNS="${HISTORY_TURNS:-4}"
STATE_SOURCE="${STATE_SOURCE:-raw}"
STATE_REPR="${STATE_REPR:-compact}"
MAX_OBS_CHARS="${MAX_OBS_CHARS:-4096}"
MAX_NEXT_OBS_CHARS="${MAX_NEXT_OBS_CHARS:-4096}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-4096}"
MAX_COMPLETION_LENGTH="${MAX_COMPLETION_LENGTH:-4096}"
MAX_LENGTH="${MAX_LENGTH:-8192}"
PRECOMPUTE_REF_LOG_PROBS="${PRECOMPUTE_REF_LOG_PROBS:-1}"
PRECOMPUTE_REF_BATCH_SIZE="${PRECOMPUTE_REF_BATCH_SIZE:-}"

REPORT_TO="${REPORT_TO:-wandb}"
WANDB_PROJECT="${WANDB_PROJECT:-go-browse-dpo}"
WANDB_RUN_NAME="${WANDB_RUN_NAME:-${RUN_NAME}}"
WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-next-state-dpo-grouped}"
WANDB_TAGS="${WANDB_TAGS:-go-browse,next-state,dpo,grouped,qwen3,8b,d4}"

NEGATIVE_TYPE_WEIGHTS="${NEGATIVE_TYPE_WEIGHTS:-}"

EVAL_MODE="${EVAL_MODE:-generative}"
EVAL_MAX_EXAMPLES="${EVAL_MAX_EXAMPLES:-0}"
EVAL_MAX_NEXT_OBS_CHARS="${EVAL_MAX_NEXT_OBS_CHARS:-1200}"
EVAL_MAX_NEW_TOKENS="${EVAL_MAX_NEW_TOKENS:-1024}"
EVAL_MAX_PROMPT_TOKENS="${EVAL_MAX_PROMPT_TOKENS:-4096}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4o}"
EVAL_OUTPUT="${EVAL_OUTPUT:-eval_results/go_browse_world_model/${RUN_NAME}_${EVAL_MODE}.json}"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_PROJECT WANDB_RUN_NAME WANDB_RUN_GROUP WANDB_TAGS

exec > >(tee -a "${LOG}") 2>&1

echo "[start] $(date -Is)"
echo "[run] ${RUN_NAME}"
echo "[log] ${LOG}"
echo "[train_gpus] ${TRAIN_GPUS}"
echo "[outdir] ${OUTDIR}"
echo "[train_dataset] ${TRAIN_DATASET}"
echo "[eval_dataset] ${EVAL_DATASET}"

WEIGHT_ARGS=()
if [ -n "${NEGATIVE_TYPE_WEIGHTS}" ]; then
  WEIGHT_ARGS+=(--negative_type_weights "${NEGATIVE_TYPE_WEIGHTS}")
  echo "[negative_type_weights] ${NEGATIVE_TYPE_WEIGHTS}"
fi

DPO_EXTRA_ARGS=("${WEIGHT_ARGS[@]}")
if [ "${PRECOMPUTE_REF_LOG_PROBS}" = "1" ] || [ "${PRECOMPUTE_REF_LOG_PROBS}" = "true" ]; then
  DPO_EXTRA_ARGS+=(--precompute_ref_log_probs)
  echo "[precompute_ref_log_probs] enabled"
fi
if [ -n "${PRECOMPUTE_REF_BATCH_SIZE}" ]; then
  DPO_EXTRA_ARGS+=(--precompute_ref_batch_size "${PRECOMPUTE_REF_BATCH_SIZE}")
  echo "[precompute_ref_batch_size] ${PRECOMPUTE_REF_BATCH_SIZE}"
fi

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" .venv/bin/accelerate launch \
  --num_processes "${NUM_PROCESSES}" \
  --main_process_port "${MASTER_PORT}" \
  src/dpo_trainer_next_state.py \
  --dataset_name "${TRAIN_DATASET}" \
  --dataset_split train \
  --eval_dataset_name "${EVAL_DATASET}" \
  --eval_dataset_split train \
  --model_name "${MODEL_NAME}" \
  --attn_impl sdpa \
  --precision bf16 \
  --grad_checkpointing \
  ${MAX_STEPS:+--max_steps "${MAX_STEPS}"} \
  --num_train_epochs "${NUM_EPOCHS}" \
  --per_device_train_batch_size "${BSZ}" \
  --per_device_eval_batch_size "${EVAL_BSZ}" \
  --gradient_accumulation_steps "${GRAD_ACC}" \
  --learning_rate "${LR}" \
  --beta "${BETA}" \
  --history_turns "${HISTORY_TURNS}" \
  --state_source "${STATE_SOURCE}" \
  --state_repr "${STATE_REPR}" \
  --max_obs_chars "${MAX_OBS_CHARS}" \
  --max_next_obs_chars "${MAX_NEXT_OBS_CHARS}" \
  --max_prompt_length "${MAX_PROMPT_LENGTH}" \
  --max_completion_length "${MAX_COMPLETION_LENGTH}" \
  --max_length "${MAX_LENGTH}" \
  --logging_steps 1 \
  --eval_strategy no \
  --save_strategy epoch \
  --save_total_limit 1 \
  --save_safetensors \
  --save_only_model \
  --report_to "${REPORT_TO}" \
  --output_dir "${OUTDIR}" \
  --seed 42 \
  "${DPO_EXTRA_ARGS[@]}"

echo "[train-done] $(date -Is)"
echo "[eval_output] ${EVAL_OUTPUT}"

EVAL_ARGS=()
if [ "${EVAL_MAX_EXAMPLES}" != "0" ]; then
  EVAL_ARGS+=(--max_examples "${EVAL_MAX_EXAMPLES}")
fi

CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" .venv/bin/python src/eval_world_model.py \
  --dataset "${EVAL_DATASET}" \
  --dataset_split train \
  --eval_mode "${EVAL_MODE}" \
  --model_backend hf \
  --model_name "${OUTDIR}" \
  --state_source "${STATE_SOURCE}" \
  --state_repr "${STATE_REPR}" \
  --history_turns "${HISTORY_TURNS}" \
  --max_obs_chars "${MAX_OBS_CHARS}" \
  --max_next_obs_chars "${EVAL_MAX_NEXT_OBS_CHARS}" \
  --max_new_tokens "${EVAL_MAX_NEW_TOKENS}" \
  --max_prompt_tokens "${EVAL_MAX_PROMPT_TOKENS}" \
  --output_file "${EVAL_OUTPUT}" \
  --batch_size 1 \
  --num_gpus "${NUM_PROCESSES}" \
  --judge_model "${JUDGE_MODEL}" \
  --sanity_check_n 2 \
  "${EVAL_ARGS[@]}"

echo "[done] $(date -Is)"
