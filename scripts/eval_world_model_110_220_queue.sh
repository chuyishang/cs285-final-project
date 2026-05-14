#!/usr/bin/env bash
set -euo pipefail

cd /home/shang/VLAWebAgents

export PATH=/home/shang/VLAWebAgents/.venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
export TOKENIZERS_PARALLELISM=false
export WANDB_PROJECT="${WANDB_PROJECT:-webrm-eval}"

CHECKPOINTS="${CHECKPOINTS:-110 220}"
REQUIRED_GPUS="${REQUIRED_GPUS:-4}"
MIN_FREE_MEM_MIB="${MIN_FREE_MEM_MIB:-5000}"
MAX_FREE_UTIL="${MAX_FREE_UTIL:-20}"
POLL_SECONDS="${POLL_SECONDS:-60}"
BATCH_SIZE="${BATCH_SIZE:-4}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-2048}"
MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS:-8192}"
MAX_OBS_CHARS="${MAX_OBS_CHARS:-8000}"
HISTORY_TURNS="${HISTORY_TURNS:-4}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4o}"

DATASET="${DATASET:-/scratch/current/shang/go-browse-wa-raw/grouped_graph_format_neg2_pairwise_rel_time_safe_dedup/splits/task_80_20_seed42/val.jsonl}"
DATASET_SPLIT="${DATASET_SPLIT:-train}"
MODEL_ROOT="${MODEL_ROOT:-checkpoints/qwen3-8b-go-browse-sft-full-32768-liger}"
OUT_ROOT="${OUT_ROOT:-eval_results}"

timestamp() {
  date -Is
}

free_gpus() {
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits \
    | awk -F, -v max_mem="${MIN_FREE_MEM_MIB}" -v max_util="${MAX_FREE_UTIL}" '
        {
          gsub(/ /, "", $1);
          gsub(/ /, "", $2);
          gsub(/ /, "", $3);
          if (($2 + 0) < (max_mem + 0) && ($3 + 0) <= (max_util + 0)) {
            print $1;
          }
        }'
}

wait_for_gpus() {
  local free
  while true; do
    mapfile -t free < <(free_gpus)
    echo "[$(timestamp)] free GPUs: ${free[*]:-(none)}; need ${REQUIRED_GPUS}" >&2
    if [ "${#free[@]}" -ge "${REQUIRED_GPUS}" ]; then
      local chosen=("${free[@]:0:${REQUIRED_GPUS}}")
      local joined
      joined=$(IFS=,; echo "${chosen[*]}")
      echo "${joined}"
      return
    fi
    sleep "${POLL_SECONDS}"
  done
}

has_completed_result() {
  local ckpt="$1"
  local outdir="${OUT_ROOT}/sft_checkpoint_${ckpt}_generative_d5"
  find "${outdir}" -maxdepth 1 -type f -name 'generative_*.json' -size +0c 2>/dev/null | grep -q .
}

run_checkpoint() {
  local ckpt="$1"
  local devices="$2"
  local outdir="${OUT_ROOT}/sft_checkpoint_${ckpt}_generative_d5"

  mkdir -p "${outdir}"

  if has_completed_result "${ckpt}"; then
    echo "[$(timestamp)] checkpoint-${ckpt}: completed result already exists in ${outdir}; skipping"
    return
  fi

  echo "[$(timestamp)] checkpoint-${ckpt}: launching on CUDA_VISIBLE_DEVICES=${devices}"
  CUDA_VISIBLE_DEVICES="${devices}" \
  NUM_GPUS="${REQUIRED_GPUS}" \
  BATCH_SIZE="${BATCH_SIZE}" \
  MAX_NEW_TOKENS="${MAX_NEW_TOKENS}" \
  MAX_PROMPT_TOKENS="${MAX_PROMPT_TOKENS}" \
  MAX_OBS_CHARS="${MAX_OBS_CHARS}" \
  HISTORY_TURNS="${HISTORY_TURNS}" \
  DATASET="${DATASET}" \
  DATASET_SPLIT="${DATASET_SPLIT}" \
  JUDGE_MODEL="${JUDGE_MODEL}" \
  MODEL_NAME="${MODEL_ROOT}/checkpoint-${ckpt}" \
  OUTDIR="${outdir}" \
  WANDB_RUN_NAME="checkpoint-${ckpt}-generative-relaunch" \
  /bin/bash scripts/eval_world_model.sh
}

echo "[$(timestamp)] queue starting: checkpoints=${CHECKPOINTS}; required_gpus=${REQUIRED_GPUS}; batch_size=${BATCH_SIZE}"
devices="$(wait_for_gpus)"
echo "[$(timestamp)] using GPUs: ${devices}"

for ckpt in ${CHECKPOINTS}; do
  run_checkpoint "${ckpt}" "${devices}"
done

echo "[$(timestamp)] queue complete"
