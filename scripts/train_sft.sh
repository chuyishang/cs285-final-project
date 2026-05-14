#!/usr/bin/env bash
set -euo pipefail

source /proj/mmfm/anish/miniforge3/etc/profile.d/conda.sh
echo "Start of Qwen3.5-SFT"
conda activate Qwen3.5-SFT
CUDA_DEVICES="0,1,2,3,4,5,6,7,8"
# ----------------------------
# User config
# ----------------------------
SCRIPT="../src/new_sft_trainer.py"

DATASET_NAME="/proj/mmfm/anish/WORLD-REWARD-MODELS/VLAWebAgents/reward_model/reward_model/anish_world_model_data/world_model_trl_dataset"
DATASET_SPLIT="train"
DATASET_SUBSET="" 

MODEL_NAME="/proj/mmfm/anish/models/Qwen3-VL-4B-Instruct/"
ATTN_IMPL="flash_attention_2"

TRAINING_MODE="lora"

# LoRA hyperparams
LORA_R=64
LORA_ALPHA=32
LORA_DROPOUT=0.05

# Precision / speed
PRECISION="bf16"

GRAD_CHECKPOINTING="--grad_checkpointing"

NUM_EPOCHS=5
#MAX_STEPS=50  # uncomment to override NUM_EPOCHS for a short debug run

LR="2e-4"
WEIGHT_DECAY="0.01"
MAX_GRAD_NORM="1.0"

LOG_EVERY_N=1
BSZ=1
GRAD_ACC=2

REPORT_TO="wandb"
SAVE_STRATEGY="no"

SEED=42

# ----------------------------
# Accelerate / DDP config
# ----------------------------
CUDA_DEVICES="${CUDA_DEVICES:-4,5,6,7}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

NUM_PROCESSES="${NUM_PROCESSES:-4}"

MASTER_PORT="${MASTER_PORT:-29501}"

# Output dir
OUTDIR="checkpoints/qwen3vl8b_world_model_lora_r${LORA_R}_a${LORA_ALPHA}_d${LORA_DROPOUT}_lr${LR}_bsz${BSZ}_ga${GRAD_ACC}_epochs${NUM_EPOCHS}_seed${SEED}_ddp${NUM_PROCESSES}"
mkdir -p "${OUTDIR}"

# ----------------------------
# W&B
# ----------------------------
export WANDB_PROJECT="${WANDB_PROJECT:-world-model-sft}"
export WANDB_RUN_NAME="${WANDB_RUN_NAME:-qwen3vl4b-lora-ddp-world-model}"

export TOKENIZERS_PARALLELISM=false

# ----------------------------
# Dependency setup
# ----------------------------
echo "Verifyingg dependencies..."

# transformers >= 4.51.0 required for Qwen3-VL; pin fsspec/numpy to avoid conflicts
pip install -q \
  "transformers>=4.51.0" \
  "trl>=0.8.6" \
  "peft>=0.10.0" \
  "accelerate>=0.30.0" \
  "fsspec[http]>=2023.1.0,<=2025.3.0" \
  "numpy>=2,<2.3.0" \
  "liger-kernel"

pip install -q torchvision

echo "CUDA_DEVICES=${CUDA_DEVICES}"
echo "NUM_PROCESSES=${NUM_PROCESSES}"
echo "OUTDIR=${OUTDIR}"

# ----------------------------
# Run (Accelerate DDP)
# ----------------------------
accelerate launch \
  --num_processes "${NUM_PROCESSES}" \
  --gpu_ids "${CUDA_DEVICES}" \
  --main_process_port "${MASTER_PORT}" \
  "${SCRIPT}" \
  --dataset_name "${DATASET_NAME}" \
  ${DATASET_SUBSET:+--dataset_subset "${DATASET_SUBSET}"} \
  --dataset_split "${DATASET_SPLIT}" \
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
  --gradient_accumulation_steps "${GRAD_ACC}" \
  --learning_rate "${LR}" \
  --weight_decay "${WEIGHT_DECAY}" \
  --max_grad_norm "${MAX_GRAD_NORM}" \
  --logging_steps "${LOG_EVERY_N}" \
  --report_to "${REPORT_TO}" \
  --save_strategy "${SAVE_STRATEGY}" \
  --output_dir "${OUTDIR}" \
  --seed "${SEED}"