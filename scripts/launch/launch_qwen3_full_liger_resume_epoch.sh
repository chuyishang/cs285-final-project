#!/usr/bin/env bash
set -euo pipefail
cd /home/shang/VLAWebAgents

export UV_CACHE_DIR=/home/shang/VLAWebAgents/.uv-cache
export HF_DATASETS_CACHE=/home/shang/VLAWebAgents/.hf-cache/datasets
export DATA_DIR=/home/shang/VLAWebAgents/data/sft_action_transition_neg2_rel_time_safe_dedup
export MODEL_NAME=Qwen/Qwen3-8B
export WANDB_PROJECT=go-browse-world-model-sft
export WANDB_RUN_NAME=qwen3-8b-go-browse-sft-full-32768-liger
export WANDB_RUN_ID=mrbcxy2z
export WANDB_RESUME=allow
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

HOST_NAME=$(hostname -s)
LOG=/home/shang/VLAWebAgents/logs/qwen3-8b-go-browse-sft-full-32768-liger-resume-epoch-${HOST_NAME}.log
mkdir -p /home/shang/VLAWebAgents/logs
exec > >(tee -a "$LOG") 2>&1

uv run --no-sync accelerate launch \
  --num_processes 8 \
  --gpu_ids 0,1,2,3,4,5,6,7 \
  --main_process_port 29603 \
  train_qwen3_sft.py \
  --dataset_name ${DATA_DIR}/train.jsonl \
  --dataset_split train \
  --eval_dataset_name ${DATA_DIR}/val.jsonl \
  --eval_dataset_split train \
  --pairwise_format never \
  --no-choice_eval \
  --model_name ${MODEL_NAME} \
  --attn_impl sdpa \
  --liger \
  --training_mode lora \
  --lora_r 64 \
  --lora_alpha 128 \
  --lora_dropout 0.05 \
  --precision bf16 \
  --grad_checkpointing \
  --num_train_epochs 3 \
  --max_length 32768 \
  --per_device_train_batch_size 1 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --learning_rate 2e-4 \
  --weight_decay 0.01 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --optim adamw_8bit \
  --logging_steps 5 \
  --eval_strategy steps \
  --eval_steps 100 \
  --save_strategy epoch \
  --save_safetensors \
  --report_to wandb \
  --resume_from_checkpoint checkpoints/qwen3-8b-go-browse-sft-full-32768-liger/checkpoint-110 \
  --output_dir checkpoints/qwen3-8b-go-browse-sft-full-32768-liger
