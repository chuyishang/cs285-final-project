#!/usr/bin/env bash
set -euo pipefail

# ---- Paths ----
TRAIN_FILES="rl_dataset/data/train-*.parquet"
VAL_FILES="rl_dataset/data/validation-00000-of-00001.parquet"
MODEL_PATH="Qwen/Qwen3-VL-4B-Instruct"
REWARD_FN_PATH="reward_model/verl/utils/reward_score/lm_as_judge.py"

# ---- Experiment ----
PROJECT_NAME="webrm-rl"
EXP_NAME="qwen3-vl-4b-instruct-grpo"
CKPT_DIR="checkpoints/${PROJECT_NAME}/${EXP_NAME}"

# ---- Cluster ----
NNODES=1
N_GPUS=4          # adjust to available hardware
CUDA_VISIBLE_DEVICES=0,1,2,3

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" PYTHONPATH="$(pwd):${PYTHONPATH:-}" python reward_model/verl/trainer/main_ppo.py \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.prompt_key=context_messages \
    data.max_prompt_length=7168 \
    data.max_response_length=1024 \
    data.train_batch_size=256 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=9e-6 \
    actor_rollout_ref.rollout.n=7 \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.001 \
    critic.model.path="${MODEL_PATH}" \
    custom_reward_function.path="${REWARD_FN_PATH}" \
    custom_reward_function.name=lm_as_judge_match \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXP_NAME}" \
    trainer.default_local_dir="${CKPT_DIR}" \
    trainer.total_epochs=3 \
    trainer.nnodes="${NNODES}" \
    trainer.n_gpus_per_node="${N_GPUS}" \
    trainer.save_freq=100 \
    trainer.test_freq=50
