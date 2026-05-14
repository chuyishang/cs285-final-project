#!/bin/bash

source /proj/mmfm/anish/miniforge3/etc/profile.d/conda.sh
echo "Start of kelvin-webagents"
conda activate Qwen3.5-SFT

export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python3 -c "import torch; print(torch.cuda.device_count())"

# Use torchrun for multi-GPU training (4 GPUs)
torchrun --nproc_per_node=8 --master_port=29500 ./sft_trainer.py \
    --dataset_name /proj/mmfm/anish/WORLD-REWARD-MODELS/VLAWebAgents/reward_model/reward_model/anish_world_model_data/world_model_trl_dataset \
    --model_name /proj/mmfm/anish/models/Qwen3-VL-4B-Instruct/ \
    --output_dir ./outputs/world_model_qwen3vl \
    --training_mode lora \
    --lora_r 16 \
    --num_train_epochs 5 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps 2 \
    --attn_impl flash_attention_2 \
    --learning_rate 2e-4 \
    --report_to "wandb" \
    --save_strategy epoch \
    --grad_checkpointing \

conda deactivate
echo "End of Qwen3.5-SFT"