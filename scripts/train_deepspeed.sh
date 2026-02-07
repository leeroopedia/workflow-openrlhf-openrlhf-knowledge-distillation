#!/bin/bash
# Knowledge Distillation with DeepSpeed distributed training.
#
# This script runs knowledge distillation using DeepSpeed ZeRO-3 with
# CPU offloading for the teacher model. Requires a multi-GPU setup.
#
# Usage:
#   bash scripts/train_deepspeed.sh
#   bash scripts/train_deepspeed.sh slurm   # for SLURM clusters

set -x

read -r -d '' training_commands <<EOF
scripts.train \
   --max_len 2048 \
   --dataset Open-Orca/OpenOrca \
   --input_key question \
   --output_key response \
   --train_batch_size 256 \
   --micro_train_batch_size 2 \
   --max_samples 500000 \
   --student_model meta-llama/Meta-Llama-3-8B-Instruct \
   --teacher_model meta-llama/Meta-Llama-3-70B-Instruct \
   --save_path ./checkpoint/llama3-8b-kd \
   --save_steps -1 \
   --logging_steps 1 \
   --eval_steps -1 \
   --zero_stage 3 \
   --max_epochs 1 \
   --param_dtype bf16 \
   --attn_implementation flash_attention_2 \
   --kd_coef 0.4 \
   --learning_rate 5e-6 \
   --teacher_offload \
   --gradient_checkpointing
EOF
    # --use_wandb [WANDB_API_KEY] or True (use wandb login first)
    # --use_tensorboard ./runs

if [[ ${1} != "slurm" ]]; then
    deepspeed --module $training_commands
fi
