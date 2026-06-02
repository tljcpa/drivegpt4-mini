#!/bin/bash
# DriveGPT4-Mini QLoRA 训练脚本
#
# 技术决策摘要:
#   tuner_type=lora + quant_bits=4 (NF4 QLoRA)
#   lora_rank=16, alpha=32 → alpha/rank=2.0 标准缩放
#   有效 batch = per_device(2) × grad_accum(8) = 16
#   lr=1e-4, warmup 5%, cosine schedule
#   epochs=5, max_length=512
#
# 运行前先设置环境变量:
#   export MODELSCOPE_CACHE=/hy-tmp/ms_cache
#   export HF_HOME=/hy-tmp/hf
#   export CUDA_VISIBLE_DEVICES=0

set -e

MODEL_PATH=${MODEL_PATH:-/hy-tmp/ms_cache/models/Qwen/Qwen2-VL-2B-Instruct}
DATASET=${DATASET:-/hy-tmp/train_data/train.jsonl}
OUTPUT_DIR=${OUTPUT_DIR:-/hy-tmp/output}

echo "[$(date)] 训练开始"
echo "模型: $MODEL_PATH"
echo "数据: $DATASET ($(wc -l < $DATASET) 条)"
echo "输出: $OUTPUT_DIR"

swift sft \
  --model          "$MODEL_PATH"   \
  --tuner_type     lora            \
  --quant_bits     4               \
  --bnb_4bit_quant_type nf4        \
  --bnb_4bit_use_double_quant true \
  --dataset        "$DATASET"      \
  --output_dir     "$OUTPUT_DIR"   \
  --torch_dtype    bfloat16        \
  --num_train_epochs 5             \
  --per_device_train_batch_size 2  \
  --gradient_accumulation_steps 8  \
  --learning_rate  1e-4            \
  --warmup_ratio   0.05            \
  --lr_scheduler_type cosine       \
  --lora_rank      16              \
  --lora_alpha     32              \
  --lora_dropout   0.05            \
  --max_length     512             \
  --logging_steps  5               \
  --save_steps     50              \
  --gradient_checkpointing true    \
  2>&1

echo "[$(date)] 训练结束"
