#!/bin/bash
# LoRA adapter 合并脚本 (JD 方向三: 轻量化部署)
# 合并后得到独立的完整模型，部署时不需要 base model + adapter 两个文件
#
# 运行:
#   bash merge_lora.sh <adapter_path> <output_dir>
#   bash merge_lora.sh /hy-tmp/output/v0-xxx/checkpoint-15 /hy-tmp/merged_model

ADAPTER=${1:-/hy-tmp/output/v0-20260602-205352/checkpoint-15}
OUTPUT=${2:-/hy-tmp/merged_model}

export MODELSCOPE_CACHE=/hy-tmp/ms_cache
export HF_HOME=/hy-tmp/hf
export CUDA_VISIBLE_DEVICES=0

echo "[$(date)] 开始合并 LoRA adapter"
echo "Adapter: $ADAPTER"
echo "输出: $OUTPUT"

swift export \
  --adapters "$ADAPTER" \
  --merge_lora true     \
  --output_dir "$OUTPUT" \
  2>&1

echo "[$(date)] 合并完成，模型大小:"
du -sh "$OUTPUT"
