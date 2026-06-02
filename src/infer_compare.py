#!/usr/bin/env python3
"""
DriveGPT4-Mini 推理对比脚本
用法:
  python3 infer_compare.py <图片路径>
  python3 infer_compare.py /hy-tmp/train_data/images/drive_001.jpg
  python3 infer_compare.py demo   # 自动跑 3 张示例图

输出: Base Qwen2-VL-2B vs 微调后模型 并排对比
"""
import os, sys, json, torch
from pathlib import Path

os.environ["MODELSCOPE_CACHE"] = "/hy-tmp/ms_cache"
os.environ["HF_HOME"]           = "/hy-tmp/hf"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

# ── 路径配置 ──────────────────────────────────────────────────────
MODEL_BASE = "/hy-tmp/ms_cache/models/Qwen/Qwen2-VL-2B-Instruct"
ADAPTER    = "/hy-tmp/output/v0-20260602-205352/checkpoint-15"
TEST_JSONL = "/hy-tmp/train_data/test.jsonl"
QUESTION   = "请描述当前驾驶场景，给出驾驶决策和原因。"

# ── 模型加载 ──────────────────────────────────────────────────────
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from peft import PeftModel


def load_model(adapter_path=None, label=""):
    print(f"[加载] {label}...", flush=True)
    processor = AutoProcessor.from_pretrained(MODEL_BASE, trust_remote_code=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_BASE,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",   # 避开 SDPA shape bug（见踩坑日志）
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, processor


def infer(model, processor, img_path, question):
    """单次推理"""
    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": str(img_path)},
            {"type": "text",  "text": question},
        ],
    }]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    ).to("cuda")
    with torch.no_grad():
        ids = model.generate(**inputs, max_new_tokens=300, do_sample=False)
    trimmed = [o[len(i):] for i, o in zip(inputs.input_ids, ids)]
    return processor.batch_decode(trimmed, skip_special_tokens=True)[0]


def print_comparison(img_path, base_out, ft_out):
    """并排打印对比结果"""
    sep = "=" * 70
    img_name = Path(img_path).name
    print(f"\n{sep}")
    print(f"  图片: {img_name}")
    print(sep)

    print("\n【Base Qwen2-VL-2B（未微调）】")
    print("-" * 40)
    print(base_out)

    print("\n【DriveGPT4-Mini（QLoRA 微调后）】")
    print("-" * 40)
    print(ft_out)

    has_struct = all(tag in ft_out for tag in ["【场景描述】", "【驾驶决策】", "【原因分析】"])
    print("\n[对比] " + ("✓ 微调后输出了结构化三段式格式" if has_struct
                         else "格式差异不明显（训练数据较少）"))
    print(sep)


def main():
    # 确定要跑的图片列表
    if len(sys.argv) < 2 or sys.argv[1] == "demo":
        # demo 模式：取 test.jsonl 前3条
        imgs = []
        with open(TEST_JSONL) as f:
            for line in f:
                d = json.loads(line)
                imgs.append(d["images"][0])
                if len(imgs) >= 3:
                    break
        print(f"[demo 模式] 使用测试集前 {len(imgs)} 张图片")
    else:
        imgs = [sys.argv[1]]

    # 加载 Base model
    base_model, processor = load_model(None, "Base Qwen2-VL-2B（无 adapter）")

    base_results = {}
    for img in imgs:
        print(f"  [Base] 推理: {Path(img).name}", flush=True)
        base_results[img] = infer(base_model, processor, img, QUESTION)

    del base_model
    torch.cuda.empty_cache()

    # 加载 Fine-tuned model
    ft_model, processor = load_model(ADAPTER, "DriveGPT4-Mini（QLoRA adapter）")

    for img in imgs:
        print(f"  [FT]   推理: {Path(img).name}", flush=True)
        ft_out = infer(ft_model, processor, img, QUESTION)
        print_comparison(img, base_results[img], ft_out)

    del ft_model
    torch.cuda.empty_cache()
    print("\n[完成] 推理对比结束")


if __name__ == "__main__":
    main()
