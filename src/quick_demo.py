#!/usr/bin/env python3
"""
DriveGPT4-Mini 快速 Demo（录屏用）
只加载微调后模型，对 3 张驾驶图输出结构化决策解释
约 60-90 秒完成（相比 infer_compare.py 少一次模型加载）

用法:
  python3 quick_demo.py
"""
import os, json, torch, time
from pathlib import Path

os.environ["MODELSCOPE_CACHE"] = "/hy-tmp/ms_cache"
os.environ["HF_HOME"]           = "/hy-tmp/hf"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

MODEL_BASE = "/hy-tmp/ms_cache/models/Qwen/Qwen2-VL-2B-Instruct"
ADAPTER    = "/hy-tmp/output/v0-20260602-205352/checkpoint-15"
TEST_JSONL = "/hy-tmp/train_data/test.jsonl"

BANNER = """
╔══════════════════════════════════════════════════════════════╗
║          DriveGPT4-Mini 驾驶决策演示                          ║
║  Qwen2-VL-2B + QLoRA (rank=16, 4bit NF4) | 42条数据微调      ║
╚══════════════════════════════════════════════════════════════╝
"""

def main():
    print(BANNER, flush=True)

    # 读测试样本
    test_samples = []
    with open(TEST_JSONL) as f:
        for line in f:
            test_samples.append(json.loads(line))
            if len(test_samples) >= 3:
                break
    print(f"[数据] 加载 {len(test_samples)} 张测试图\n", flush=True)

    # 加载微调后模型
    print("[模型] 加载 DriveGPT4-Mini (QLoRA 微调后)...", flush=True)
    t0 = time.time()
    from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
    from qwen_vl_utils import process_vision_info
    from peft import PeftModel

    processor = AutoProcessor.from_pretrained(MODEL_BASE, trust_remote_code=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        MODEL_BASE,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(model, ADAPTER)
    model.eval()
    print(f"[模型] 加载完成 ({time.time()-t0:.1f}s)\n", flush=True)

    # 推理
    for i, sample in enumerate(test_samples):
        img_path = sample["images"][0]
        img_name = img_path.split("/")[-1]

        print(f"{'─'*60}", flush=True)
        print(f"[{i+1}/3] 图片: {img_name}", flush=True)
        print(f"[{i+1}/3] 推理中...", flush=True)

        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": img_path},
                {"type": "text",  "text": "请描述当前驾驶场景，给出驾驶决策和原因。"},
            ],
        }]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt",
        ).to("cuda")

        with torch.no_grad():
            ids = model.generate(**inputs, max_new_tokens=250, do_sample=False)
        trimmed = [o[len(ii):] for ii, o in zip(inputs.input_ids, ids)]
        output = processor.batch_decode(trimmed, skip_special_tokens=True)[0]

        print(f"\n[{i+1}/3] DriveGPT4-Mini 输出:", flush=True)
        print(output, flush=True)
        print(flush=True)

    print(f"{'═'*60}", flush=True)
    print("[完成] 3 张图推理结束", flush=True)
    print("       注意输出格式: 【场景描述】→【驾驶决策】→【原因分析】", flush=True)
    print(f"       这是 QLoRA 微调教会模型的结构化输出格式", flush=True)
    print(f"{'═'*60}", flush=True)


if __name__ == "__main__":
    main()
