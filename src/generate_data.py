#!/usr/bin/env python3
"""
DriveGPT4-Mini 数据生成脚本 (JD 方向二)
用大模型 (Azure/智谱 GLM-4V 等 VLM API) 给驾驶场景图自动生成标注

安全说明:
  API key 必须通过环境变量传入，绝不硬编码在此文件中。
  使用前先 source 凭证文件:
    source /home/claude/azure/openai.env    # Azure OpenAI
  或:
    source /home/claude/zhipu.env           # 智谱 GLM-4V

用法:
  python3 generate_data.py --n_images 50 --output_dir /hy-tmp/train_data
  python3 generate_data.py --n_images 10 --test_only

环境变量:
  AZURE_OPENAI_ENDPOINT   Azure OpenAI endpoint
  AZURE_OPENAI_API_KEY    Azure OpenAI key
  AZURE_OPENAI_DEPLOYMENT 部署名 (如 gpt-4-1-mini)
  AZURE_OPENAI_API_VERSION API 版本

  或智谱:
  ZHIPU_API_KEY     智谱 key
  ZHIPU_BASE_URL    智谱 API base URL
  ZHIPU_VLM_MODEL   模型名 (如 glm-4v-plus)
"""
import os, json, time, random, argparse, base64, io
from pathlib import Path
from PIL import Image, ImageDraw

# 场景定义
SCENE_TYPES = [
    "red_light", "green_light", "pedestrian", "wet_road",
    "nighttime", "highway", "fog", "close_follow",
    "intersection", "parked_car",
]

SYSTEM_PROMPT = """你是一位专业的驾驶安全专家。
分析驾驶场景图，给出结构化决策解释：
【场景描述】简述图中看到的驾驶场景（1-2句话）
【驾驶决策】当前最优驾驶操作（1-2句话，要具体：踩刹车/加速/保持/让行等）
【原因分析】为什么这么做（2-3句话，涉及安全原理/法规/物理原理）"""


def make_scene_image(scene_id, variant=0):
    """生成 PIL 驾驶场景图"""
    W, H = 480, 320
    rng = random.Random(scene_id * 100 + variant)
    stype = SCENE_TYPES[scene_id % len(SCENE_TYPES)]

    sky_colors = {
        "nighttime": (20, 20, 40), "fog": (200, 200, 200), "wet_road": (100, 120, 150)
    }
    sky = sky_colors.get(stype, (135 + rng.randint(-10, 20), 180, 220))
    road = (70 if stype == "nighttime" else 90, 90, 95)

    img = Image.new("RGB", (W, H), sky)
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, H // 2, W, H], fill=road)
    draw.rectangle([0, H // 2, 40, H], fill=(200, 200, 100))
    draw.rectangle([W - 40, H // 2, W, H], fill=(200, 200, 100))
    for y in range(H // 2 + 10, H, 40):
        draw.rectangle([W // 2 - 4, y, W // 2 + 4, y + 20], fill=(240, 240, 200))

    if stype == "red_light":
        draw.rectangle([W // 2 - 3, H // 2 - 100, W // 2 + 3, H // 2], fill=(80, 80, 80))
        draw.rectangle([W // 2 - 20, H // 2 - 110, W // 2 + 20, H // 2 - 60], fill=(50, 50, 50))
        draw.ellipse([W // 2 - 12, H // 2 - 105, W // 2 + 12, H // 2 - 80], fill=(220, 30, 30))
        draw.ellipse([W // 2 - 12, H // 2 - 78, W // 2 + 12, H // 2 - 65], fill=(40, 40, 40))
    elif stype == "green_light":
        draw.rectangle([W // 2 - 3, H // 2 - 100, W // 2 + 3, H // 2], fill=(80, 80, 80))
        draw.rectangle([W // 2 - 20, H // 2 - 110, W // 2 + 20, H // 2 - 60], fill=(50, 50, 50))
        draw.ellipse([W // 2 - 12, H // 2 - 105, W // 2 + 12, H // 2 - 80], fill=(40, 40, 40))
        draw.ellipse([W // 2 - 12, H // 2 - 78, W // 2 + 12, H // 2 - 65], fill=(30, 200, 30))
    elif stype == "pedestrian":
        px = W // 2 + rng.randint(-60, 60)
        draw.ellipse([px - 12, H // 2 + 5, px + 12, H // 2 + 30], fill=(255, 210, 170))
        draw.rectangle([px - 10, H // 2 + 30, px + 10, H // 2 + 70], fill=(80, 100, 180))
        for x in range(W // 2 - 80, W // 2 + 80, 20):
            draw.rectangle([x, H // 2, x + 10, H // 2 + 10], fill=(255, 255, 255))
    elif stype in ("highway", "close_follow"):
        cx = W // 2 + rng.randint(-30, 30)
        cy_top = H // 2 + (20 if stype == "close_follow" else 50)
        car_h = 60 if stype == "close_follow" else 40
        draw.rectangle([cx - 45, cy_top, cx + 45, cy_top + car_h], fill=(140, 150, 170))
        draw.rectangle([cx - 35, cy_top - 20, cx + 35, cy_top + 5], fill=(160, 170, 190))
    elif stype == "intersection":
        draw.rectangle([0, H // 2, W, H // 2 + 10], fill=(255, 255, 255))
        draw.rectangle([W - 100, H // 2 + 20, W - 40, H // 2 + 55], fill=(200, 100, 50))

    return img, stype


def get_api_client():
    """根据环境变量决定用哪个 API"""
    if os.environ.get("AZURE_OPENAI_API_KEY"):
        from openai import AzureOpenAI
        client = AzureOpenAI(
            azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
            api_key=os.environ["AZURE_OPENAI_API_KEY"],
            api_version=os.environ["AZURE_OPENAI_API_VERSION"],
        )
        model = os.environ["AZURE_OPENAI_DEPLOYMENT"]
        print(f"[API] 使用 Azure OpenAI: {model}")
        return client, model
    elif os.environ.get("ZHIPU_API_KEY"):
        from openai import OpenAI
        client = OpenAI(
            api_key=os.environ["ZHIPU_API_KEY"],
            base_url=os.environ["ZHIPU_BASE_URL"],
        )
        model = os.environ["ZHIPU_VLM_MODEL"]
        print(f"[API] 使用智谱 GLM-4V: {model}")
        return client, model
    else:
        raise EnvironmentError(
            "未找到 API 凭证。请先 source 凭证文件:\n"
            "  source /home/claude/azure/openai.env\n"
            "  或 source /home/claude/zhipu.env"
        )


def generate_annotation(client, model, img_pil, stype, max_retries=5):
    """调用 VLM API 生成标注，带节流和退避重试"""
    buf = io.BytesIO()
    img_pil.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode()

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": [
                        {"type": "image_url",
                         "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        {"type": "text",
                         "text": f"场景类型参考：{stype}。分析这个驾驶场景并给出决策解释。"},
                    ]},
                ],
                max_tokens=350,
                temperature=0.7,
            )
            return resp.choices[0].message.content
        except Exception as e:
            err = str(e)
            if "429" in err or "rate" in err.lower():
                wait = 10 * (attempt + 1)
                print(f"  [429] 等待 {wait}s 重试...", flush=True)
                time.sleep(wait)
            else:
                print(f"  [错误] {err[:80]}", flush=True)
                if attempt == max_retries - 1:
                    return None
                time.sleep(3)
    return None


def main():
    parser = argparse.ArgumentParser(description="DriveGPT4 数据生成")
    parser.add_argument("--n_images", type=int, default=50)
    parser.add_argument("--output_dir", default="/hy-tmp/train_data")
    parser.add_argument("--call_interval", type=float, default=8.0,
                        help="API 调用间隔(秒)，10k TPM 建议 8s")
    parser.add_argument("--test_only", action="store_true",
                        help="只测试 1 张图，验证 API 可用")
    args = parser.parse_args()

    client, model = get_api_client()

    if args.test_only:
        print("[test_only] 测试 1 张图...")
        img, stype = make_scene_image(0)
        result = generate_annotation(client, model, img, stype)
        print("API 响应:", result)
        return

    out_dir = Path(args.output_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    for i in range(args.n_images):
        img, stype = make_scene_image(i, variant=i % 4)
        img_path = img_dir / f"drive_{i:03d}.jpg"
        img.save(str(img_path), "JPEG", quality=85)

        print(f"[{i+1:02d}/{args.n_images}] {stype}", end="", flush=True)
        annotation = generate_annotation(client, model, img, stype)
        if annotation is None:
            print(" → 跳过")
            continue

        entries.append({
            "messages": [
                {"role": "user", "content": "<image>" + "请描述当前驾驶场景，给出驾驶决策和原因。"},
                {"role": "assistant", "content": annotation},
            ],
            "images": [str(img_path)],
        })
        print(f" → OK", flush=True)
        if i < args.n_images - 1:
            time.sleep(args.call_interval)

    # 切分训练/测试
    random.shuffle(entries)
    n_train = int(len(entries) * 0.85)
    for fname, data in [("train.jsonl", entries[:n_train]), ("test.jsonl", entries[n_train:])]:
        with open(out_dir / fname, "w", encoding="utf-8") as f:
            for e in data:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"\n完成: {n_train} train + {len(entries)-n_train} test -> {out_dir}")


if __name__ == "__main__":
    main()
