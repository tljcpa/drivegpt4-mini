# DriveGPT4-Mini

> AI 辅助完成的 50 条迷你复现，不代表产品级能力。  
> 目的：验证"数据生成 → VLM 微调 → 可解释决策"完整技术路线的可行性。

---

## 项目一句话

用 QLoRA 微调 Qwen2-VL-2B，让它对驾驶场景图输出结构化的"该怎么开 + 为什么"决策解释。
数据由 VLM API（Azure GPT-4.1-mini）自动标注生成，实现端到端流水线。

---

## 覆盖 JD 的哪些技术方向

| JD 方向 | 本项目体现 |
|---------|-----------|
| **方向二** 通用多模态模型生成数据 | GPT-4.1-mini 视觉 API 自动生成结构化驾驶决策标注，50条零人工 |
| **方向三** PEFT/LoRA on VLA | QLoRA (4bit NF4 + rank=16) 微调 Qwen2-VL-2B，可训练参数仅 0.83% |
| **方向三** 轻量化部署 | LoRA adapter 合并 → 独立 4.2GB 模型，可进一步 INT8 量化 |
| **方向四** 可解释驾驶决策 | 固定输出格式【场景描述】【驾驶决策】【原因分析】，每条决策有完整推理链 |

---

## 训练结果

| 指标 | 训练前 | 训练后 |
|------|-------|-------|
| Loss | 2.087 | 1.428 (↓31%) |
| Token Accuracy | 52.4% | 63.3% (+10.9pp) |
| 训练时间 | — | 33 秒 / 15 步 |
| 显存峰值 | — | 7.28 GB (24G RTX 4090) |
| 可训练参数 | — | 18.5M / 2227M (0.83%) |

![loss curve](results/loss_curve.png)

---

## 输出对比（最直观的效果证明）

同一张驾驶图，微调前后的输出对比：

**Base Qwen2-VL-2B（未微调）**：
```
当前驾驶场景是一条笔直的公路，路面是灰色的，路肩是黄色的。
驾驶决策：保持车距，注意观察前方路况，避免超速行驶...
```

**DriveGPT4-Mini（QLoRA 微调后）**：
```
【场景描述】车辆在夜间行驶，前方无其他车辆，路面清晰，视线良好。

【驾驶决策】保持车速平稳，适当使用远光灯辅助视线，注意观察周围环境。

【原因分析】夜间视线受限，使用远光灯会干扰对向来车视线，增加事故风险。
保持车速平稳有助于维持安全距离，避免紧急制动引发追尾...
```

**变化**：微调后模型一致使用三段式结构化格式，每条决策都有可追溯的推理链。

完整对比见 [results/对比demo.md](results/对比demo.md)

---

## 技术路线

```
PIL 合成驾驶图 (10 种场景)
      ↓
GPT-4.1-mini 视觉 API 自动标注 (50 条，【场景描述+决策+原因】)
      ↓
ms-swift QLoRA 微调 (lora_rank=16, 4bit NF4, 5 epochs, 33s)
      ↓
LoRA adapter 合并 → 独立模型 (4.2GB)
      ↓
输出: 结构化可解释驾驶决策
```

详细技术决策（为什么选这些参数、显存账、面试追问）见
[results/技术决策说明.md](results/技术决策说明.md)

---

## 文件结构

```
drivegpt4-mini/
├── README.md                     本文件
├── src/
│   ├── generate_data.py          数据生成脚本（需要 VLM API key，见注意事项）
│   ├── train.sh                  训练命令（swift sft）
│   ├── merge_lora.sh             LoRA 合并脚本
│   └── infer_compare.py          推理对比脚本（面试 demo 用）
├── data/
│   └── sample/                   5 条样本数据（展示格式）
│       └── sample.jsonl
└── results/
    ├── loss_curve.png            训练 loss 曲线
    ├── demo.cast                 终端运行录屏（asciinema）
    ├── 对比demo.md               3 张图的 base vs 微调对比
    ├── 技术决策说明.md            技术选型 + 面试追问
    └── 踩坑日志.md               7 个真实工程坑
```

---

## 如何复现（从零开始）

### 环境要求
- GPU: 24GB VRAM（RTX 4090 / A100 等）
- Python 3.11, PyTorch 2.5.1+cu124
- 依赖: `pip install ms-swift bitsandbytes modelscope qwen-vl-utils peft transformers`

### Step 1: 下载模型
```bash
export MODELSCOPE_CACHE=/hy-tmp/ms_cache
python3 -c "from modelscope import snapshot_download; snapshot_download('Qwen/Qwen2-VL-2B-Instruct')"
```

### Step 2: 生成训练数据（需要 VLM API）
```bash
# Azure OpenAI
source /path/to/azure/openai.env
python3 src/generate_data.py --n_images 50 --output_dir /hy-tmp/train_data

# 或智谱 GLM-4V
source /path/to/zhipu.env
python3 src/generate_data.py --n_images 50 --output_dir /hy-tmp/train_data
```

> **注意**: API key 必须通过 env file source，绝不硬编码。
> 如果没有 API，可用 `data/sample/sample.jsonl` 做最小验证。

### Step 3: 训练

**已知 patch（ms-swift v4.2.3 + PyTorch 2.5.1 兼容问题）**:
```bash
python3 -c "
path = '/usr/local/lib/python3.11/dist-packages/swift/callbacks/activation_cpu_offload.py'
with open(path) as f: c = f.read()
old = 'from torch.distributed.fsdp import FSDPModule as FSDP2'
new = '''try:\n    from torch.distributed.fsdp import FSDPModule as FSDP2\nexcept ImportError:\n    from torch.distributed._composable.fsdp import FSDPModule as FSDP2'''
if old in c:
    open(path,'w').write(c.replace(old, new)); print('patch OK')
"
```

然后运行训练:
```bash
export MODELSCOPE_CACHE=/hy-tmp/ms_cache
export HF_HOME=/hy-tmp/hf
export CUDA_VISIBLE_DEVICES=0
bash src/train.sh
```

### Step 4: 合并 LoRA
```bash
bash src/merge_lora.sh /hy-tmp/output/v0-xxx/checkpoint-15 /hy-tmp/merged_model
```

### Step 5: 推理对比
```bash
export MODELSCOPE_CACHE=/hy-tmp/ms_cache
export CUDA_VISIBLE_DEVICES=0
# demo 模式（自动跑 3 张测试图）
python3 src/infer_compare.py demo

# 指定图片
python3 src/infer_compare.py /path/to/driving_image.jpg
```

---

## 面试现场如何跑活 Demo（快速重开机步骤）

如果 GPU 服务器关机后重开，执行以下步骤（约 5 分钟）：

```bash
# 1. SSH 上机
SSHPASS='...' sshpass -e ssh -p 3539 -o StrictHostKeyChecking=no root@i-1.gpushare.com

# 2. 检查环境
nvidia-smi && python3 -c "import torch; print(torch.__version__)"

# 3. 设置缓存路径（每次 SSH 非交互 shell 必做）
export MODELSCOPE_CACHE=/hy-tmp/ms_cache
export HF_HOME=/hy-tmp/hf
export CUDA_VISIBLE_DEVICES=0

# 4. 直接运行推理对比（无需重新训练，模型已保存）
python3 /hy-tmp/drivegpt4-mini/src/infer_compare.py demo

# 5. 看 loss 曲线（已经是 PNG，直接打开 results/loss_curve.png）
```

> 关键: 模型（adapter + merged）已保存在 `/hy-tmp/`，重开机后 `/hy-tmp` 仍然存在（数据盘），无需重新训练。

---

## 诚实标注

- **数据**: 50 条 PIL 合成驾驶图 + GPT-4.1-mini 自动标注，非真实驾驶数据集
- **规模**: 42 训练 + 8 测试，不足以评估泛化能力
- **效果**: 学会了输出结构化格式，但视觉理解能力提升有限（合成图缺乏真实纹理）
- **目的**: 验证完整技术路线可行性，非产品级能力
- **AI 辅助**: 本项目大量使用 Claude Code 辅助工程实现，候选人负责技术决策和理解

---

## 踩过的坑（面试弹药）

共 7 个真实工程坑，详见 [results/踩坑日志.md](results/踩坑日志.md)。
核心3个（最具面试价值）：

1. **ms-swift v4.2.3 FSDP 路径兼容问题** → `FSDPModule` 在 `_composable.fsdp` 不在 `fsdp`，手动 patch
2. **TransformersEngine SDPA 维度 bug** → Qwen2-VL 动态分辨率 + SDPA shape 不匹配，改 `eager` 模式
3. **数据路径跨机传输问题** → JSONL 里的绝对路径在传输到另一台机器后失效，Python 批量修复
