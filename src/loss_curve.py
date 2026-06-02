#!/usr/bin/env python3
"""从 ms-swift logging.jsonl 画 loss 曲线，输出 PNG"""
import json, sys
from pathlib import Path

LOGGING_JSONL = Path("/hy-tmp/output/v0-20260602-205352/logging.jsonl")
OUT_PNG = Path("/hy-tmp/drivegpt4-mini/results/loss_curve.png")

import matplotlib
matplotlib.use("Agg")   # 无头模式，不需要 display
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# 读日志
steps, losses, token_accs, lrs = [], [], [], []
with open(LOGGING_JSONL) as f:
    for line in f:
        d = json.loads(line)
        if "loss" in d and "global_step/max_steps" in d:
            step_str = d["global_step/max_steps"].split("/")[0]
            steps.append(int(step_str))
            losses.append(d["loss"])
            token_accs.append(d.get("token_acc", 0))
            lrs.append(d.get("learning_rate", 0))

print(f"读取 {len(steps)} 条训练记录")
print(f"steps: {steps}")
print(f"losses: {[round(l,4) for l in losses]}")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("DriveGPT4-Mini QLoRA Training\nQwen2-VL-2B-Instruct | rank=16 alpha=32 | 42 samples | 5 epochs",
             fontsize=12, fontweight="bold")

# 1. Loss 曲线
ax = axes[0]
ax.plot(steps, losses, "b-o", linewidth=2, markersize=6, label="Training Loss")
ax.fill_between(steps, losses, alpha=0.2, color="blue")
ax.axhline(y=losses[-1], color="r", linestyle="--", alpha=0.7,
           label=f"Final: {losses[-1]:.4f}")
ax.set_title("Training Loss")
ax.set_xlabel("Training Steps")
ax.set_ylabel("Cross-Entropy Loss")
ax.legend()
ax.grid(True, alpha=0.3)
for x, y in zip(steps, losses):
    ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=9)

# 2. Token Accuracy
ax = axes[1]
ax.plot(steps, [t*100 for t in token_accs], "g-s", linewidth=2, markersize=6,
        label="Token Accuracy")
ax.fill_between(steps, [t*100 for t in token_accs], alpha=0.2, color="green")
ax.axhline(y=token_accs[-1]*100, color="r", linestyle="--", alpha=0.7,
           label=f"Final: {token_accs[-1]*100:.1f}%")
ax.set_title("Token Accuracy")
ax.set_xlabel("Training Steps")
ax.set_ylabel("Accuracy (%)")
ax.legend()
ax.grid(True, alpha=0.3)
for x, y in zip(steps, token_accs):
    ax.annotate(f"{y*100:.1f}%", (x, y*100), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=9)

# 3. Learning Rate (cosine schedule)
ax = axes[2]
ax.plot(steps, [l*1e4 for l in lrs], "orange", linewidth=2, marker="D",
        markersize=6, label="LR × 1e4")
ax.set_title("Learning Rate (Cosine Schedule)")
ax.set_xlabel("Training Steps")
ax.set_ylabel("LR × 1e-4")
ax.legend()
ax.grid(True, alpha=0.3)

# 右上角加指标框
textstr = (
    f"loss: {losses[0]:.3f} → {losses[-1]:.3f}  (↓{(1-losses[-1]/losses[0])*100:.0f}%)\n"
    f"token_acc: {token_accs[0]*100:.1f}% → {token_accs[-1]*100:.1f}%  (+{(token_accs[-1]-token_accs[0])*100:.1f}pp)\n"
    f"train_time: 33s | steps: 15 | memory: 7.28GB"
)
fig.text(0.5, -0.02, textstr, ha="center", fontsize=10,
         bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

plt.tight_layout()
OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
plt.savefig(str(OUT_PNG), dpi=150, bbox_inches="tight")
print(f"Loss 曲线已保存: {OUT_PNG}")
