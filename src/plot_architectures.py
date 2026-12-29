"""
Generate two crisp publication-grade architecture diagrams (300 DPI) for the Lab Report,
Term Paper, and ACL 2025 ModernBERT Presentation PPT:
  1) figures/fig_modernbert_arch.png
  2) figures/fig_hier_mtl_arch.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, text, facecolor, edgecolor="#1E293B", textcolor="#FFFFFF", fontsize=9.5, bold=True, lw=1.3, subtext=None):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.02",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=lw,
    )
    ax.add_patch(box)
    if subtext:
        ax.text(x + w / 2, y + h * 0.65, text, ha="center", va="center", fontsize=fontsize,
                fontweight="bold" if bold else "normal", color=textcolor)
        ax.text(x + w / 2, y + h * 0.27, subtext, ha="center", va="center", fontsize=fontsize - 1.4,
                color=textcolor, alpha=0.92)
    else:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
                fontweight="bold" if bold else "normal", color=textcolor)


def draw_arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.6, style="-|>", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=13, linewidth=lw, color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


def plot_modernbert_arch() -> None:
    fig, ax = plt.subplots(figsize=(12.6, 5.2), dpi=260)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Title banner
    ax.text(0.5, 0.96, "ModernBERT-base (ACL 2025, 149M / 22 Layers) 核心架构与交替注意力机制",
            ha="center", va="top", fontsize=13.5, fontweight="bold", color="#0F172A")

    # Left panel: Input + Unpadding + RoPE
    draw_box(ax, 0.02, 0.68, 0.21, 0.17, "长序列文本对输入", "#1E293B", edgecolor="#0F172A",
             subtext="原生支持 8,192 Tokens\n(QEvasion 覆盖 99.7%)")
    draw_box(ax, 0.02, 0.43, 0.21, 0.17, "Unpadding + 词嵌入", "#0F766E", edgecolor="#115E59",
             subtext="去除无效 Padding 计算\n无绝对位置偏置")
    draw_box(ax, 0.02, 0.16, 0.21, 0.18, "旋转位置编码 (RoPE)", "#1F4E79", edgecolor="#0F2D4A",
             subtext="全局层 θ = 160,000\n局部层 θ = 10,000")
    draw_arrow(ax, 0.125, 0.68, 0.125, 0.60)
    draw_arrow(ax, 0.125, 0.43, 0.125, 0.34)

    # Center panel: Alternating Attention Stack (3-layer repeating block)
    outer = FancyBboxPatch((0.28, 0.10), 0.38, 0.78, boxstyle="round,pad=0.015,rounding_size=0.03",
                           facecolor="#F8FAFC", edgecolor="#94A3B8", linewidth=1.4, linestyle="--")
    ax.add_patch(outer)
    ax.text(0.47, 0.85, "交替注意力编码块（22 层循环结构）", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1F4E79")

    draw_box(ax, 0.31, 0.65, 0.32, 0.14, "Layer 3k+1：全局注意力 (Global)", "#1F4E79", edgecolor="#0F2D4A",
             subtext="全序列双向交互 · 跨句对齐 [Q] 与 [A]")
    draw_box(ax, 0.31, 0.46, 0.32, 0.13, "Layer 3k+2：局部滑动窗口 (Local)", "#0284C7", edgecolor="#0369A1",
             subtext="窗口 W = 128 Tokens · 线性复杂度 O(N·W)")
    draw_box(ax, 0.31, 0.28, 0.32, 0.13, "Layer 3k+3：局部滑动窗口 (Local)", "#0284C7", edgecolor="#0369A1",
             subtext="窗口 W = 128 Tokens · 高效提取局部短语")
    draw_box(ax, 0.31, 0.13, 0.32, 0.10, "Pre-Norm + GeGLU MLP (无冗余 Bias)", "#D97706", edgecolor="#B45309",
             fontsize=9.2)

    draw_arrow(ax, 0.23, 0.25, 0.31, 0.72, rad=-0.12)
    draw_arrow(ax, 0.47, 0.65, 0.47, 0.59)
    draw_arrow(ax, 0.47, 0.46, 0.47, 0.41)
    draw_arrow(ax, 0.47, 0.28, 0.47, 0.23)

    # Right panel: Why it solves legacy BERT/RoBERTa limitations
    outer_r = FancyBboxPatch((0.71, 0.10), 0.27, 0.78, boxstyle="round,pad=0.015,rounding_size=0.03",
                             facecolor="#EFF6FF", edgecolor="#1F4E79", linewidth=1.4)
    ax.add_patch(outer_r)
    ax.text(0.845, 0.84, "对比传统 BERT / RoBERTa", ha="center", va="center",
            fontsize=10.5, fontweight="bold", color="#1F4E79")

    bullets = [
        ("1. 突破 512 截断瓶颈", "RoPE + 2T Tokens 预训练\n长上下文外推至 8,192", "#1F4E79"),
        ("2. 计算显存大幅下降", "每 3 层仅 1 层全局注意力\nSDPA / FlashAttn 适配消费级 GPU", "#0F766E"),
        ("3. 表达力与吞吐双升", "GeGLU + Pre-Norm 去偏置\nGLUE 88.4 / MLDR 80.2", "#D97706"),
    ]
    ys = [0.62, 0.39, 0.16]
    for (t, st, col), y in zip(bullets, ys):
        draw_box(ax, 0.73, y, 0.23, 0.17, t, col, edgecolor=col, fontsize=9.2, subtext=st)

    draw_arrow(ax, 0.66, 0.50, 0.71, 0.50, color="#1F4E79", lw=2.0)

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_modernbert_arch.png", bbox_inches="tight")
    plt.close(fig)


def plot_hier_mtl_arch() -> None:
    fig, ax = plt.subplots(figsize=(13.0, 5.2), dpi=260)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    ax.text(0.5, 0.96, "本文改进框架：长上下文 ModernBERT + 粗细粒度标签层级多任务一致性模型",
            ha="center", va="top", fontsize=13.2, fontweight="bold", color="#0F172A")

    # Stage 1: Unified Adapter Input
    draw_box(ax, 0.015, 0.36, 0.145, 0.28, "统一字段适配器\n[Q] text_a\n[A] text_b", "#1E293B",
             subtext="max_len = 1536\n(QEvasion / EZ-STANCE)", fontsize=9.0)

    # Stage 2: ModernBERT Backbone + Dual Pooling
    draw_box(ax, 0.195, 0.36, 0.165, 0.28, "ModernBERT-base\n(22层 RoPE 编码)", "#1F4E79",
             subtext="交替全局/局部注意力\nBF16 + 动态分桶", fontsize=9.0)
    draw_box(ax, 0.395, 0.38, 0.145, 0.24, "双池化表征\n[CLS] ⊕ Mean", "#0284C7",
             subtext="1536 → 768 维\nLayerNorm + GELU", fontsize=9.0)

    draw_arrow(ax, 0.168, 0.50, 0.188, 0.50)
    draw_arrow(ax, 0.368, 0.50, 0.388, 0.50)

    # Stage 3: Dual Parallel Heads
    draw_box(ax, 0.58, 0.64, 0.165, 0.21, "高层清晰度头\n(3类 clarity)", "#1F4E79",
             subtext="输出概率 P_coarse\n加权交叉熵 L_coarse", fontsize=9.0)
    draw_box(ax, 0.58, 0.15, 0.165, 0.21, "细粒度回避头\n(9类 evasion)", "#0F766E",
             subtext="输出概率 P_fine\n辅助损失 λ1 · L_fine", fontsize=9.0)

    draw_arrow(ax, 0.548, 0.54, 0.573, 0.72)
    draw_arrow(ax, 0.548, 0.46, 0.573, 0.27)

    # Stage 4: Deterministic Taxonomy Matrix & Symmetric KL + Fusion
    draw_box(ax, 0.795, 0.15, 0.185, 0.21, "层级聚合矩阵 M\n(3×9 确定映射)", "#D97706", edgecolor="#B45309",
             subtext="P_agg = M · P_fine\n聚合回 3 类概率", fontsize=9.0)
    draw_box(ax, 0.795, 0.64, 0.185, 0.21, "层次融合推理\nP_hier = 0.5·P_c\n+ 0.5·P_agg", "#7C3AED", edgecolor="#5B21B6",
             fontsize=8.8)
    draw_box(ax, 0.795, 0.415, 0.185, 0.16, "对称 KL 一致性", "#DC2626", edgecolor="#991B1B",
             subtext="λ2 · 0.5·(KL(Pc‖Pagg)+KL)", fontsize=8.6)

    draw_arrow(ax, 0.753, 0.255, 0.787, 0.255)
    draw_arrow(ax, 0.753, 0.745, 0.787, 0.745)
    draw_arrow(ax, 0.887, 0.368, 0.887, 0.408, color="#DC2626")
    draw_arrow(ax, 0.753, 0.66, 0.787, 0.52, color="#DC2626")
    draw_arrow(ax, 0.887, 0.583, 0.887, 0.632, color="#7C3AED")

    # Bottom caption strip
    ax.text(0.5, 0.05,
            "总训练目标：L = L_CE^w(z_coarse, y_coarse) + 0.6 · L_CE^w(z_fine, y_fine) + 0.3 · SymKL(P_coarse, M·P_fine)   "
            "|   迁移至 EZ-STANCE 时仅保留左半编码器与单头分类接口",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#334155",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F1F5F9", edgecolor="#CBD5E1"))

    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig_hier_mtl_arch.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_modernbert_arch()
    plot_hier_mtl_arch()
    print("Saved fig_modernbert_arch.png and fig_hier_mtl_arch.png")
