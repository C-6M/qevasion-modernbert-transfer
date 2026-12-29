"""
Render crisp 300-DPI LaTeX mathematical formula cards for Slide 6 of the ModernBERT ACL 2025 PPT
and for the academic paper / lab report.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "cm"

FIG_DIR = Path(__file__).resolve().parent.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def render_ppt_formulas() -> None:
    fig, ax = plt.subplots(figsize=(10.5, 6.2), dpi=260)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    cards = [
        (
            0.76, "#EFF6FF", "#1F4E79",
            "(1) 旋转位置编码 (RoPE — 全局层 θ=160k, 局部层 θ=10k)",
            r"$q_m^\top k_n = \mathrm{Re}\!\left[\sum_{j=0}^{d/2-1} q_{m,j} k_{n,j}^{*}\, e^{i(m-n)\theta_j}\right], \quad \theta_j = \theta_{\mathrm{base}}^{-2j/d}$",
        ),
        (
            0.52, "#F0FDFA", "#0F766E",
            "(2) 交替局部/全局注意力 (每 3 层 1 次全局 + 2 次局部窗口 W=128)",
            r"$\mathrm{Attn}^{(\ell)}(Q,K,V) = \mathrm{softmax}\left(\frac{QK^\top + M^{(\ell)}}{\sqrt{d_k}}\right)V,\ \ M^{(\ell)}_{mn}=0\ \mathrm{if}\ (\ell\ \mathrm{mod}\ 3 = 1\ \mathrm{or}\ |m-n|\leq 64),\ \mathrm{else}\ -\infty$",
        ),
        (
            0.28, "#FFFBEB", "#B45309",
            "(3) GeGLU 门控前馈网络 (无偏置线性映射)",
            r"$\mathrm{GeGLU}(x) = (\mathrm{GELU}(x W_1) \odot (x W_2)) W_3$",
        ),
        (
            0.04, "#F5F3FF", "#6D28D9",
            "(4) 本实验扩展：粗细粒度标签层级多任务 + 对称 KL 一致性损失",
            r"$\mathcal{L} = \mathcal{L}_{\mathrm{CE}}^{w}(z_c, y_c) + \lambda_1 \mathcal{L}_{\mathrm{CE}}^{w}(z_f, y_f) + \frac{\lambda_2}{2}\left(D_{\mathrm{KL}}(P_c \,\|\, M P_f) + D_{\mathrm{KL}}(M P_f \,\|\, P_c)\right)$",
        ),
    ]

    for y0, bg, border, title, eq in cards:
        box = FancyBboxPatch(
            (0.015, y0), 0.97, 0.205,
            boxstyle="round,pad=0.008,rounding_size=0.02",
            facecolor=bg, edgecolor=border, linewidth=1.6,
        )
        ax.add_patch(box)
        ax.text(0.035, y0 + 0.165, title, ha="left", va="center", fontsize=10.8, fontweight="bold", color=border)
        ax.text(0.50, y0 + 0.078, eq, ha="center", va="center", fontsize=12.8, color="#0F172A")

    plt.tight_layout()
    out = FIG_DIR / "fig_ppt_formulas.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {out}")


if __name__ == "__main__":
    render_ppt_formulas()
