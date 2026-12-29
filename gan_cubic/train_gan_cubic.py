"""
随堂测试 5：使用生成对抗网络（WGAN-GP）学习三元三次函数 f(x) = a*x^3 + b*x^2 + c*x 的参数 (a, b, c)
真实训练数据：(1, 6), (2, 34), (3, 102) -> 解析真值 a=3, b=2, c=1

说明：
- Generator G(z): 输入随机噪声 z ~ N(0, I)，输出预测参数 (a_hat, b_hat, c_hat)，
  再由物理公式生成函数曲线在观测点 x=[1, 2, 3] 上的取值 y_fake = [f_hat(1), f_hat(2), f_hat(3)]。
- Discriminator/Critic D(y): 输入函数曲线向量 y ∈ R^3（经固定量纲缩放以平衡各点梯度），
  判断该曲线来自真实函数还是生成函数。
- 全程仅使用纯对抗损失（WGAN-GP），不引入任何有监督 MSE/L1 回归项。
"""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Generator(nn.Module):
    """G(z): 随机噪声 z -> 参数估计 (a_hat, b_hat, c_hat)"""

    def __init__(self, latent_dim: int = 16, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class Discriminator(nn.Module):
    """D(y): 判别函数曲线向量 [f(1), f(2), f(3)] 是真实曲线还是生成曲线"""

    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, y_scaled: torch.Tensor) -> torch.Tensor:
        return self.net(y_scaled)


def eval_cubic(params: torch.Tensor, x_points: torch.Tensor) -> torch.Tensor:
    """根据参数 (a, b, c) 计算 f(x) = a*x^3 + b*x^2 + c*x"""
    a = params[:, 0:1]
    b = params[:, 1:2]
    c = params[:, 2:3]
    x = x_points.unsqueeze(0)  # (1, 3)
    return a * (x ** 3) + b * (x ** 2) + c * x


def compute_gradient_penalty(
    D: nn.Module, real_samples: torch.Tensor, fake_samples: torch.Tensor, device: torch.device
) -> torch.Tensor:
    alpha = torch.rand(real_samples.size(0), 1, device=device)
    interpolates = (alpha * real_samples + (1.0 - alpha) * fake_samples).requires_grad_(True)
    d_interpolates = D(interpolates)
    grad_outputs = torch.ones_like(d_interpolates, device=device)
    gradients = torch.autograd.grad(
        outputs=d_interpolates,
        inputs=interpolates,
        grad_outputs=grad_outputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )[0]
    grad_norm = gradients.norm(2, dim=1)
    return ((grad_norm - 1.0) ** 2).mean()


def train_gan(
    epochs: int = 2000,
    batch_size: int = 64,
    latent_dim: int = 16,
    n_critic: int = 5,
    lambda_gp: float = 10.0,
    lr_g: float = 2e-3,
    lr_d: float = 3e-3,
    seed: int = 42,
    use_cuda: bool = False,
):
    set_seed(seed)
    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")

    # 已知训练样本：(1, 6), (2, 34), (3, 102)
    x_obs = torch.tensor([1.0, 2.0, 3.0], device=device)
    y_real_raw = torch.tensor([6.0, 34.0, 102.0], device=device)
    # 固定量纲缩放（仅依赖观测横坐标的立方尺度 [10, 50, 100]，避免大坐标主导判别梯度）
    y_scale = torch.tensor([10.0, 50.0, 100.0], device=device)
    y_real_scaled = (y_real_raw / y_scale).unsqueeze(0).expand(batch_size, -1)

    G = Generator(latent_dim=latent_dim, hidden_dim=64).to(device)
    D = Discriminator(hidden_dim=64).to(device)

    opt_G = torch.optim.Adam(G.parameters(), lr=lr_g, betas=(0.5, 0.9))
    opt_D = torch.optim.Adam(D.parameters(), lr=lr_d, betas=(0.5, 0.9))
    sched_G = torch.optim.lr_scheduler.CosineAnnealingLR(opt_G, T_max=epochs, eta_min=1e-4)
    sched_D = torch.optim.lr_scheduler.CosineAnnealingLR(opt_D, T_max=epochs, eta_min=1e-4)

    history = {
        "epoch": [],
        "a_mean": [],
        "b_mean": [],
        "c_mean": [],
        "a_std": [],
        "b_std": [],
        "c_std": [],
        "d_loss": [],
        "g_loss": [],
        "w_dist": [],
    }

    print(f"[GAN-Cubic] Device={device}, Seed={seed}, Epochs={epochs}, Batch={batch_size}")
    print("[GAN-Cubic] Real samples: (1, 6), (2, 34), (3, 102) | True params: a=3, b=2, c=1")
    print("-" * 82)

    for epoch in range(1, epochs + 1):
        # 1) 更新判别器 D (n_critic 步)
        for _ in range(n_critic):
            z = torch.randn(batch_size, latent_dim, device=device)
            with torch.no_grad():
                fake_params = G(z)
                y_fake_scaled = eval_cubic(fake_params, x_obs) / y_scale

            d_real = D(y_real_scaled)
            d_fake = D(y_fake_scaled)
            gp = compute_gradient_penalty(D, y_real_scaled, y_fake_scaled, device)
            w_dist = d_real.mean() - d_fake.mean()
            d_loss = -w_dist + lambda_gp * gp

            opt_D.zero_grad()
            d_loss.backward()
            opt_D.step()

        # 2) 更新生成器 G (纯对抗损失)
        z = torch.randn(batch_size, latent_dim, device=device)
        gen_params = G(z)
        y_gen_scaled = eval_cubic(gen_params, x_obs) / y_scale
        g_loss = -D(y_gen_scaled).mean()

        opt_G.zero_grad()
        g_loss.backward()
        opt_G.step()

        sched_G.step()
        sched_D.step()

        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            with torch.no_grad():
                z_eval = torch.randn(512, latent_dim, device=device)
                p_eval = G(z_eval)
                mean_p = p_eval.mean(dim=0).cpu().numpy()
                std_p = p_eval.std(dim=0).cpu().numpy()

            history["epoch"].append(epoch)
            history["a_mean"].append(float(mean_p[0]))
            history["b_mean"].append(float(mean_p[1]))
            history["c_mean"].append(float(mean_p[2]))
            history["a_std"].append(float(std_p[0]))
            history["b_std"].append(float(std_p[1]))
            history["c_std"].append(float(std_p[2]))
            history["d_loss"].append(float(d_loss.item()))
            history["g_loss"].append(float(g_loss.item()))
            history["w_dist"].append(float(w_dist.item()))

            if epoch == 1 or epoch % 250 == 0 or epoch == epochs:
                y_pred = (
                    mean_p[0] * np.array([1, 8, 27])
                    + mean_p[1] * np.array([1, 4, 9])
                    + mean_p[2] * np.array([1, 2, 3])
                )
                print(
                    f"Epoch {epoch:4d} | D_loss={d_loss.item():+7.4f} | G_loss={g_loss.item():+7.4f} | "
                    f"a={mean_p[0]:.4f}, b={mean_p[1]:.4f}, c={mean_p[2]:.4f} | "
                    f"f_hat(1,2,3)=({y_pred[0]:.2f}, {y_pred[1]:.2f}, {y_pred[2]:.2f})"
                )

    # 最终评估（采样 2048 个噪声向量）
    with torch.no_grad():
        z_final = torch.randn(2048, latent_dim, device=device)
        p_final = G(z_final).cpu().numpy()
    mean_final = p_final.mean(axis=0)
    std_final = p_final.std(axis=0)
    y_final = (
        mean_final[0] * np.array([1, 8, 27])
        + mean_final[1] * np.array([1, 4, 9])
        + mean_final[2] * np.array([1, 2, 3])
    )
    true_params = np.array([3.0, 2.0, 1.0])
    abs_err = np.abs(mean_final - true_params)

    print("-" * 82)
    print(
        f"[FINAL] Learned params: a = {mean_final[0]:.4f} ± {std_final[0]:.4f} (true 3.0, err {abs_err[0]:.4f})"
    )
    print(
        f"[FINAL]                 b = {mean_final[1]:.4f} ± {std_final[1]:.4f} (true 2.0, err {abs_err[1]:.4f})"
    )
    print(
        f"[FINAL]                 c = {mean_final[2]:.4f} ± {std_final[2]:.4f} (true 1.0, err {abs_err[2]:.4f})"
    )
    print(
        f"[FINAL] Reconstructed f_hat(1,2,3) = ({y_final[0]:.3f}, {y_final[1]:.3f}, {y_final[2]:.3f}) "
        f"vs Real (6.000, 34.000, 102.000)"
    )

    out_dir = Path(__file__).resolve().parent
    summary = {
        "seed": seed,
        "device": str(device),
        "epochs": epochs,
        "true_params": {"a": 3.0, "b": 2.0, "c": 1.0},
        "learned_mean": {
            "a": round(float(mean_final[0]), 6),
            "b": round(float(mean_final[1]), 6),
            "c": round(float(mean_final[2]), 6),
        },
        "learned_std": {
            "a": round(float(std_final[0]), 6),
            "b": round(float(std_final[1]), 6),
            "c": round(float(std_final[2]), 6),
        },
        "abs_error": {
            "a": round(float(abs_err[0]), 6),
            "b": round(float(abs_err[1]), 6),
            "c": round(float(abs_err[2]), 6),
        },
        "reconstructed_y": [round(float(v), 4) for v in y_final],
        "real_y": [6.0, 34.0, 102.0],
        "history": history,
    }
    (out_dir / "gan_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def plot_results(summary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    out_dir = Path(__file__).resolve().parent
    hist = summary["history"]
    epochs = hist["epoch"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), dpi=220)

    # Panel 1: 参数收敛曲线
    ax = axes[0]
    ax.plot(epochs, hist["a_mean"], label=r"$\hat{a}$ (True=3)", color="#1F4E79", linewidth=2.0)
    ax.plot(epochs, hist["b_mean"], label=r"$\hat{b}$ (True=2)", color="#D97706", linewidth=2.0)
    ax.plot(epochs, hist["c_mean"], label=r"$\hat{c}$ (True=1)", color="#0F766E", linewidth=2.0)
    ax.axhline(3.0, color="#1F4E79", linestyle="--", alpha=0.5, linewidth=1.2)
    ax.axhline(2.0, color="#D97706", linestyle="--", alpha=0.5, linewidth=1.2)
    ax.axhline(1.0, color="#0F766E", linestyle="--", alpha=0.5, linewidth=1.2)
    ax.set_title("(a) 生成器参数收敛过程", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("训练轮次 (Epoch)")
    ax.set_ylabel("参数估计值")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=9)

    # Panel 2: Wasserstein 距离与损失变化
    ax = axes[1]
    ax.plot(epochs, hist["w_dist"], label="Wasserstein 估计距离", color="#7C3AED", linewidth=1.8)
    ax.axhline(0.0, color="#64748B", linestyle="--", alpha=0.6, linewidth=1.0)
    ax.set_title("(b) 判别器 Wasserstein 距离收敛", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("训练轮次 (Epoch)")
    ax.set_ylabel(r"$\mathbb{E}[D(y_{\mathrm{real}})] - \mathbb{E}[D(y_{\mathrm{fake}})]$")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=9)

    # Panel 3: 真实曲线 vs GAN 生成曲线拟合
    ax = axes[2]
    x_grid = np.linspace(0.0, 3.3, 200)
    y_true = 3.0 * x_grid**3 + 2.0 * x_grid**2 + 1.0 * x_grid
    a_h = summary["learned_mean"]["a"]
    b_h = summary["learned_mean"]["b"]
    c_h = summary["learned_mean"]["c"]
    y_gen = a_h * x_grid**3 + b_h * x_grid**2 + c_h * x_grid

    ax.plot(x_grid, y_true, label=r"真实函数 $3x^3+2x^2+x$", color="#1F4E79", linewidth=2.4)
    ax.plot(
        x_grid,
        y_gen,
        label=rf"GAN 学习曲线 ${a_h:.3f}x^3+{b_h:.3f}x^2+{c_h:.3f}x$",
        color="#DC2626",
        linestyle="--",
        linewidth=2.2,
    )
    ax.scatter([1, 2, 3], [6, 34, 102], color="#0F172A", s=55, zorder=5, label="观测样本 (1,6),(2,34),(3,102)")
    ax.set_title("(c) 三次函数曲线拟合对比", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=8.5, loc="upper left")

    plt.tight_layout()
    fig_path = out_dir / "gan_cubic_convergence.png"
    plt.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved {fig_path}")


if __name__ == "__main__":
    summary = train_gan()
    try:
        plot_results(summary)
    except ImportError:
        print("[WARN] matplotlib not installed in current env; skipping plot.")
