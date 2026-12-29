"""
Exploratory Data Analysis (EDA) for QEvasion and EZ-STANCE via the unified adapter.
Generates statistical summaries (outputs/eda_summary.json) and publication-grade figures:
  - figures/fig1_label_distribution.png
  - figures/fig2_length_and_truncation.png
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from datasets import load_dataset
from transformers import AutoTokenizer

from src.adapter import load_ezstance_splits, load_qevasion_full_and_splits
from src.utils import format_pair, save_json

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PALETTE_3 = {
    "Clear Reply": "#1F4E79",
    "Ambivalent Reply": "#D97706",
    "Clear Non-Reply": "#0F766E",
}


def word_count(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).apply(lambda s: len(s.split()))


def char_count(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.len()


def run_eda() -> dict:
    qa_adapter, qa_full, qa_sub, qa_val, qa_test, qa_meta = load_qevasion_full_and_splits()
    ez_adapter, ez_tr, ez_val, ez_test, ez_meta = load_ezstance_splits()

    # Load raw QEvasion to inspect exact raw missing rates & dtypes before any mapping
    raw_ds = load_dataset("ailsntua/QEvasion")
    raw_tr = raw_ds["train"].to_pandas()
    raw_te = raw_ds["test"].to_pandas()

    def raw_null_stats(df: pd.DataFrame) -> dict:
        out = {}
        for col in df.columns:
            s = df[col]
            null_cnt = int(s.isna().sum())
            empty_cnt = int((s.fillna("").astype(str).str.strip() == "").sum())
            out[col] = {
                "dtype": str(s.dtype),
                "null_count": null_cnt,
                "null_rate": round(null_cnt / len(df), 4),
                "empty_or_null_count": empty_cnt,
                "empty_or_null_rate": round(empty_cnt / len(df), 4),
            }
        return out

    # Duplicate check (exact (question, interview_answer) pairs)
    tr_dup_qa = int(qa_full.duplicated(subset=["text_a", "text_b"]).sum())
    te_dup_qa = int(qa_test.duplicated(subset=["text_a", "text_b"]).sum())
    tr_te_exact_overlap = int(
        len(
            set(zip(qa_full["text_a"], qa_full["text_b"])).intersection(
                set(zip(qa_test["text_a"], qa_test["text_b"]))
            )
        )
    )

    # Length statistics (words & chars)
    for df in [qa_full, qa_sub, qa_val, qa_test, ez_tr, ez_val, ez_test]:
        df["a_words"] = word_count(df["text_a"])
        df["b_words"] = word_count(df["text_b"])
        df["a_chars"] = char_count(df["text_a"])
        df["b_chars"] = char_count(df["text_b"])

    # Token length statistics with ModernBERT tokenizer
    tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
    tr_pairs = [format_pair(a, b, "qa_tags") for a, b in zip(qa_full["text_a"], qa_full["text_b"])]
    te_pairs = [format_pair(a, b, "qa_tags") for a, b in zip(qa_test["text_a"], qa_test["text_b"])]
    tr_tok_lens = np.array([len(ids) for ids in tok(tr_pairs, truncation=False, add_special_tokens=True)["input_ids"]])
    te_tok_lens = np.array([len(ids) for ids in tok(te_pairs, truncation=False, add_special_tokens=True)["input_ids"]])
    qa_full["tok_len"] = tr_tok_lens
    qa_test["tok_len"] = te_tok_lens

    trunc_stats = {}
    for cap in [256, 512, 1024, 1536, 2048]:
        trunc_stats[str(cap)] = {
            "train_covered_pct": round(float((tr_tok_lens <= cap).mean() * 100), 2),
            "train_truncated_pct": round(float((tr_tok_lens > cap).mean() * 100), 2),
            "test_covered_pct": round(float((te_tok_lens <= cap).mean() * 100), 2),
            "test_truncated_pct": round(float((te_tok_lens > cap).mean() * 100), 2),
        }

    # Coarse-to-fine cross-tabulation (train) & agreement (test)
    crosstab_tr = pd.crosstab(qa_full["fine_label"], qa_full["label"]).to_dict()
    fine_to_coarse = qa_adapter.cfg["fine_to_coarse"]
    tr_hierarchy_consistent = float(
        (qa_full["fine_label"].map(fine_to_coarse) == qa_full["label"]).mean()
    )
    te_hierarchy_consistent = float(
        (qa_test["fine_label"].map(fine_to_coarse) == qa_test["label"]).mean()
    )
    te_annotator_agree = qa_test["fine_label_agreement"].value_counts().sort_index().to_dict()

    # President & interview leakage statistics
    pres_train = qa_full["president"].replace("", "MISSING").value_counts().to_dict()
    pres_test = qa_test["president"].replace("", "MISSING").value_counts().to_dict()
    tr_unique_urls = int(qa_full["group"].nunique())
    te_unique_urls = int(qa_test["group"].nunique())
    overlap_urls = set(qa_full["group"]).intersection(set(qa_test["group"]))
    te_overlap_rows = int(qa_test["group"].isin(overlap_urls).sum())

    # Per-class length summary
    len_by_class = {}
    for cls in qa_adapter.classes:
        sub = qa_full[qa_full["label"] == cls]
        len_by_class[cls] = {
            "count": int(len(sub)),
            "pct": round(len(sub) / len(qa_full) * 100, 2),
            "q_words_mean": round(float(sub["a_words"].mean()), 2),
            "q_words_median": round(float(sub["a_words"].median()), 2),
            "a_words_mean": round(float(sub["b_words"].mean()), 2),
            "a_words_median": round(float(sub["b_words"].median()), 2),
            "a_words_p90": round(float(sub["b_words"].quantile(0.90)), 2),
            "tok_len_mean": round(float(sub["tok_len"].mean()), 2),
            "tok_len_median": round(float(sub["tok_len"].median()), 2),
            "tok_gt_512_pct": round(float((sub["tok_len"] > 512).mean() * 100), 2),
        }

    # EZ-STANCE summary
    ez_summary = {
        "n_train": int(len(ez_tr)),
        "n_val": int(len(ez_val)),
        "n_test": int(len(ez_test)),
        "train_labels": ez_tr["label"].value_counts().to_dict(),
        "val_labels": ez_val["label"].value_counts().to_dict(),
        "test_labels": ez_test["label"].value_counts().to_dict(),
        "train_avg_a_words": round(float(ez_tr["a_words"].mean()), 2),
        "train_avg_b_words": round(float(ez_tr["b_words"].mean()), 2),
        "test_avg_a_words": round(float(ez_test["a_words"].mean()), 2),
        "test_avg_b_words": round(float(ez_test["b_words"].mean()), 2),
        "train_avg_a_chars": round(float(ez_tr["a_chars"].mean()), 2),
        "train_avg_b_chars": round(float(ez_tr["b_chars"].mean()), 2),
        "test_avg_a_chars": round(float(ez_test["a_chars"].mean()), 2),
        "test_avg_b_chars": round(float(ez_test["b_chars"].mean()), 2),
        "train_test_target_overlap": int(ez_meta["train_test_target_overlap"]),
    }

    summary = {
        "qevasion_meta": qa_meta,
        "ezstance_meta": ez_meta,
        "table1_stats": {
            "qevasion_train": {
                "samples": int(len(qa_full)),
                "missing_core": 0,
                "avg_q_words": round(float(qa_full["a_words"].mean()), 2),
                "avg_a_words": round(float(qa_full["b_words"].mean()), 2),
                "avg_q_chars": round(float(qa_full["a_chars"].mean()), 2),
                "avg_a_chars": round(float(qa_full["b_chars"].mean()), 2),
                "avg_tokens": round(float(tr_tok_lens.mean()), 2),
                "max_a_words": int(qa_full["b_words"].max()),
                "max_tokens": int(tr_tok_lens.max()),
            },
            "qevasion_test": {
                "samples": int(len(qa_test)),
                "missing_core": 0,
                "avg_q_words": round(float(qa_test["a_words"].mean()), 2),
                "avg_a_words": round(float(qa_test["b_words"].mean()), 2),
                "avg_q_chars": round(float(qa_test["a_chars"].mean()), 2),
                "avg_a_chars": round(float(qa_test["b_chars"].mean()), 2),
                "avg_tokens": round(float(te_tok_lens.mean()), 2),
                "max_a_words": int(qa_test["b_words"].max()),
                "max_tokens": int(te_tok_lens.max()),
            },
            "ezstance_train": {
                "samples": int(len(ez_tr)),
                "missing_core": 0,
                "avg_q_words": ez_summary["train_avg_a_words"],
                "avg_a_words": ez_summary["train_avg_b_words"],
            },
            "ezstance_val": {
                "samples": int(len(ez_val)),
                "missing_core": 0,
                "avg_q_words": round(float(ez_val["a_words"].mean()), 2),
                "avg_a_words": round(float(ez_val["b_words"].mean()), 2),
            },
            "ezstance_test": {
                "samples": int(len(ez_test)),
                "missing_core": 0,
                "avg_q_words": ez_summary["test_avg_a_words"],
                "avg_a_words": ez_summary["test_avg_b_words"],
            },
        },
        "raw_missing_train": raw_null_stats(raw_tr),
        "raw_missing_test": raw_null_stats(raw_te),
        "duplicates": {
            "train_exact_qa_dups": tr_dup_qa,
            "test_exact_qa_dups": te_dup_qa,
            "train_test_exact_qa_overlap": tr_te_exact_overlap,
        },
        "clarity_dist_train": qa_full["label"].value_counts().reindex(qa_adapter.classes).to_dict(),
        "clarity_dist_val": qa_val["label"].value_counts().reindex(qa_adapter.classes).to_dict(),
        "clarity_dist_test": qa_test["label"].value_counts().reindex(qa_adapter.classes).to_dict(),
        "evasion_dist_train": qa_full["fine_label"].value_counts().to_dict(),
        "evasion_dist_test_majority": qa_test["fine_label"].value_counts().to_dict(),
        "hierarchy_consistency": {
            "train_fine_to_coarse_exact_match": round(tr_hierarchy_consistent, 6),
            "test_majority_fine_to_coarse_match": round(te_hierarchy_consistent, 6),
            "test_annotator_agreement_counts": {str(k): int(v) for k, v in te_annotator_agree.items()},
            "train_crosstab": crosstab_tr,
        },
        "leakage_audit": {
            "president_train": pres_train,
            "president_test": pres_test,
            "train_unique_urls": tr_unique_urls,
            "test_unique_urls": te_unique_urls,
            "overlapping_urls_count": len(overlap_urls),
            "test_samples_from_overlapping_urls": te_overlap_rows,
            "test_overlap_pct": round(te_overlap_rows / len(qa_test) * 100, 2),
        },
        "length_by_clarity_train": len_by_class,
        "modernbert_truncation_coverage": trunc_stats,
        "ezstance_summary": ez_summary,
    }

    save_json(PROJECT_ROOT / "outputs" / "eda_summary.json", summary)

    # =========================================================================
    # Figure 1: Clarity (3-class) + Evasion (9-class, parent color-coded)
    # =========================================================================
    fig_dir = PROJECT_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0), dpi=240, gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left: grouped normalized % + raw counts on bars for Train vs Test clarity_label
    ax = axes[0]
    classes = qa_adapter.classes
    tr_cnts = np.array([summary["clarity_dist_train"][c] for c in classes])
    te_cnts = np.array([summary["clarity_dist_test"][c] for c in classes])
    tr_pcts = tr_cnts / tr_cnts.sum() * 100
    te_pcts = te_cnts / te_cnts.sum() * 100

    x = np.arange(len(classes))
    w = 0.36
    b1 = ax.bar(x - w / 2, tr_pcts, width=w, color="#1F4E79", edgecolor="white", label=f"训练集 (n={len(qa_full)})")
    b2 = ax.bar(x + w / 2, te_pcts, width=w, color="#D97706", edgecolor="white", label=f"测试集 (n={len(qa_test)})")
    for rect, cnt, pct in zip(b1, tr_cnts, tr_pcts):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.2,
                f"{pct:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=8.8, color="#1F4E79", fontweight="bold")
    for rect, cnt, pct in zip(b2, te_cnts, te_pcts):
        ax.text(rect.get_x() + rect.get_width() / 2, rect.get_height() + 1.2,
                f"{pct:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=8.8, color="#B45309", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["Clear Reply\n(明确回答)", "Ambivalent Reply\n(含糊/矛盾)", "Clear Non-Reply\n(明确不回答)"], fontsize=9.5)
    ax.set_ylabel("样本占比 (%)", fontsize=10.5)
    ax.set_ylim(0, 82)
    ax.set_title("(a) 高层清晰度标签 clarity_label 分布（训练 vs 测试）", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.55)
    ax.legend(frameon=True, fontsize=9.2, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: 9-class evasion_label horizontal bars colored by coarse parent class
    ax2 = axes[1]
    ev_series = qa_full["fine_label"].value_counts().sort_values(ascending=True)
    bar_colors = [PALETTE_3[fine_to_coarse[lbl]] for lbl in ev_series.index]
    bars = ax2.barh(ev_series.index, ev_series.values, color=bar_colors, edgecolor="white", height=0.72)
    for bar, val in zip(bars, ev_series.values):
        ax2.text(val + 14, bar.get_y() + bar.get_height() / 2,
                 f"{val} ({val / len(qa_full) * 100:.1f}%)", va="center", ha="left", fontsize=8.8, color="#1E293B")
    ax2.set_xlim(0, ev_series.max() * 1.24)
    ax2.set_xlabel("训练集样本数", fontsize=10.5)
    ax2.set_title("(b) 细粒度回避策略 evasion_label 分布（按所属高层类着色）", fontsize=11.5, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.55)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    from matplotlib.patches import Patch
    legend_handles = [Patch(facecolor=PALETTE_3[c], label=c) for c in classes]
    ax2.legend(handles=legend_handles, title="所属高层清晰度类", fontsize=8.5, title_fontsize=8.8, loc="lower right", frameon=True)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_label_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # Figure 2: Question/Answer Length Boxplots + ModernBERT Token Truncation CDF
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.7), dpi=240)

    # Panel (a): Question word length KDE by clarity_label
    ax = axes[0]
    for cls in classes:
        sub = qa_full[qa_full["label"] == cls]["a_words"]
        sns.kdeplot(sub.clip(upper=60), ax=ax, label=f"{cls} (中位 {int(sub.median())})",
                    color=PALETTE_3[cls], linewidth=2.0, fill=True, alpha=0.14)
    ax.set_title("(a) 问题长度分布 (question 词数)", fontsize=11, fontweight="bold")
    ax.set_xlabel("词数（截断展示至 60 词）")
    ax.set_ylabel("核密度估计")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.2, frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (b): Answer word length boxplot by clarity_label
    ax = axes[1]
    order = classes
    sns.boxplot(
        data=qa_full, x="label", y="b_words", hue="label", order=order,
        palette=PALETTE_3, ax=ax, showfliers=False, width=0.52, legend=False
    )
    for idx, cls in enumerate(order):
        med = qa_full[qa_full["label"] == cls]["b_words"].median()
        mean_v = qa_full[qa_full["label"] == cls]["b_words"].mean()
        q75 = qa_full[qa_full["label"] == cls]["b_words"].quantile(0.75)
        ax.text(
            idx, q75 + 22, f"中位 {int(med)} / 均值 {mean_v:.0f}",
            ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        )
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Clear Reply", "Ambivalent", "Clear Non-Reply"], fontsize=9)
    ax.set_xlabel("清晰度标签")
    ax.set_ylabel("回答词数 (不含极端离群点)")
    ax.set_title("(b) 回答长度按清晰度对比", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): ModernBERT token-length CDF & truncation loss markers
    ax = axes[2]
    sorted_tr = np.sort(tr_tok_lens)
    cdf_tr = np.arange(1, len(sorted_tr) + 1) / len(sorted_tr) * 100
    sorted_te = np.sort(te_tok_lens)
    cdf_te = np.arange(1, len(sorted_te) + 1) / len(sorted_te) * 100

    ax.plot(sorted_tr, cdf_tr, color="#1F4E79", linewidth=2.2, label="训练集 (n=3448)")
    ax.plot(sorted_te, cdf_te, color="#D97706", linewidth=2.0, linestyle="--", label="测试集 (n=308)")
    for cap, col, lbl_pos in [(256, "#DC2626", 14), (512, "#7C3AED", 44), (1536, "#0F766E", 76)]:
        cov = trunc_stats[str(cap)]["test_covered_pct"]
        ax.axvline(cap, color=col, linestyle=":", linewidth=1.6)
        ax.text(
            cap + 24, lbl_pos, f"{cap} tok\n测试覆盖 {cov:.1f}%",
            color=col, fontsize=8.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=col, alpha=0.88, linewidth=0.7),
        )
    ax.set_xlim(0, 2000)
    ax.set_ylim(0, 103)
    ax.set_title("(c) 句对子词长度 CDF 与截断覆盖率", fontsize=11, fontweight="bold")
    ax.set_xlabel("ModernBERT Token 长度（[Q] q [A] a）")
    ax.set_ylabel("累计覆盖比例 (%)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, loc="lower right", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_length_and_truncation.png", bbox_inches="tight")
    plt.close(fig)

    print("=== EDA SUMMARY ===")
    print(f"QEvasion train={len(qa_full)} (avg Q={summary['table1_stats']['qevasion_train']['avg_q_words']}w, "
          f"avg A={summary['table1_stats']['qevasion_train']['avg_a_words']}w, max tok={summary['table1_stats']['qevasion_train']['max_tokens']})")
    print(f"QEvasion test={len(qa_test)} (avg Q={summary['table1_stats']['qevasion_test']['avg_q_words']}w, "
          f"avg A={summary['table1_stats']['qevasion_test']['avg_a_words']}w, max tok={summary['table1_stats']['qevasion_test']['max_tokens']})")
    print("ModernBERT token coverage:", trunc_stats)
    print(f"Train-test URL overlap: {te_overlap_rows}/{len(qa_test)} ({te_overlap_rows/len(qa_test)*100:.2f}%)")
    print(f"Hierarchy exact consistency: train={tr_hierarchy_consistent*100:.2f}%, test(majority)={te_hierarchy_consistent*100:.2f}%")
    print(f"EZ-STANCE train={len(ez_tr)}, val={len(ez_val)}, test={len(ez_test)}, target overlap={ez_meta['train_test_target_overlap']}")
    print("Figures saved: figures/fig1_label_distribution.png, figures/fig2_length_and_truncation.png")
    return summary


if __name__ == "__main__":
    run_eda()
