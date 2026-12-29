"""
Master Post-Experiment Analysis, Model Attribution (TF-IDF LR Weights + ModernBERT Input*Gradient Saliency),
Error-Case Mining, Stratified Evaluation (URL overlap, President, Length Buckets, Fine-Grained Evasion),
and Publication-Grade Figure Generation.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import logging
logging.getLogger("kernels").setLevel(logging.ERROR)
logging.getLogger("kernels._internals.hf_hub").setLevel(logging.ERROR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from src.adapter import load_ezstance_splits, load_qevasion_full_and_splits
from src.train_modernbert import BACKBONE_NAME, ModernBERTHierarchicalClassifier
from src.utils import compute_classification_metrics, format_pair, get_device, load_json, save_json

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def compute_modernbert_token_saliency(
    model: ModernBERTHierarchicalClassifier,
    tokenizer,
    text_a: str,
    text_b: str,
    target_class_idx: int,
    max_length: int,
    device: torch.device,
    top_k: int = 8,
) -> List[dict]:
    """Compute Input * Gradient L2 token saliency for ModernBERT's predicted coarse class."""
    model.eval()
    text = format_pair(text_a, text_b, "qa_tags")
    enc = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    emb_layer = model.encoder.get_input_embeddings()
    raw_emb = emb_layer(input_ids).detach().clone().requires_grad_(True)

    # Forward using inputs_embeds
    out = model.encoder(inputs_embeds=raw_emb, attention_mask=attention_mask)
    seq = out.last_hidden_state
    cls_vec = seq[:, 0, :]
    mask = attention_mask.unsqueeze(-1).type_as(seq)
    mean_vec = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
    pooled = model.pool_proj(torch.cat([cls_vec, mean_vec], dim=-1))
    logits_c = model.coarse_head(pooled)
    score = logits_c[0, target_class_idx]

    model.zero_grad(set_to_none=True)
    score.backward()
    grad = raw_emb.grad[0]  # (L, H)
    emb_val = raw_emb.detach()[0]
    sal = (grad * emb_val).norm(dim=-1).cpu().numpy()  # (L,)
    sal = sal / (sal.sum() + 1e-8)

    tokens = tokenizer.convert_ids_to_tokens(input_ids[0].cpu().tolist())
    # Merge subwords roughly into readable word pieces and ignore pure punctuation/special tokens
    special = set(tokenizer.all_special_tokens) | {"[", "]", "Q", "A"}
    words = []
    cur_w = ""
    cur_s = 0.0
    for tok, sc in zip(tokens, sal):
        if tok in tokenizer.all_special_tokens:
            continue
        clean = tok.replace("Ġ", " ").replace("▁", " ")
        if clean.startswith(" ") or not cur_w:
            if cur_w.strip():
                words.append((cur_w.strip(), float(cur_s)))
            cur_w = clean.strip()
            cur_s = float(sc)
        else:
            cur_w += clean
            cur_s += float(sc)
    if cur_w.strip():
        words.append((cur_w.strip(), float(cur_s)))

    # Aggregate same lowercase content words
    agg: Dict[str, float] = {}
    stop = {"the", "a", "an", "to", "of", "and", "in", "is", "it", "that", "for", "on", "with", "as", "be", "at", "by", "this", "are", "was", "or", "from", ".", ",", "?", "!", ":", ";", "-", "'s", "\"", "q", "a", "[q]", "[a]"}
    for w, sc in words:
        wl = w.lower().strip(".,?!:;\"'()[]")
        if len(wl) < 2 or wl in stop:
            continue
        agg[wl] = agg.get(wl, 0.0) + sc

    top_items = sorted(agg.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return [{"token": k, "saliency": round(v, 4)} for k, v in top_items]


def main() -> None:
    out_dir = PROJECT_ROOT / "outputs"
    fig_dir = PROJECT_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    adapter, tr_full, tr_sub, val_df, test_df, meta = load_qevasion_full_and_splits()
    classes = adapter.classes
    fine_classes = adapter.cfg["fine_classes"]

    m_tfidf = load_json(out_dir / "metrics_tfidf.json")
    m_bge = load_json(out_dir / "metrics_bge.json")
    m_mb_all = load_json(out_dir / "metrics_modernbert_all.json")
    m_ez = load_json(out_dir / "metrics_transfer_ezstance.json")

    # Determine best ModernBERT variant on official test
    mb_variants = list(m_mb_all.keys())
    best_mb_name = max(mb_variants, key=lambda k: m_mb_all[k]["test_metrics"]["macro_f1"])
    best_mb = m_mb_all[best_mb_name]
    print(f"[ANALYZE] Best ModernBERT variant: {best_mb_name} (Test Macro-F1={best_mb['test_metrics']['macro_f1']:.4f})")

    # -------------------------------------------------------------------------
    # 1) Master Summary Table (CSV & JSON)
    # -------------------------------------------------------------------------
    summary_rows = [
        ("Majority Baseline", "QEvasion", m_tfidf["test_models"]["majority"], "恒预测 Ambivalent Reply"),
        ("Length-Only Shortcut (8 dims)", "QEvasion", m_tfidf["test_models"]["length_only_shortcut"], "仅用长度特征，揭示表面捷径"),
        ("TF-IDF (unigram) + LR", "QEvasion", m_tfidf["test_models"]["tfidf_unigram_bal"], "balanced, [Q]/[A]"),
        ("TF-IDF (1,2-gram) + LR", "QEvasion", m_tfidf["test_models"]["tfidf_bigram_bal"], "balanced, 50k词表"),
        ("TF-IDF (1,2-gram, unweighted)", "QEvasion", m_tfidf["test_models"]["tfidf_bigram_unweighted"], "不加权：高Acc但低Macro-F1"),
        ("BGE-small-en-v1.5 (Joint 384d) + LR", "QEvasion", m_bge["test_metrics"]["bge_joint_qa_tags"], "冻结句向量联合编码"),
        ("BGE-small-en-v1.5 (Bi-Interaction 1536d) + LR", "QEvasion", m_bge["test_metrics"]["bge_bi_interaction"], "[u,v,|u-v|,u*v] 显式交互"),
        ("ModernBERT-base (Short 256 tok)", "QEvasion", m_mb_all["modernbert_short256"]["test_metrics"], "截断至256 tok（仅覆盖35.7%）"),
        ("ModernBERT-base (Long 1536 tok)", "QEvasion", m_mb_all["modernbert_long1536"]["test_metrics"], "ACL 2025原生RoPE长上下文（覆盖99.7%）"),
        ("ModernBERT-base (Long 1536 + Hier-MTL)", "QEvasion", m_mb_all["modernbert_hier_mtl"]["test_metrics"], "长上下文+9类辅助头+粗细KL一致性"),
        ("EZ-STANCE Majority Baseline", "EZ-STANCE", m_ez["models"]["ezstance_majority"], "恒预测 FAVOR (3类近均衡)"),
        ("EZ-STANCE TF-IDF (1,2-gram) + LR", "EZ-STANCE", m_ez["models"]["ezstance_tfidf_lr"], "同流水线目标域词袋基线"),
        ("Direct Transfer: Zero-Shot 3->3 Proj", "EZ-STANCE", m_ez["models"]["direct_transfer_zeroshot_proj"], "QEvasion模型直投3类立场"),
        ("Direct Transfer: Frozen QEvasion Enc + LR", "EZ-STANCE", m_ez["models"]["direct_transfer_frozen_probe"], "冻结源域ModernBERT表征+线性探针"),
        ("Adapted ModernBERT-base (EZ-STANCE FT)", "EZ-STANCE", m_ez["models"]["adapted_modernbert_ft"], "同架构目标域微调（零样本未见目标）"),
    ]

    master_df = pd.DataFrame([
        {
            "model": name,
            "dataset": ds,
            "accuracy": m["accuracy"],
            "macro_precision": m["macro_precision"],
            "macro_recall": m["macro_recall"],
            "macro_f1": m["macro_f1"],
            "notes": note,
        }
        for name, ds, m, note in summary_rows
    ])
    master_df.to_csv(out_dir / "metrics_summary.csv", index=False, encoding="utf-8-sig")

    # -------------------------------------------------------------------------
    # 2) Figure 3: 3-Model Confusion Matrix Comparison (TF-IDF vs BGE vs Best ModernBERT)
    # -------------------------------------------------------------------------
    cm_specs = [
        ("TF-IDF (1,2-gram) + LR", m_tfidf["test_models"]["tfidf_bigram_bal"]),
        ("BGE-small Bi-Encoder + LR", m_bge["test_metrics"]["bge_bi_interaction"]),
        (
            "ModernBERT Long+Hier-MTL" if best_mb_name == "modernbert_hier_mtl" else f"ModernBERT ({best_mb_name})",
            best_mb["test_metrics"],
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.6), dpi=240)
    short_lbls = ["Clear\nReply", "Ambivalent\nReply", "Clear\nNon-Reply"]
    for ax, (title, m) in zip(axes, cm_specs):
        cm = np.array(m["confusion_matrix"])
        cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        annot = np.empty_like(cm, dtype=object)
        for i in range(3):
            for j in range(3):
                annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"
        sns.heatmap(
            cm_norm, annot=annot, fmt="", cmap="Blues", vmin=0.0, vmax=0.88,
            xticklabels=short_lbls, yticklabels=short_lbls, cbar=False,
            linewidths=0.8, linecolor="white", annot_kws={"fontsize": 9.5, "fontweight": "bold"}, ax=ax
        )
        ax.set_title(f"{title}\nAcc={m['accuracy']:.4f} | Macro-F1={m['macro_f1']:.4f}", fontsize=10.8, fontweight="bold")
        ax.set_xlabel("预测标签")
        ax.set_ylabel("真实标签" if ax is axes[0] else "")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_confusion_matrices.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 3) Figure 4: Model Progression & Per-Class F1 + Hierarchy Analysis
    # -------------------------------------------------------------------------
    prog_names = [
        "多数类基线",
        "仅长度捷径",
        "TF-IDF+LR\n(bigram)",
        "BGE-small\n(交互表示)",
        "ModernBERT\n(256截断)",
        "ModernBERT\n(1536长文)",
        "ModernBERT\n(长文+层次MTL)",
    ]
    prog_metrics = [
        m_tfidf["test_models"]["majority"],
        m_tfidf["test_models"]["length_only_shortcut"],
        m_tfidf["test_models"]["tfidf_bigram_bal"],
        m_bge["test_metrics"]["bge_bi_interaction"],
        m_mb_all["modernbert_short256"]["test_metrics"],
        m_mb_all["modernbert_long1536"]["test_metrics"],
        m_mb_all["modernbert_hier_mtl"]["test_metrics"],
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.0), dpi=240, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Macro-F1 + Per-Class F1 grouped comparison
    ax = axes[0]
    x = np.arange(len(prog_names))
    w = 0.20
    macro_f1s = [m["macro_f1"] for m in prog_metrics]
    cr_f1s = [m["per_class"]["Clear Reply"]["f1"] for m in prog_metrics]
    am_f1s = [m["per_class"]["Ambivalent Reply"]["f1"] for m in prog_metrics]
    cnr_f1s = [m["per_class"]["Clear Non-Reply"]["f1"] for m in prog_metrics]

    ax.bar(x - 1.5 * w, cr_f1s, width=w, color="#1F4E79", label="Clear Reply F1")
    ax.bar(x - 0.5 * w, am_f1s, width=w, color="#D97706", label="Ambivalent Reply F1")
    ax.bar(x + 0.5 * w, cnr_f1s, width=w, color="#0F766E", label="Clear Non-Reply F1")
    b_m = ax.bar(x + 1.5 * w, macro_f1s, width=w, color="#DC2626", label="Macro-F1 (主指标)")
    for rect, v in zip(b_m, macro_f1s):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.014, f"{v:.3f}", ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#B91C1C")
    ax.set_xticks(x)
    ax.set_xticklabels(prog_names, fontsize=8.4)
    ax.set_ylim(0, 0.94)
    ax.set_ylabel("F1 分数")
    ax.set_title("(a) QEvasion 全系列模型与各类别 F1 对比（测试集 n=308）", fontsize=11.2, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(ncol=2, fontsize=8.4, frameon=True, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Fine-grained 9-class error rate breakdown for Best ModernBERT on Test
    ax2 = axes[1]
    pred_best = pd.read_csv(out_dir / f"predictions_{best_mb_name}.csv")
    fine_stats = []
    for fcls in fine_classes:
        sub = pred_best[pred_best["fine_label_maj"] == fcls]
        if len(sub) > 0:
            fine_stats.append({
                "fine_label": fcls,
                "n": len(sub),
                "acc": float(sub["correct"].mean()),
                "err_rate": float(1.0 - sub["correct"].mean()),
            })
    df_fs = pd.DataFrame(fine_stats).sort_values("err_rate", ascending=True)
    bar_cols = ["#DC2626" if r >= 0.45 else ("#D97706" if r >= 0.25 else "#0F766E") for r in df_fs["err_rate"]]
    bars = ax2.barh(df_fs["fine_label"], df_fs["err_rate"] * 100, color=bar_cols, edgecolor="white", height=0.68)
    for bar, (_, row) in zip(bars, df_fs.iterrows()):
        ax2.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2,
                 f"{row['err_rate']*100:.1f}% (n={int(row['n'])})", va="center", fontsize=8.4, color="#1E293B")
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("高层清晰度误判率 (%)")
    ax2.set_title("(b) 最佳模型按细粒度回避策略分解误判率", fontsize=11.2, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_modernbert_ablations.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 4) Figure 5: Cross-Scenario Transfer (QEvasion -> EZ-STANCE)
    # -------------------------------------------------------------------------
    ez_specs = [
        ("多数类基线\n(FAVOR)", m_ez["models"]["ezstance_majority"]),
        ("直接迁移 A\n(零样本3→3投影)", m_ez["models"]["direct_transfer_zeroshot_proj"]),
        ("目标域基线\n(TF-IDF+LR)", m_ez["models"]["ezstance_tfidf_lr"]),
        ("直接迁移 B\n(冻结源表征+LR)", m_ez["models"]["direct_transfer_frozen_probe"]),
        ("适配后训练\n(ModernBERT微调)", m_ez["models"]["adapted_modernbert_ft"]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.7), dpi=240, gridspec_kw={"width_ratios": [1.35, 1.0]})
    ax = axes[0]
    x = np.arange(len(ez_specs))
    w = 0.25
    accs = [m["accuracy"] for _, m in ez_specs]
    mf1s = [m["macro_f1"] for _, m in ez_specs]
    b1 = ax.bar(x - w / 2, accs, width=w, color="#1F4E79", label="Accuracy")
    b2 = ax.bar(x + w / 2, mf1s, width=w, color="#0F766E", label="Macro-F1 (主指标)")
    for rect, v in zip(b1, accs):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.3, color="#1F4E79")
    for rect, v in zip(b2, mf1s):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#0F766E")
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in ez_specs], fontsize=8.8)
    ax.set_ylim(0, 0.96)
    ax.set_ylabel("得分")
    ax.set_title("(a) EZ-STANCE (零样本未见目标测试集 n=7798) 迁移对比", fontsize=11.0, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Right: Adapted ModernBERT confusion matrix on EZ-STANCE
    ax2 = axes[1]
    cm_ez = np.array(m_ez["models"]["adapted_modernbert_ft"]["confusion_matrix"])
    cm_ez_n = cm_ez / np.maximum(cm_ez.sum(axis=1, keepdims=True), 1)
    ann = np.empty_like(cm_ez, dtype=object)
    for i in range(3):
        for j in range(3):
            ann[i, j] = f"{cm_ez[i, j]}\n({cm_ez_n[i, j]*100:.1f}%)"
    sns.heatmap(
        cm_ez_n, annot=ann, fmt="", cmap="Teal" if False else "YlGnBu", vmin=0.0, vmax=0.88,
        xticklabels=["FAVOR", "AGAINST", "NONE"], yticklabels=["FAVOR", "AGAINST", "NONE"],
        cbar=False, linewidths=0.8, linecolor="white", annot_kws={"fontsize": 9.5, "fontweight": "bold"}, ax=ax2
    )
    ax2.set_title(
        f"(b) 适配后 ModernBERT-base 混淆矩阵\nMacro-F1={m_ez['models']['adapted_modernbert_ft']['macro_f1']:.4f}",
        fontsize=11.0, fontweight="bold",
    )
    ax2.set_xlabel("预测立场")
    ax2.set_ylabel("真实立场")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig5_transfer_ezstance.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 5) Stratified Evaluation: URL Leakage + Answer-Length Buckets + President (Val)
    # -------------------------------------------------------------------------
    test_words = test_df["text_b"].astype(str).apply(lambda s: len(s.split())).to_numpy()
    buckets = [
        ("<100词 (短)", test_words < 100),
        ("100–300词 (中)", (test_words >= 100) & (test_words < 300)),
        ("300–600词 (长)", (test_words >= 300) & (test_words < 600)),
        (">600词 (超长)", test_words >= 600),
    ]
    pred_files = {
        "TF-IDF+LR": pd.read_csv(out_dir / "predictions_tfidf_bigram_bal.csv"),
        "ModernBERT-256": pd.read_csv(out_dir / "predictions_modernbert_short256.csv"),
        "ModernBERT-1536": pd.read_csv(out_dir / "predictions_modernbert_long1536.csv"),
        "ModernBERT-HierMTL": pd.read_csv(out_dir / "predictions_modernbert_hier_mtl.csv"),
    }

    strat_res = {"length_buckets": {}, "url_leakage": {}}
    for mname, pdf in pred_files.items():
        strat_res["length_buckets"][mname] = {}
        for bname, mask in buckets:
            m_b = compute_classification_metrics(pdf["gold"].to_numpy()[mask].tolist(), pdf["prediction"].to_numpy()[mask].tolist(), classes)
            strat_res["length_buckets"][mname][bname] = {"n": int(mask.sum()), "acc": m_b["accuracy"], "macro_f1": m_b["macro_f1"]}

        ov = pdf["in_train_url"].to_numpy() == 1
        un = ~ov
        m_ov = compute_classification_metrics(pdf["gold"].to_numpy()[ov].tolist(), pdf["prediction"].to_numpy()[ov].tolist(), classes)
        m_un = compute_classification_metrics(pdf["gold"].to_numpy()[un].tolist(), pdf["prediction"].to_numpy()[un].tolist(), classes)
        strat_res["url_leakage"][mname] = {
            "seen_url_n": int(ov.sum()), "seen_url_macro_f1": m_ov["macro_f1"], "seen_url_acc": m_ov["accuracy"],
            "unseen_url_n": int(un.sum()), "unseen_url_macro_f1": m_un["macro_f1"], "unseen_url_acc": m_un["accuracy"],
        }

    # Plot Figure 6: Length-bucket Macro-F1 + URL Leakage Audit
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.7), dpi=240)
    ax = axes[0]
    b_labels = [f"{b[0]}\n(n={int(b[1].sum())})" for b in buckets]
    x = np.arange(len(buckets))
    line_styles = [
        ("TF-IDF+LR", "#64748B", "--", "o"),
        ("ModernBERT-256", "#DC2626", "-.", "s"),
        ("ModernBERT-1536", "#1F4E79", "-", "^"),
        ("ModernBERT-HierMTL", "#0F766E", "-", "D"),
    ]
    for mname, col, ls, mk in line_styles:
        ys = [strat_res["length_buckets"][mname][b[0]]["macro_f1"] for b in buckets]
        ax.plot(x, ys, label=mname, color=col, linestyle=ls, marker=mk, linewidth=2.2, markersize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(b_labels, fontsize=9)
    ax.set_ylim(0.15, 0.85)
    ax.set_ylabel("Macro-F1")
    ax.set_title("(a) 按回答词数分桶的 Macro-F1（长文截断效应检验）", fontsize=11.0, fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(frameon=True, fontsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax2 = axes[1]
    m_list = list(pred_files.keys())
    x2 = np.arange(len(m_list))
    w = 0.34
    seen_vals = [strat_res["url_leakage"][m]["seen_url_macro_f1"] for m in m_list]
    unseen_vals = [strat_res["url_leakage"][m]["unseen_url_macro_f1"] for m in m_list]
    b_s = ax2.bar(x2 - w / 2, seen_vals, width=w, color="#D97706", label="同源采访子集 (Seen URL, n=118)")
    b_u = ax2.bar(x2 + w / 2, unseen_vals, width=w, color="#1F4E79", label="跨采访子集 (Unseen URL, n=190)")
    for r, v in zip(b_s, seen_vals):
        ax2.text(r.get_x() + r.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, color="#B45309")
    for r, v in zip(b_u, unseen_vals):
        ax2.text(r.get_x() + r.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#1F4E79")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(["TF-IDF\n+LR", "ModernBERT\n256", "ModernBERT\n1536", "ModernBERT\nHierMTL"], fontsize=8.8)
    ax2.set_ylim(0, 0.82)
    ax2.set_ylabel("Macro-F1")
    ax2.set_title("(b) 同源采访泄漏分组审计（Seen vs Unseen URL）", fontsize=11.0, fontweight="bold")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)
    ax2.legend(frameon=True, fontsize=8.5, loc="upper left")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    plt.tight_layout()
    fig.savefig(fig_dir / "fig6_leakage_and_length_stratified.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # 6) Deep Error Case Mining with Dual Model Attribution (TF-IDF Weights + ModernBERT Saliency)
    # -------------------------------------------------------------------------
    tfidf_attrs = load_json(out_dir / "tfidf_test_sample_attributions.json")
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE_NAME, local_files_only=True)
    ckpt = torch.load(out_dir / "checkpoints" / f"{best_mb_name}.pt", map_location=device, weights_only=False)
    cfg_ck = ckpt["config"]
    model = ModernBERTHierarchicalClassifier(
        BACKBONE_NAME,
        num_coarse=len(cfg_ck["coarse_classes"]),
        num_fine=len(cfg_ck["fine_classes"]),
        use_hierarchy=cfg_ck["use_hierarchy"],
        dropout=0.2,
        gradient_checkpointing=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    merged = test_df.copy().reset_index(drop=True)
    pb = pred_files["ModernBERT-HierMTL" if best_mb_name == "modernbert_hier_mtl" else "ModernBERT-1536"]
    ptf = pred_files["TF-IDF+LR"]
    merged["pred_best"] = pb["prediction"]
    merged["pred_tfidf"] = ptf["prediction"]
    merged["prob_cr"] = pb["prob_clear_reply"]
    merged["prob_am"] = pb["prob_ambivalent_reply"]
    merged["prob_cnr"] = pb["prob_clear_non_reply"]
    if "pred_fine_9class" in pb.columns:
        merged["pred_fine_9class"] = pb["pred_fine_9class"]
    else:
        merged["pred_fine_9class"] = ""
    merged["a_words"] = merged["text_b"].astype(str).apply(lambda s: len(s.split()))

    err_df = merged[merged["label"] != merged["pred_best"]].copy()
    err_df["max_prob"] = err_df[["prob_cr", "prob_am", "prob_cnr"]].max(axis=1)
    # Select diverse high-signal error cases across all major confusion pairs and lengths
    selected_indices = []
    def pick_one(cond):
        cand = err_df[cond & (~err_df.index.isin(selected_indices))].sort_values("max_prob", ascending=False)
        if len(cand) > 0:
            selected_indices.append(int(cand.index[0]))

    # 1) Clear Non-Reply -> Ambivalent (long answer diluting explicit refusal / claims ignorance)
    pick_one((err_df["label"] == "Clear Non-Reply") & (err_df["pred_best"] == "Ambivalent Reply") & (err_df["a_words"] >= 100))
    # 2) Clear Non-Reply -> Clear Reply (explicit refusal / clarification misread)
    pick_one((err_df["label"] == "Clear Non-Reply") & (err_df["pred_best"] == "Clear Reply"))
    # 3) Clear Reply -> Ambivalent (long policy elaboration burying direct stance)
    pick_one((err_df["label"] == "Clear Reply") & (err_df["pred_best"] == "Ambivalent Reply") & (err_df["a_words"] >= 250))
    # 4) Clear Reply -> Clear Non-Reply (ultra-short direct reply misread as refusal / noise)
    pick_one((err_df["label"] == "Clear Reply") & (err_df["pred_best"] == "Clear Non-Reply"))
    # 5) Ambivalent -> Clear Reply (Dodging / Deflection with confident surface cues)
    pick_one((err_df["label"] == "Ambivalent Reply") & (err_df["pred_best"] == "Clear Reply") & (err_df["fine_label"].isin(["Dodging", "Deflection"])))
    # 6) Ambivalent -> Clear Reply (Partial/half-answer or Implicit boundary ambiguity)
    pick_one((err_df["label"] == "Ambivalent Reply") & (err_df["pred_best"] == "Clear Reply") & (err_df["fine_label"].isin(["Partial/half-answer", "Implicit", "General"])))
    # 7) Ambivalent -> Clear Non-Reply (short evasive or off-topic transcript noise)
    pick_one((err_df["label"] == "Ambivalent Reply") & (err_df["pred_best"] == "Clear Non-Reply"))
    # 8) Another Clear Reply -> Ambivalent with short/implicit answer
    pick_one((err_df["label"] == "Clear Reply") & (err_df["pred_best"] == "Ambivalent Reply") & (err_df["a_words"] < 120))

    # Fill up to 8 if any condition had 0 matches
    for idx in err_df.sort_values("max_prob", ascending=False).index:
        if len(selected_indices) >= 8:
            break
        if int(idx) not in selected_indices:
            selected_indices.append(int(idx))

    error_cases = []
    for idx in selected_indices:
        row = merged.loc[idx]
        pred_cls_idx = classes.index(row["pred_best"])
        sal_tokens = compute_modernbert_token_saliency(
            model, tokenizer, row["text_a"], row["text_b"],
            target_class_idx=pred_cls_idx, max_length=cfg_ck["max_length"], device=device, top_k=8
        )
        sid = str(row["id"])
        error_cases.append({
            "id": sid,
            "question": str(row["text_a"]),
            "answer": str(row["text_b"]),
            "answer_words": int(row["a_words"]),
            "gold": str(row["label"]),
            "gold_fine_maj": str(row["fine_label"]),
            "fine_agreement": int(row["fine_label_agreement"]),
            "pred_best": str(row["pred_best"]),
            "pred_fine_9class": str(row["pred_fine_9class"]),
            "pred_tfidf": str(row["pred_tfidf"]),
            "probs_best": {
                "Clear Reply": round(float(row["prob_cr"]), 4),
                "Ambivalent Reply": round(float(row["prob_am"]), 4),
                "Clear Non-Reply": round(float(row["prob_cnr"]), 4),
            },
            "in_train_url": int(row["in_train_url"]),
            "modernbert_top_saliency_tokens": sal_tokens,
            "tfidf_pred_class_top_terms": tfidf_attrs.get(sid, {}).get(str(row["pred_tfidf"]), {}),
            "tfidf_gold_class_top_terms": tfidf_attrs.get(sid, {}).get(str(row["label"]), {}),
        })

    save_json(out_dir / "error_cases_detailed.json", error_cases)
    save_json(out_dir / "stratified_analysis.json", {
        "best_modernbert_variant": best_mb_name,
        "fine_grained_error_breakdown": fine_stats,
        "stratified": strat_res,
    })

    print(f"[ANALYZE] Complete! Saved metrics_summary.csv, error_cases_detailed.json ({len(error_cases)} cases), and figs 3-6.")


if __name__ == "__main__":
    main()
