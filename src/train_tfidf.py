"""
Baseline 0 (Majority Class) & Baseline A (TF-IDF + Logistic Regression) on QEvasion.
Includes systematic ablations:
  - unigram vs unigram+bigram
  - class_weight='balanced' vs None
  - input format: [Q]/[A] tags vs [SEP] vs plain vs answer-only vs question-only
  - surface length-only shortcut baseline
  - model parameter weight interpretability (top TF-IDF LR coefficients per class)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.adapter import load_qevasion_full_and_splits
from src.utils import (
    compute_classification_metrics,
    format_pair,
    save_json,
    save_predictions_csv,
    set_global_seed,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def build_length_features(df: pd.DataFrame) -> np.ndarray:
    q_words = df["text_a"].astype(str).apply(lambda s: len(s.split())).to_numpy(dtype=float)
    a_words = df["text_b"].astype(str).apply(lambda s: len(s.split())).to_numpy(dtype=float)
    a_chars = df["text_b"].astype(str).str.len().to_numpy(dtype=float)
    ratio = a_words / np.maximum(q_words, 1.0)
    short_flag = (a_words < 40).astype(float)
    long_flag = (a_words > 300).astype(float)
    return np.column_stack([q_words, np.log1p(q_words), a_words, np.log1p(a_words), np.log1p(a_chars), np.log1p(ratio), short_flag, long_flag])


def fit_eval_tfidf(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    classes: List[str],
    ngram_range: Tuple[int, int] = (1, 2),
    class_weight: str | None = "balanced",
    pair_mode: str = "qa_tags",
    max_features: int = 50000,
    min_df: int = 2,
    C: float = 1.0,
    seed: int = 42,
):
    t0 = time.perf_counter()
    tr_texts = [format_pair(a, b, pair_mode) for a, b in zip(tr_df["text_a"], tr_df["text_b"])]
    ev_texts = [format_pair(a, b, pair_mode) for a, b in zip(ev_df["text_a"], ev_df["text_b"])]

    vec = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        sublinear_tf=True,
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    X_tr = vec.fit_transform(tr_texts)
    X_ev = vec.transform(ev_texts)

    clf = LogisticRegression(
        C=C,
        class_weight=class_weight,
        max_iter=2000,
        random_state=seed,
    )
    clf.fit(X_tr, tr_df["label"].to_numpy())
    probs_raw = clf.predict_proba(X_ev)
    # Reorder probability columns to match canonical `classes` order
    cls_to_col = {c: i for i, c in enumerate(clf.classes_)}
    probs = np.column_stack([probs_raw[:, cls_to_col[c]] for c in classes])
    preds = [classes[i] for i in np.argmax(probs, axis=1)]
    elapsed = round(time.perf_counter() - t0, 3)

    metrics = compute_classification_metrics(ev_df["label"].tolist(), preds, classes)
    metrics["vocab_size"] = int(X_tr.shape[1])
    metrics["elapsed_sec"] = elapsed
    return vec, clf, preds, probs, metrics


def extract_top_weights(vec: TfidfVectorizer, clf: LogisticRegression, classes: List[str], top_k: int = 12) -> dict:
    feat_names = np.array(vec.get_feature_names_out())
    cls_to_row = {c: i for i, c in enumerate(clf.classes_)}
    out = {}
    for cls in classes:
        w = clf.coef_[cls_to_row[cls]]
        pos_idx = np.argsort(w)[-top_k:][::-1]
        neg_idx = np.argsort(w)[:top_k]
        out[cls] = {
            "top_positive": [{"feature": str(feat_names[i]), "weight": round(float(w[i]), 4)} for i in pos_idx],
            "top_negative": [{"feature": str(feat_names[i]), "weight": round(float(w[i]), 4)} for i in neg_idx],
        }
    return out


def plot_tfidf_weights(top_weights: dict, classes: List[str], out_path: Path) -> None:
    colors = {"Clear Reply": "#1F4E79", "Ambivalent Reply": "#D97706", "Clear Non-Reply": "#0F766E"}
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=240)
    for ax, cls in zip(axes, classes):
        items = top_weights[cls]["top_positive"][:10][::-1]
        feats = [x["feature"] for x in items]
        vals = [x["weight"] for x in items]
        ax.barh(feats, vals, color=colors[cls], edgecolor="white", height=0.72)
        for idx, v in enumerate(vals):
            ax.text(v + 0.04, idx, f"{v:+.2f}", va="center", fontsize=8.5, color="#1E293B")
        ax.set_xlim(0, max(vals) * 1.22)
        ax.set_title(f"{cls}\nTop-10 正向逻辑回归权重词", fontsize=11, fontweight="bold")
        ax.set_xlabel("LR 系数权重 $w_{c,j}$")
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def compute_sample_tfidf_attributions(
    vec: TfidfVectorizer,
    clf: LogisticRegression,
    df: pd.DataFrame,
    classes: List[str],
    pair_mode: str = "qa_tags",
    top_n: int = 6,
) -> Dict[str, dict]:
    """Compute exact w_{c,j} * x_{i,j} linear contributions for each sample."""
    texts = [format_pair(a, b, pair_mode) for a, b in zip(df["text_a"], df["text_b"])]
    X = vec.transform(texts)
    feat_names = np.array(vec.get_feature_names_out())
    cls_to_row = {c: i for i, c in enumerate(clf.classes_)}
    out = {}
    for i, sid in enumerate(df["id"].tolist()):
        row = X[i]
        nz_idx = row.indices
        nz_val = row.data
        per_cls = {}
        for cls in classes:
            w = clf.coef_[cls_to_row[cls]][nz_idx]
            contrib = w * nz_val
            order = np.argsort(contrib)[::-1]
            top_pos = [
                {"term": str(feat_names[nz_idx[k]]), "contrib": round(float(contrib[k]), 4), "weight": round(float(w[k]), 4)}
                for k in order[:top_n]
                if contrib[k] > 0
            ]
            top_neg = [
                {"term": str(feat_names[nz_idx[k]]), "contrib": round(float(contrib[k]), 4), "weight": round(float(w[k]), 4)}
                for k in order[-3:][::-1]
                if contrib[k] < 0
            ]
            per_cls[cls] = {"top_pos": top_pos, "top_neg": top_neg}
        out[str(sid)] = per_cls
    return out


def main() -> None:
    set_global_seed(42)
    adapter, tr_full, tr_sub, val_df, test_df, meta = load_qevasion_full_and_splits()
    classes = adapter.classes
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    results = {"seed": 42, "classes": classes, "ablations_val": {}, "test_models": {}}

    # 1) Majority-Class Baseline
    maj_cls = tr_full["label"].value_counts().idxmax()
    maj_preds = [maj_cls] * len(test_df)
    maj_probs = np.zeros((len(test_df), len(classes)), dtype=float)
    maj_probs[:, classes.index(maj_cls)] = 1.0
    maj_metrics = compute_classification_metrics(test_df["label"].tolist(), maj_preds, classes)
    results["test_models"]["majority"] = maj_metrics
    save_predictions_csv(out_dir / "predictions_majority.csv", test_df["id"], test_df["label"], maj_preds, maj_probs, classes)
    print(f"[Majority] Test Acc={maj_metrics['accuracy']:.4f}, Macro-F1={maj_metrics['macro_f1']:.4f}")

    # 2) Length-only surface shortcut baseline
    scaler = StandardScaler()
    X_len_tr = scaler.fit_transform(build_length_features(tr_sub))
    X_len_va = scaler.transform(build_length_features(val_df))
    clf_len = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)
    clf_len.fit(X_len_tr, tr_sub["label"].to_numpy())
    va_len_preds = clf_len.predict(X_len_va).tolist()
    val_len_m = compute_classification_metrics(val_df["label"].tolist(), va_len_preds, classes)
    results["ablations_val"]["length_only_shortcut"] = val_len_m

    X_len_full = scaler.fit_transform(build_length_features(tr_full))
    X_len_te = scaler.transform(build_length_features(test_df))
    clf_len.fit(X_len_full, tr_full["label"].to_numpy())
    te_len_preds = clf_len.predict(X_len_te).tolist()
    te_len_m = compute_classification_metrics(test_df["label"].tolist(), te_len_preds, classes)
    results["test_models"]["length_only_shortcut"] = te_len_m
    print(f"[Length-Only Shortcut] Val Macro-F1={val_len_m['macro_f1']:.4f} | Test Acc={te_len_m['accuracy']:.4f}, Macro-F1={te_len_m['macro_f1']:.4f}")

    # 3) Systematic TF-IDF + LR ablations on GroupShuffleSplit Val
    configs = [
        ("tfidf_unigram_bal_qa", (1, 1), "balanced", "qa_tags", 1.0),
        ("tfidf_bigram_bal_qa", (1, 2), "balanced", "qa_tags", 1.0),
        ("tfidf_bigram_unweighted_qa", (1, 2), None, "qa_tags", 1.0),
        ("tfidf_bigram_bal_sep", (1, 2), "balanced", "sep", 1.0),
        ("tfidf_bigram_bal_plain", (1, 2), "balanced", "plain", 1.0),
        ("tfidf_bigram_bal_q_only", (1, 2), "balanced", "only_a", 1.0),
        ("tfidf_bigram_bal_a_only", (1, 2), "balanced", "only_b", 1.0),
        ("tfidf_bigram_bal_qa_C2", (1, 2), "balanced", "qa_tags", 2.0),
    ]

    best_val_key = None
    best_val_f1 = -1.0
    print("\n--- TF-IDF + LR Group-Val Ablations ---")
    for name, ng, cw, mode, c_val in configs:
        _, _, _, _, m_val = fit_eval_tfidf(
            tr_sub, val_df, classes, ngram_range=ng, class_weight=cw, pair_mode=mode, C=c_val, seed=42
        )
        results["ablations_val"][name] = m_val
        print(f"  {name:30s} | Val Acc={m_val['accuracy']:.4f} | Macro-F1={m_val['macro_f1']:.4f} | vocab={m_val['vocab_size']}")
        # Only select among paired Q+A configs for the official TF-IDF baseline
        if mode in ("qa_tags", "sep", "plain") and m_val["macro_f1"] > best_val_f1:
            best_val_f1 = m_val["macro_f1"]
            best_val_key = (name, ng, cw, mode, c_val)

    # 4) Refit key TF-IDF variants on official full train (3448) and evaluate on official test (308)
    print("\n--- TF-IDF + LR Official Test Evaluation (308 samples) ---")
    test_eval_specs = [
        ("tfidf_unigram_bal", (1, 1), "balanced", "qa_tags", 1.0),
        ("tfidf_bigram_bal", (1, 2), "balanced", "qa_tags", 1.0),
        ("tfidf_bigram_unweighted", (1, 2), None, "qa_tags", 1.0),
        ("tfidf_bigram_bal_q_only", (1, 2), "balanced", "only_a", 1.0),
        ("tfidf_bigram_bal_a_only", (1, 2), "balanced", "only_b", 1.0),
    ]
    best_vec, best_clf, best_mode = None, None, "qa_tags"
    for name, ng, cw, mode, c_val in test_eval_specs:
        vec, clf, preds, probs, m_te = fit_eval_tfidf(
            tr_full, test_df, classes, ngram_range=ng, class_weight=cw, pair_mode=mode, C=c_val, seed=42
        )
        results["test_models"][name] = m_te
        print(
            f"  {name:26s} | Test Acc={m_te['accuracy']:.4f} | Macro-P={m_te['macro_precision']:.4f} | "
            f"Macro-R={m_te['macro_recall']:.4f} | Macro-F1={m_te['macro_f1']:.4f} | time={m_te['elapsed_sec']}s"
        )
        if name in ("tfidf_unigram_bal", "tfidf_bigram_bal"):
            save_predictions_csv(
                out_dir / f"predictions_{name}.csv",
                test_df["id"], test_df["label"], preds, probs, classes,
                extra_cols={"fine_label_maj": test_df["fine_label"], "in_train_url": test_df["in_train_url"]},
            )
        if name == "tfidf_bigram_bal":
            best_vec, best_clf, best_mode = vec, clf, mode

    # 5) Interpretability: top LR weights & sample-level contributions
    top_weights = extract_top_weights(best_vec, best_clf, classes, top_k=15)
    save_json(out_dir / "tfidf_top_weights.json", top_weights)
    plot_tfidf_weights(top_weights, classes, PROJECT_ROOT / "figures" / "fig_tfidf_weights.png")

    sample_attrs = compute_sample_tfidf_attributions(best_vec, best_clf, test_df, classes, pair_mode=best_mode)
    save_json(out_dir / "tfidf_test_sample_attributions.json", sample_attrs)

    results["best_val_config"] = {
        "name": best_val_key[0],
        "ngram_range": list(best_val_key[1]),
        "class_weight": best_val_key[2],
        "pair_mode": best_val_key[3],
        "C": best_val_key[4],
        "val_macro_f1": best_val_f1,
    }
    save_json(out_dir / "metrics_tfidf.json", results)
    print("\nSaved outputs/metrics_tfidf.json, outputs/tfidf_top_weights.json, and figures/fig_tfidf_weights.png")


if __name__ == "__main__":
    main()
