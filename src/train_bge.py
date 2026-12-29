"""
Baseline B1: Frozen Pretrained Sentence Representation (BAAI/bge-small-en-v1.5, 384-d) + Logistic Regression.
Evaluates:
  - Joint pair encoding: [Q] question [A] answer (384-d)
  - Plain pair encoding ablation: question + answer without [Q]/[A] prefix (384-d)
  - Bi-encoder interaction representation: [u, v, |u-v|, u*v] (1536-d)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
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

MODEL_NAME = "BAAI/bge-small-en-v1.5"


def eval_embeddings_lr(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ev: np.ndarray,
    y_ev: List[str],
    classes: List[str],
    C: float = 1.0,
    seed: int = 42,
):
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_ev_s = scaler.transform(X_ev)
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=seed)
    clf.fit(X_tr_s, y_tr)
    probs_raw = clf.predict_proba(X_ev_s)
    cls_to_col = {c: i for i, c in enumerate(clf.classes_)}
    probs = np.column_stack([probs_raw[:, cls_to_col[c]] for c in classes])
    preds = [classes[i] for i in np.argmax(probs, axis=1)]
    metrics = compute_classification_metrics(y_ev, preds, classes)
    return clf, preds, probs, metrics


def main() -> None:
    set_global_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    adapter, tr_full, tr_sub, val_df, test_df, meta = load_qevasion_full_and_splits()
    classes = adapter.classes
    out_dir = PROJECT_ROOT / "outputs"

    print(f"[BGE] Loading {MODEL_NAME} on {device} (max_seq_length=512)...")
    t0 = time.perf_counter()
    encoder = SentenceTransformer(MODEL_NAME, device=device, cache_folder=os.environ["HF_HOME"])
    encoder.max_seq_length = 512

    def encode_texts(texts: List[str]) -> np.ndarray:
        return encoder.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

    # Encode full train and test in all 3 modes (and slice train_sub/val indices cleanly)
    t_enc0 = time.perf_counter()
    # Map id -> row index in tr_full so we don't encode twice
    id_to_idx = {sid: i for i, sid in enumerate(tr_full["id"].tolist())}
    sub_idx = np.array([id_to_idx[sid] for sid in tr_sub["id"].tolist()])
    val_idx = np.array([id_to_idx[sid] for sid in val_df["id"].tolist()])

    tr_qa = encode_texts([format_pair(a, b, "qa_tags") for a, b in zip(tr_full["text_a"], tr_full["text_b"])])
    te_qa = encode_texts([format_pair(a, b, "qa_tags") for a, b in zip(test_df["text_a"], test_df["text_b"])])

    tr_plain = encode_texts([format_pair(a, b, "plain") for a, b in zip(tr_full["text_a"], tr_full["text_b"])])
    te_plain = encode_texts([format_pair(a, b, "plain") for a, b in zip(test_df["text_a"], test_df["text_b"])])

    tr_u = encode_texts(tr_full["text_a"].tolist())
    tr_v = encode_texts(tr_full["text_b"].tolist())
    te_u = encode_texts(test_df["text_a"].tolist())
    te_v = encode_texts(test_df["text_b"].tolist())

    tr_bi = np.hstack([tr_u, tr_v, np.abs(tr_u - tr_v), tr_u * tr_v])
    te_bi = np.hstack([te_u, te_v, np.abs(te_u - te_v), te_u * te_v])
    enc_sec = round(time.perf_counter() - t_enc0, 2)
    print(f"[BGE] Finished all encodings in {enc_sec}s (joint dim={tr_qa.shape[1]}, bi-encoder dim={tr_bi.shape[1]})")

    results = {
        "model_name": MODEL_NAME,
        "device": device,
        "max_seq_length": 512,
        "encode_sec": enc_sec,
        "seed": 42,
        "val_metrics": {},
        "test_metrics": {},
    }

    y_sub = tr_sub["label"].to_numpy()
    y_val = val_df["label"].tolist()
    y_full = tr_full["label"].to_numpy()
    y_test = test_df["label"].tolist()

    variants = [
        ("bge_joint_qa_tags", tr_qa, te_qa, 0.25),
        ("bge_joint_plain", tr_plain, te_plain, 0.25),
        ("bge_bi_interaction", tr_bi, te_bi, 0.1),
    ]

    for name, X_full, X_te, default_c in variants:
        # Tune C on leakage-free GroupShuffleSplit validation set
        best_c, best_val_m = default_c, None
        for c_cand in [0.05, 0.1, 0.25, 0.5, 1.0]:
            _, _, _, m_va = eval_embeddings_lr(X_full[sub_idx], y_sub, X_full[val_idx], y_val, classes, C=c_cand)
            if best_val_m is None or m_va["macro_f1"] > best_val_m["macro_f1"]:
                best_c, best_val_m = c_cand, m_va
        best_val_m["best_C"] = best_c
        results["val_metrics"][name] = best_val_m

        # Refit on official full train and evaluate on official test
        _, preds_te, probs_te, m_te = eval_embeddings_lr(X_full, y_full, X_te, y_test, classes, C=best_c)
        m_te["best_C"] = best_c
        m_te["feature_dim"] = int(X_full.shape[1])
        results["test_metrics"][name] = m_te

        print(
            f"  {name:22s} (C={best_c:4.2f}, dim={X_full.shape[1]:4d}) | "
            f"Val Macro-F1={best_val_m['macro_f1']:.4f} | "
            f"Test Acc={m_te['accuracy']:.4f}, Macro-P={m_te['macro_precision']:.4f}, "
            f"Macro-R={m_te['macro_recall']:.4f}, Macro-F1={m_te['macro_f1']:.4f}"
        )
        save_predictions_csv(
            out_dir / f"predictions_{name}.csv",
            test_df["id"], y_test, preds_te, probs_te, classes,
            extra_cols={"fine_label_maj": test_df["fine_label"], "in_train_url": test_df["in_train_url"]},
        )

    results["total_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    save_json(out_dir / "metrics_bge.json", results)
    print(f"Saved outputs/metrics_bge.json (total {results['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
