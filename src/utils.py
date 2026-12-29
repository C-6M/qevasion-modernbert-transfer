"""
Shared utilities for reproducibility, evaluation metrics, prediction export, and I/O.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def set_global_seed(seed: int = 42) -> None:
    """Fix Python, NumPy, and PyTorch (CPU & CUDA) random seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: List[str],
) -> Dict[str, Any]:
    """Compute Accuracy, Macro-P/R/F1, per-class P/R/F1/support, and confusion matrix."""
    acc = float(accuracy_score(y_true, y_pred))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_p = float(np.mean(p_cls))
    macro_r = float(np.mean(r_cls))
    macro_f1 = float(np.mean(f1_cls))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    per_class = {}
    for i, lbl in enumerate(labels):
        per_class[lbl] = {
            "support": int(sup_cls[i]),
            "precision": round(float(p_cls[i]), 6),
            "recall": round(float(r_cls[i]), 6),
            "f1": round(float(f1_cls[i]), 6),
        }

    return {
        "n_samples": len(y_true),
        "accuracy": round(acc, 6),
        "macro_precision": round(macro_p, 6),
        "macro_recall": round(macro_r, 6),
        "macro_f1": round(macro_f1, 6),
        "labels": labels,
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def save_predictions_csv(
    path: Path,
    ids: Sequence[Any],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    probs: np.ndarray,
    labels: List[str],
    extra_cols: Dict[str, Sequence[Any]] | None = None,
) -> None:
    """Save sample-level predictions with gold, prediction, and class probabilities."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data: Dict[str, Any] = {
        "id": list(ids),
        "gold": list(y_true),
        "prediction": list(y_pred),
        "correct": [int(g == p) for g, p in zip(y_true, y_pred)],
    }
    for i, lbl in enumerate(labels):
        col_name = "prob_" + lbl.lower().replace(" ", "_").replace("-", "_").replace("/", "_")
        data[col_name] = np.round(probs[:, i].astype(float), 6)
    if extra_cols:
        for k, v in extra_cols.items():
            data[k] = list(v)
    pd.DataFrame(data).to_csv(path, index=False, encoding="utf-8-sig")


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def format_pair(text_a: str, text_b: str, mode: str = "qa_tags") -> str:
    """Format a text pair consistently across models."""
    a = "" if text_a is None else str(text_a).strip()
    b = "" if text_b is None else str(text_b).strip()
    if mode == "qa_tags":
        return f"[Q] {a} [A] {b}"
    if mode == "sep":
        return f"{a} [SEP] {b}"
    if mode == "plain":
        return f"{a} {b}"
    if mode == "only_a":
        return a
    if mode == "only_b":
        return b
    raise ValueError(f"Unknown pair formatting mode: {mode}")
