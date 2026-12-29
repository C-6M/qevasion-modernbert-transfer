"""
Unified Field Adapter for cross-scenario text-pair classification (QEvasion <-> EZ-STANCE).

Exposes a single canonical dataframe schema across tasks:
    ['id', 'text_a', 'text_b', 'label', 'group', 'split']
plus optional task-specific metadata columns (e.g., 'fine_label', 'president', 'title', 'date').
"""

from __future__ import annotations

import os
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HF_CACHE_DIR = PROJECT_ROOT / ".hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from datasets import load_dataset
from src.utils import load_json, save_json


def _majority_vote(row: pd.Series, cols: List[str]) -> str:
    vals = [str(row[c]).strip() for c in cols if pd.notna(row.get(c)) and str(row[c]).strip() != ""]
    if not vals:
        return ""
    counts = Counter(vals)
    top_label, top_cnt = counts.most_common(1)[0]
    if top_cnt >= 2:
        return top_label
    # 3-way tie fallback: return annotator1 (recorded as tie in stats)
    return vals[0]


def _check_and_map_labels(series: pd.Series, mapping: Dict[str, str], dataset_name: str) -> pd.Series:
    raw_vals = series.astype(str).str.strip()
    unknown = sorted(set(raw_vals.unique()) - set(mapping.keys()))
    if unknown:
        raise ValueError(
            f"[{dataset_name}] Unregistered raw label value(s) detected: {unknown}. "
            f"Registered keys: {sorted(mapping.keys())}"
        )
    return raw_vals.map(mapping)


class UnifiedDatasetAdapter:
    """Config-driven adapter producing unified text_a / text_b / label / group dataframes."""

    def __init__(self, config_path: Path):
        self.config_path = Path(config_path)
        self.cfg = load_json(self.config_path)
        self.dataset_name = self.cfg["dataset_name"]
        self.classes: List[str] = self.cfg["canonical_classes"]
        self.raw_to_canonical: Dict[str, str] = self.cfg["raw_to_canonical"]

    def adapt_dataframe(self, df: pd.DataFrame, split: str) -> pd.DataFrame:
        ta_col = self.cfg["text_a_col"]
        tb_col = self.cfg["text_b_col"]
        lbl_col = self.cfg["label_col"]
        grp_col = self.cfg["group_col"]

        out = pd.DataFrame()
        if "index" in df.columns:
            out["id"] = [f"{self.dataset_name}_{split}_{i}" for i in df["index"].tolist()]
        else:
            out["id"] = [f"{self.dataset_name}_{split}_{i}" for i in range(len(df))]

        out["text_a"] = df[ta_col].fillna("").astype(str)
        out["text_b"] = df[tb_col].fillna("").astype(str)
        out["raw_label"] = df[lbl_col].astype(str).str.strip()
        out["label"] = _check_and_map_labels(df[lbl_col], self.raw_to_canonical, self.dataset_name)
        out["group"] = df[grp_col].fillna("UNKNOWN").astype(str) if grp_col in df.columns else "NONE"
        out["split"] = split

        # Preserve optional metadata columns for grouped/hierarchical analysis
        if "fine_label_col" in self.cfg and self.cfg["fine_label_col"] in df.columns:
            fine_col = self.cfg["fine_label_col"]
            out["raw_fine_label"] = df[fine_col].fillna("").astype(str).str.strip()
            if split == "test" and all(c in df.columns for c in ["annotator1", "annotator2", "annotator3"]):
                out["fine_label"] = df.apply(
                    lambda r: _majority_vote(r, ["annotator1", "annotator2", "annotator3"]), axis=1
                )
                out["fine_label_agreement"] = df.apply(
                    lambda r: Counter(
                        [str(r[c]).strip() for c in ["annotator1", "annotator2", "annotator3"] if str(r[c]).strip()]
                    ).most_common(1)[0][1],
                    axis=1,
                )
            else:
                out["fine_label"] = out["raw_fine_label"]
                out["fine_label_agreement"] = 3

        for extra in self.cfg.get("secondary_group_cols", []):
            if extra in df.columns:
                out[extra] = df[extra].fillna("").astype(str)

        return out

    def load_splits(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        """Return (train_sub, val, test, metadata) plus full train if needed."""
        if self.dataset_name == "QEvasion":
            return self._load_qevasion()
        if self.dataset_name == "EZ-STANCE":
            return self._load_ezstance()
        raise ValueError(f"Unsupported dataset: {self.dataset_name}")

    def _load_qevasion(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        cache_dir = PROJECT_ROOT / "data" / "processed"
        cache_dir.mkdir(parents=True, exist_ok=True)
        meta_path = cache_dir / "qevasion_meta.json"
        tr_path = cache_dir / "qevasion_train_full.parquet"
        tr_sub_path = cache_dir / "qevasion_train_sub.parquet"
        val_path = cache_dir / "qevasion_val.parquet"
        te_path = cache_dir / "qevasion_test.parquet"

        if tr_sub_path.exists() and val_path.exists() and te_path.exists() and meta_path.exists():
            return (
                pd.read_parquet(tr_sub_path),
                pd.read_parquet(val_path),
                pd.read_parquet(te_path),
                load_json(meta_path),
            )

        ds = load_dataset(self.cfg["hf_repo"])
        raw_train = ds["train"].to_pandas()
        raw_test = ds["test"].to_pandas()

        df_train_full = self.adapt_dataframe(raw_train, "train")
        df_test = self.adapt_dataframe(raw_test, "test")

        # Leakage-free GroupShuffleSplit by interview url for internal validation
        gss = GroupShuffleSplit(
            n_splits=1, test_size=self.cfg.get("val_ratio", 0.15), random_state=self.cfg["seed"]
        )
        tr_idx, val_idx = next(gss.split(df_train_full, df_train_full["label"], df_train_full["group"]))
        df_train_sub = df_train_full.iloc[tr_idx].copy().reset_index(drop=True)
        df_val = df_train_full.iloc[val_idx].copy().reset_index(drop=True)
        df_val["split"] = "val"

        # Mark official test rows whose interview url appeared in official train (leakage audit)
        train_urls = set(df_train_full["group"].unique())
        df_test["in_train_url"] = df_test["group"].isin(train_urls).astype(int)

        df_train_full.to_parquet(tr_path, index=False)
        df_train_sub.to_parquet(tr_sub_path, index=False)
        df_val.to_parquet(val_path, index=False)
        df_test.to_parquet(te_path, index=False)

        meta = {
            "dataset_name": self.dataset_name,
            "hf_repo": self.cfg["hf_repo"],
            "train_fingerprint": getattr(ds["train"], "_fingerprint", "unknown"),
            "test_fingerprint": getattr(ds["test"], "_fingerprint", "unknown"),
            "retrieved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "raw_columns": list(raw_train.columns),
            "n_train_full": len(df_train_full),
            "n_train_sub": len(df_train_sub),
            "n_val": len(df_val),
            "n_test": len(df_test),
            "val_url_overlap_with_train_sub": len(
                set(df_train_sub["group"]).intersection(set(df_val["group"]))
            ),
            "test_url_overlap_count": int(df_test["in_train_url"].sum()),
            "test_url_overlap_ratio": round(float(df_test["in_train_url"].mean()), 6),
        }
        save_json(meta_path, meta)
        return df_train_sub, df_val, df_test, meta

    def _load_ezstance(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        cache_dir = PROJECT_ROOT / "data" / "processed"
        cache_dir.mkdir(parents=True, exist_ok=True)
        meta_path = cache_dir / "ezstance_meta.json"
        tr_path = cache_dir / "ezstance_train.parquet"
        val_path = cache_dir / "ezstance_val.parquet"
        te_path = cache_dir / "ezstance_test.parquet"

        if tr_path.exists() and val_path.exists() and te_path.exists() and meta_path.exists():
            return (
                pd.read_parquet(tr_path),
                pd.read_parquet(val_path),
                pd.read_parquet(te_path),
                load_json(meta_path),
            )

        base = PROJECT_ROOT / self.cfg["local_dir"]
        raw_tr = pd.read_csv(base / "raw_train_all_onecol.csv")
        raw_va = pd.read_csv(base / "raw_val_all_onecol.csv")
        raw_te = pd.read_csv(base / "raw_test_all_onecol.csv")

        df_tr = self.adapt_dataframe(raw_tr, "train")
        df_va = self.adapt_dataframe(raw_va, "val")
        df_te = self.adapt_dataframe(raw_te, "test")

        df_tr.to_parquet(tr_path, index=False)
        df_va.to_parquet(val_path, index=False)
        df_te.to_parquet(te_path, index=False)

        meta = {
            "dataset_name": self.dataset_name,
            "subtask": self.cfg["subtask"],
            "source": self.cfg["source"],
            "retrieved_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "raw_columns": list(raw_tr.columns),
            "n_train": len(df_tr),
            "n_val": len(df_va),
            "n_test": len(df_te),
            "unique_targets_train": int(df_tr["text_a"].nunique()),
            "unique_targets_val": int(df_va["text_a"].nunique()),
            "unique_targets_test": int(df_te["text_a"].nunique()),
            "train_test_target_overlap": len(set(df_tr["text_a"]).intersection(set(df_te["text_a"]))),
        }
        save_json(meta_path, meta)
        return df_tr, df_va, df_te, meta


def load_qevasion_full_and_splits():
    adapter = UnifiedDatasetAdapter(PROJECT_ROOT / "configs" / "qevasion.json")
    tr_sub, val, test, meta = adapter.load_splits()
    tr_full = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "qevasion_train_full.parquet")
    return adapter, tr_full, tr_sub, val, test, meta


def load_ezstance_splits():
    adapter = UnifiedDatasetAdapter(PROJECT_ROOT / "configs" / "ezstance.json")
    tr, val, test, meta = adapter.load_splits()
    return adapter, tr, val, test, meta


if __name__ == "__main__":
    print("=== [1] Loading & Adapting QEvasion ===")
    qa_adapter, qa_full, qa_sub, qa_val, qa_test, qa_meta = load_qevasion_full_and_splits()
    print(f"QEvasion train_full={len(qa_full)}, train_sub={len(qa_sub)}, val={len(qa_val)}, test={len(qa_test)}")
    print("QEvasion raw->canonical mapping:", qa_adapter.raw_to_canonical)
    print("QEvasion train_full label counts:", qa_full["label"].value_counts().to_dict())
    print("QEvasion val label counts:", qa_val["label"].value_counts().to_dict())
    print("QEvasion test label counts:", qa_test["label"].value_counts().to_dict())
    print(f"Leakage audit: val-train_sub URL overlap={qa_meta['val_url_overlap_with_train_sub']}, "
          f"official test-train URL overlap={qa_meta['test_url_overlap_count']}/{len(qa_test)} "
          f"({qa_meta['test_url_overlap_ratio']*100:.2f}%)")

    # Verify strict guard against unregistered labels
    try:
        _check_and_map_labels(pd.Series(["UnknownLabel"]), qa_adapter.raw_to_canonical, "QEvasion")
    except ValueError as e:
        print("Adapter label guard verified ->", e)

    print("\n=== [2] Loading & Adapting EZ-STANCE (Subtask A Mixed) ===")
    ez_adapter, ez_tr, ez_val, ez_test, ez_meta = load_ezstance_splits()
    print(f"EZ-STANCE train={len(ez_tr)}, val={len(ez_val)}, test={len(ez_test)}")
    print("EZ-STANCE train label counts:", ez_tr["label"].value_counts().to_dict())
    print("EZ-STANCE test label counts:", ez_test["label"].value_counts().to_dict())
    print(f"EZ-STANCE train-test target overlap={ez_meta['train_test_target_overlap']} (strict zero-shot)")
