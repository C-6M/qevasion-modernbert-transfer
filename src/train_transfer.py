"""
Cross-Scenario Transfer Experiments: QEvasion -> EZ-STANCE (ACL 2024 Subtask A Mixed).

Uses the exact same UnifiedDatasetAdapter schema (text_a=Target 1, text_b=Text, label=Stance 1, group=Keywords)
and compares:
  1) EZ-STANCE Majority-Class Baseline
  2) EZ-STANCE TF-IDF + LR Baseline (target-domain fit via identical pipeline)
  3) Direct Transfer A (Zero-Shot Projection): QEvasion ModernBERT-HierMTL applied directly to EZ-STANCE
     with 3-to-3 semantic mapping (Clear Reply -> FAVOR, Clear Non-Reply -> AGAINST, Ambivalent Reply -> NONE)
  4) Direct Transfer B (Frozen Source Representation): Freeze QEvasion-fine-tuned ModernBERT encoder,
     extract 768-d pooled representations on EZ-STANCE, fit target linear head (LR)
  5) Adapted Target Fine-Tuning: Fine-tune ModernBERT-base on EZ-STANCE train (32,635), select on val (6,703),
     evaluate once on strict zero-shot unseen-target test (7,798)
"""

from __future__ import annotations

import os
import sys
import time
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

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from src.adapter import load_ezstance_splits
from src.train_modernbert import BACKBONE_NAME, ModernBERTHierarchicalClassifier
from src.utils import (
    compute_classification_metrics,
    format_pair,
    get_device,
    save_json,
    save_predictions_csv,
    set_global_seed,
)


class SimplePairDataset(Dataset):
    def __init__(self, df: pd.DataFrame, label_to_id: Dict[str, int]):
        self.texts = [format_pair(a, b, "qa_tags") for a, b in zip(df["text_a"], df["text_b"])]
        self.labels = [label_to_id[l] for l in df["label"].tolist()]
        self.ids = df["id"].tolist()

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        return {"id": self.ids[idx], "text": self.texts[idx], "label": self.labels[idx]}


def make_collate(tokenizer, max_length: int):
    def collate(batch: List[dict]) -> dict:
        enc = tokenizer(
            [b["text"] for b in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        enc["ids"] = [b["id"] for b in batch]
        return enc

    return collate


@torch.no_grad()
def extract_modernbert_features_and_logits(
    model: ModernBERTHierarchicalClassifier,
    loader: DataLoader,
    device: torch.device,
):
    model.eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    feats, probs_c = [], []
    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits_c, _, pooled = model(input_ids, attention_mask)
        feats.append(pooled.float().cpu().numpy())
        probs_c.append(F.softmax(logits_c.float(), dim=-1).cpu().numpy())
    return np.vstack(feats), np.vstack(probs_c)


def main() -> None:
    set_global_seed(42)
    device = get_device()
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    ez_adapter, ez_tr, ez_val, ez_test, ez_meta = load_ezstance_splits()
    classes = ez_adapter.classes  # ["FAVOR", "AGAINST", "NONE"]
    lbl_to_id = {c: i for i, c in enumerate(classes)}

    results = {
        "dataset": "EZ-STANCE (Subtask A Mixed)",
        "meta": ez_meta,
        "classes": classes,
        "seed": 42,
        "models": {},
    }

    # -------------------------------------------------------------------------
    # 1) Majority Baseline on EZ-STANCE
    # -------------------------------------------------------------------------
    maj_lbl = ez_tr["label"].value_counts().idxmax()
    maj_preds = [maj_lbl] * len(ez_test)
    m_maj = compute_classification_metrics(ez_test["label"].tolist(), maj_preds, classes)
    results["models"]["ezstance_majority"] = m_maj
    print(f"[EZ-STANCE Majority] Test Acc={m_maj['accuracy']:.4f}, Macro-F1={m_maj['macro_f1']:.4f}", flush=True)

    # -------------------------------------------------------------------------
    # 2) TF-IDF + LR Baseline on EZ-STANCE (same pipeline)
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    tr_txt = [format_pair(a, b, "qa_tags") for a, b in zip(ez_tr["text_a"], ez_tr["text_b"])]
    te_txt = [format_pair(a, b, "qa_tags") for a, b in zip(ez_test["text_a"], ez_test["text_b"])]
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=50000, min_df=2, sublinear_tf=True, lowercase=True)
    X_tr = vec.fit_transform(tr_txt)
    X_te = vec.transform(te_txt)
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=42)
    clf.fit(X_tr, ez_tr["label"].to_numpy())
    probs_raw = clf.predict_proba(X_te)
    c2i = {c: i for i, c in enumerate(clf.classes_)}
    probs_tfidf = np.column_stack([probs_raw[:, c2i[c]] for c in classes])
    preds_tfidf = [classes[i] for i in np.argmax(probs_tfidf, axis=1)]
    m_tfidf = compute_classification_metrics(ez_test["label"].tolist(), preds_tfidf, classes)
    m_tfidf["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    m_tfidf["vocab_size"] = int(X_tr.shape[1])
    results["models"]["ezstance_tfidf_lr"] = m_tfidf
    save_predictions_csv(out_dir / "predictions_ezstance_tfidf.csv", ez_test["id"], ez_test["label"], preds_tfidf, probs_tfidf, classes)
    print(f"[EZ-STANCE TF-IDF+LR] Test Acc={m_tfidf['accuracy']:.4f}, Macro-F1={m_tfidf['macro_f1']:.4f} ({m_tfidf['elapsed_sec']}s)", flush=True)

    # -------------------------------------------------------------------------
    # 3) Direct Transfer from QEvasion ModernBERT-HierMTL
    #    3a: Zero-Shot 3-to-3 Semantic Projection (Clear Reply->FAVOR, Clear Non-Reply->AGAINST, Ambivalent->NONE)
    #    3b: Frozen QEvasion Encoder Representation + Linear Probe (LR) on EZ-STANCE
    # -------------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE_NAME, local_files_only=True)
    max_len_ez = 192  # covers >99% of EZ-STANCE tweets cleanly
    collate = make_collate(tokenizer, max_len_ez)

    dl_tr_eval = DataLoader(SimplePairDataset(ez_tr, lbl_to_id), batch_size=64, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)
    dl_va = DataLoader(SimplePairDataset(ez_val, lbl_to_id), batch_size=64, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)
    dl_te = DataLoader(SimplePairDataset(ez_test, lbl_to_id), batch_size=64, shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)

    src_ckpt_path = out_dir / "checkpoints" / "modernbert_hier_mtl.pt"
    if not src_ckpt_path.exists():
        src_ckpt_path = out_dir / "checkpoints" / "modernbert_long1536.pt"
    print(f"[Direct Transfer] Loading QEvasion checkpoint: {src_ckpt_path.name}", flush=True)
    src_ckpt = torch.load(src_ckpt_path, map_location=device, weights_only=False)
    src_cfg = src_ckpt["config"]

    src_model = ModernBERTHierarchicalClassifier(
        BACKBONE_NAME,
        num_coarse=len(src_cfg["coarse_classes"]),
        num_fine=len(src_cfg["fine_classes"]),
        use_hierarchy=src_cfg["use_hierarchy"],
        dropout=0.2,
        gradient_checkpointing=False,
    ).to(device)
    src_model.load_state_dict(src_ckpt["model_state_dict"])

    t_dt = time.perf_counter()
    # Extract features & zero-shot logits on EZ-STANCE train/test
    # Use a 10,000 stratified subset for linear probe fit if needed? Actually 32,635 x 768 takes <20s on RTX 5060!
    feats_tr, _ = extract_modernbert_features_and_logits(src_model, dl_tr_eval, device)
    feats_te, zs_probs_src = extract_modernbert_features_and_logits(src_model, dl_te, device)

    # 3a: Zero-shot projection: QEvasion order is [Clear Reply, Ambivalent Reply, Clear Non-Reply]
    # Project to EZ-STANCE order [FAVOR, AGAINST, NONE] = [idx 0, idx 2, idx 1]
    zs_probs_proj = zs_probs_src[:, [0, 2, 1]]
    zs_preds = [classes[i] for i in np.argmax(zs_probs_proj, axis=1)]
    m_zs = compute_classification_metrics(ez_test["label"].tolist(), zs_preds, classes)
    m_zs["projection_rule"] = "Clear Reply->FAVOR, Clear Non-Reply->AGAINST, Ambivalent Reply->NONE"
    results["models"]["direct_transfer_zeroshot_proj"] = m_zs
    save_predictions_csv(out_dir / "predictions_ezstance_zeroshot_proj.csv", ez_test["id"], ez_test["label"], zs_preds, zs_probs_proj, classes)
    print(f"[Direct Transfer 3a: Zero-Shot 3->3 Proj] Test Acc={m_zs['accuracy']:.4f}, Macro-F1={m_zs['macro_f1']:.4f}", flush=True)

    # 3b: Frozen QEvasion Encoder + Target Linear Probe (LR)
    scaler = StandardScaler()
    X_tr_f = scaler.fit_transform(feats_tr)
    X_te_f = scaler.transform(feats_te)
    probe = LogisticRegression(C=0.25, class_weight="balanced", max_iter=2000, random_state=42)
    probe.fit(X_tr_f, ez_tr["label"].to_numpy())
    p_raw = probe.predict_proba(X_te_f)
    c2i_p = {c: i for i, c in enumerate(probe.classes_)}
    probs_probe = np.column_stack([p_raw[:, c2i_p[c]] for c in classes])
    preds_probe = [classes[i] for i in np.argmax(probs_probe, axis=1)]
    m_probe = compute_classification_metrics(ez_test["label"].tolist(), preds_probe, classes)
    m_probe["elapsed_sec"] = round(time.perf_counter() - t_dt, 2)
    results["models"]["direct_transfer_frozen_probe"] = m_probe
    save_predictions_csv(out_dir / "predictions_ezstance_frozen_probe.csv", ez_test["id"], ez_test["label"], preds_probe, probs_probe, classes)
    print(f"[Direct Transfer 3b: Frozen QEvasion Encoder + LR] Test Acc={m_probe['accuracy']:.4f}, Macro-F1={m_probe['macro_f1']:.4f} ({m_probe['elapsed_sec']}s)", flush=True)

    del src_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 4) Adapted Target-Domain Fine-Tuning: ModernBERT-base on EZ-STANCE
    # -------------------------------------------------------------------------
    print("\n=== [Adapted Fine-Tuning] ModernBERT-base on EZ-STANCE (32,635 train / 6,703 val / 7,798 test) ===", flush=True)
    set_global_seed(42)
    dl_tr = DataLoader(SimplePairDataset(ez_tr, lbl_to_id), batch_size=32, shuffle=True, collate_fn=collate, num_workers=0, pin_memory=True)

    tgt_model = ModernBERTHierarchicalClassifier(
        BACKBONE_NAME,
        num_coarse=len(classes),
        num_fine=len(classes),
        use_hierarchy=False,
        dropout=0.15,
        gradient_checkpointing=False,
    ).to(device)

    epochs = 2
    lr_enc = 3e-5
    lr_head = 1e-4
    optimizer = torch.optim.AdamW(
        [
            {"params": [p for p in tgt_model.encoder.parameters() if p.requires_grad], "lr": lr_enc, "weight_decay": 0.01},
            {"params": [p for n, p in tgt_model.named_parameters() if not n.startswith("encoder.") and p.requires_grad], "lr": lr_head, "weight_decay": 0.01},
        ]
    )
    total_steps = len(dl_tr) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    grad_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    t_ft = time.perf_counter()
    best_val_f1 = -1.0
    best_ep = 0
    ep_logs = []
    ckpt_ez = out_dir / "checkpoints" / "modernbert_ezstance.pt"

    for ep in range(1, epochs + 1):
        t_e = time.perf_counter()
        tgt_model.train()
        total_loss = 0.0
        for batch in dl_tr:
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits, _, _ = tgt_model(input_ids, attention_mask)
                loss = F.cross_entropy(logits, labels, label_smoothing=0.03)

            if grad_scaler.is_enabled():
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(tgt_model.parameters(), 1.0)
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(tgt_model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())

        _, val_probs = extract_modernbert_features_and_logits(tgt_model, dl_va, device)
        val_preds = [classes[i] for i in np.argmax(val_probs, axis=1)]
        m_va = compute_classification_metrics(ez_val["label"].tolist(), val_preds, classes)
        ep_sec = round(time.perf_counter() - t_e, 1)
        ep_logs.append({
            "epoch": ep,
            "train_loss": round(total_loss / len(dl_tr), 4),
            "val_acc": m_va["accuracy"],
            "val_macro_f1": m_va["macro_f1"],
            "epoch_sec": ep_sec,
        })
        print(f"  EZ-STANCE Epoch {ep}/{epochs} | loss={total_loss/len(dl_tr):.4f} | val_acc={m_va['accuracy']:.4f} | val_MacroF1={m_va['macro_f1']:.4f} | {ep_sec}s", flush=True)
        if m_va["macro_f1"] > best_val_f1:
            best_val_f1 = m_va["macro_f1"]
            best_ep = ep
            torch.save(tgt_model.state_dict(), ckpt_ez)

    tgt_model.load_state_dict(torch.load(ckpt_ez, map_location=device, weights_only=True))
    _, te_probs = extract_modernbert_features_and_logits(tgt_model, dl_te, device)
    te_preds = [classes[i] for i in np.argmax(te_probs, axis=1)]
    m_ft = compute_classification_metrics(ez_test["label"].tolist(), te_preds, classes)
    m_ft["best_epoch"] = best_ep
    m_ft["max_length"] = max_len_ez
    m_ft["epochs"] = epochs
    m_ft["batch_size"] = 32
    m_ft["lr_encoder"] = lr_enc
    m_ft["elapsed_sec"] = round(time.perf_counter() - t_ft, 2)
    m_ft["epoch_logs"] = ep_logs
    results["models"]["adapted_modernbert_ft"] = m_ft
    save_predictions_csv(out_dir / "predictions_ezstance_modernbert.csv", ez_test["id"], ez_test["label"], te_preds, te_probs, classes)
    save_json(out_dir / "metrics_transfer_ezstance.json", results)

    print(
        f">>> [EZ-STANCE Adapted ModernBERT-base] Test Acc={m_ft['accuracy']:.4f} | "
        f"Macro-P={m_ft['macro_precision']:.4f} | Macro-R={m_ft['macro_recall']:.4f} | "
        f"Macro-F1={m_ft['macro_f1']:.4f} | time={m_ft['elapsed_sec']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
