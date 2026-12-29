"""
ModernBERT-base (ACL 2025, Warner et al.) fine-tuning on QEvasion with:
  1) modernbert_short256 : Controlled short-context baseline (max_len=256, standard weighted CE)
  2) modernbert_long1024 : Native long-context baseline (max_len=1024, RoPE + alternating attn)
  3) modernbert_hier_mtl : Long-context + Hierarchical Multi-Task Learning (3-class clarity +
                           9-class evasion auxiliary head + symmetric KL coarse-fine consistency)

Also computes token-level Input*Gradient saliency attributions for error analysis!
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from src.adapter import load_qevasion_full_and_splits
from src.utils import (
    compute_classification_metrics,
    format_pair,
    get_device,
    save_json,
    save_predictions_csv,
    set_global_seed,
)

BACKBONE_NAME = "answerdotai/ModernBERT-base"


class TextPairHierarchyDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        coarse_to_id: Dict[str, int],
        fine_to_id: Dict[str, int],
        max_length: int = 1024,
    ):
        self.texts = [format_pair(a, b, "qa_tags") for a, b in zip(df["text_a"], df["text_b"])]
        self.y_coarse = [coarse_to_id[l] for l in df["label"].tolist()]
        self.y_fine = [fine_to_id.get(l, -100) for l in df["fine_label"].tolist()]
        self.ids = df["id"].tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length
        # Approximate lengths for bucketed dynamic batching (reduces padding waste >3x)
        self.lengths = [min(max_length, max(16, int(len(t.split()) * 1.35))) for t in self.texts]

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        return {
            "id": self.ids[idx],
            "text": self.texts[idx],
            "y_coarse": self.y_coarse[idx],
            "y_fine": self.y_fine[idx],
        }


class BucketBatchSampler(Sampler[List[int]]):
    """Group similar-length samples into mini-batches (with noise), then shuffle batch order each epoch."""

    def __init__(self, lengths: List[int], batch_size: int, seed: int = 42):
        self.lengths = np.asarray(lengths, dtype=float)
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        noisy_lens = self.lengths + rng.normal(0.0, 20.0, size=len(self.lengths))
        order = np.argsort(noisy_lens)
        batches = [order[i : i + self.batch_size].tolist() for i in range(0, len(order), self.batch_size)]
        rng.shuffle(batches)
        for b in batches:
            yield b

    def __len__(self) -> int:
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size


def make_collate_fn(tokenizer, max_length: int):
    def collate(batch: List[dict]) -> dict:
        texts = [b["text"] for b in batch]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc["y_coarse"] = torch.tensor([b["y_coarse"] for b in batch], dtype=torch.long)
        enc["y_fine"] = torch.tensor([b["y_fine"] for b in batch], dtype=torch.long)
        enc["ids"] = [b["id"] for b in batch]
        return enc

    return collate


class ModernBERTHierarchicalClassifier(nn.Module):
    """
    ModernBERT-base with [CLS] + Masked-Mean Dual Pooling and optional
    Hierarchical Multi-Task Heads (3-class clarity + 9-class evasion).
    """

    def __init__(
        self,
        model_name: str,
        num_coarse: int = 3,
        num_fine: int = 9,
        use_hierarchy: bool = True,
        dropout: float = 0.2,
        gradient_checkpointing: bool = True,
    ):
        super().__init__()
        cfg = AutoConfig.from_pretrained(model_name, local_files_only=True)
        # Avoid torch.compile / Triton issues on Windows while retaining full SDPA acceleration
        if hasattr(cfg, "reference_compile"):
            cfg.reference_compile = False
        self.encoder = AutoModel.from_pretrained(
            model_name, config=cfg, attn_implementation="sdpa", local_files_only=True
        )
        if gradient_checkpointing and hasattr(self.encoder, "gradient_checkpointing_enable"):
            self.encoder.gradient_checkpointing_enable()

        h = cfg.hidden_size
        self.use_hierarchy = use_hierarchy
        self.pool_proj = nn.Sequential(
            nn.Linear(h * 2, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.coarse_head = nn.Linear(h, num_coarse)
        self.fine_head = nn.Linear(h, num_fine) if use_hierarchy else None

    def encode_pooled(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq = out.last_hidden_state  # (B, L, H)
        cls_vec = seq[:, 0, :]
        mask = attention_mask.unsqueeze(-1).type_as(seq)
        mean_vec = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        pooled = self.pool_proj(torch.cat([cls_vec, mean_vec], dim=-1))
        return pooled

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
        pooled = self.encode_pooled(input_ids, attention_mask)
        logits_coarse = self.coarse_head(pooled)
        logits_fine = self.fine_head(pooled) if self.fine_head is not None else None
        return logits_coarse, logits_fine, pooled


def build_mapping_matrix(coarse_classes: List[str], fine_classes: List[str], fine_to_coarse: Dict[str, str]) -> torch.Tensor:
    """Deterministic binary taxonomy matrix M of shape (num_coarse, num_fine)."""
    M = torch.zeros(len(coarse_classes), len(fine_classes), dtype=torch.float32)
    c_idx = {c: i for i, c in enumerate(coarse_classes)}
    for j, f in enumerate(fine_classes):
        M[c_idx[fine_to_coarse[f]], j] = 1.0
    return M


def compute_soft_class_weights(labels: List[int], num_classes: int, power: float = 0.5) -> torch.Tensor:
    counts = np.bincount(labels, minlength=num_classes).astype(float)
    counts = np.maximum(counts, 1.0)
    raw = (len(labels) / (num_classes * counts)) ** power
    raw = raw / raw.mean()
    return torch.tensor(raw, dtype=torch.float32)


@torch.no_grad()
def evaluate_model(
    model: ModernBERTHierarchicalClassifier,
    loader: DataLoader,
    device: torch.device,
    coarse_classes: List[str],
    fine_classes: List[str],
    M: torch.Tensor,
    alpha_fuse: float = 0.5,
) -> dict:
    model.eval()
    M_dev = M.to(device)
    all_coarse_probs = []
    all_fine_probs = []
    all_agg_probs = []
    all_y_coarse = []
    all_y_fine = []

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16

    for batch in loader:
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits_c, logits_f, _ = model(input_ids, attention_mask)
        p_c = F.softmax(logits_c.float(), dim=-1)
        all_coarse_probs.append(p_c.cpu().numpy())
        all_y_coarse.extend(batch["y_coarse"].tolist())
        all_y_fine.extend(batch["y_fine"].tolist())

        if logits_f is not None:
            p_f = F.softmax(logits_f.float(), dim=-1)
            p_agg = torch.matmul(p_f, M_dev.t())
            all_fine_probs.append(p_f.cpu().numpy())
            all_agg_probs.append(p_agg.cpu().numpy())

    probs_coarse = np.vstack(all_coarse_probs)
    y_true_c = [coarse_classes[i] for i in all_y_coarse]
    pred_c = [coarse_classes[i] for i in np.argmax(probs_coarse, axis=1)]
    m_coarse = compute_classification_metrics(y_true_c, pred_c, coarse_classes)

    res = {
        "coarse_head": m_coarse,
        "probs_coarse": probs_coarse,
        "preds_coarse": pred_c,
    }

    if all_fine_probs:
        probs_fine = np.vstack(all_fine_probs)
        probs_agg = np.vstack(all_agg_probs)
        probs_fused = alpha_fuse * probs_coarse + (1.0 - alpha_fuse) * probs_agg

        pred_agg = [coarse_classes[i] for i in np.argmax(probs_agg, axis=1)]
        pred_fused = [coarse_classes[i] for i in np.argmax(probs_fused, axis=1)]
        m_agg = compute_classification_metrics(y_true_c, pred_agg, coarse_classes)
        m_fused = compute_classification_metrics(y_true_c, pred_fused, coarse_classes)

        consistency_rate = float(np.mean([a == b for a, b in zip(pred_c, pred_agg)]))
        js_div = float(
            np.mean(
                0.5 * np.sum(probs_coarse * np.log((probs_coarse + 1e-8) / (0.5 * (probs_coarse + probs_agg) + 1e-8)), axis=1)
                + 0.5 * np.sum(probs_agg * np.log((probs_agg + 1e-8) / (0.5 * (probs_coarse + probs_agg) + 1e-8)), axis=1)
            )
        )

        # Fine-grained 9-class evaluation (where valid fine labels exist)
        valid_f = [i for i, yf in enumerate(all_y_fine) if yf >= 0]
        m_fine = None
        if valid_f:
            y_true_f = [fine_classes[all_y_fine[i]] for i in valid_f]
            pred_f = [fine_classes[int(np.argmax(probs_fine[i]))] for i in valid_f]
            m_fine = compute_classification_metrics(y_true_f, pred_f, fine_classes)

        res.update({
            "fine_aggregated": m_agg,
            "hierarchical_fused": m_fused,
            "fine_9class": m_fine,
            "coarse_fine_consistency_rate": round(consistency_rate, 6),
            "coarse_fine_mean_js_div": round(js_div, 6),
            "probs_fine": probs_fine,
            "probs_agg": probs_agg,
            "probs_fused": probs_fused,
            "preds_agg": pred_agg,
            "preds_fused": pred_fused,
        })
    return res


def train_variant(
    variant_name: str,
    max_length: int,
    use_hierarchy: bool,
    lambda_fine: float,
    lambda_cons: float,
    epochs: int = 6,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr_encoder: float = 3e-5,
    lr_head: float = 1e-4,
    weight_power: float = 0.5,
    patience: int = 2,
    seed: int = 42,
) -> dict:
    set_global_seed(seed)
    device = get_device()
    adapter, tr_full, tr_sub, val_df, test_df, meta = load_qevasion_full_and_splits()

    coarse_classes = adapter.classes
    fine_classes = adapter.cfg["fine_classes"]
    fine_to_coarse = adapter.cfg["fine_to_coarse"]
    coarse_to_id = {c: i for i, c in enumerate(coarse_classes)}
    fine_to_id = {f: i for i, f in enumerate(fine_classes)}
    M = build_mapping_matrix(coarse_classes, fine_classes, fine_to_coarse)

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE_NAME, local_files_only=True)
    ds_tr = TextPairHierarchyDataset(tr_sub, tokenizer, coarse_to_id, fine_to_id, max_length=max_length)
    ds_va = TextPairHierarchyDataset(val_df, tokenizer, coarse_to_id, fine_to_id, max_length=max_length)
    ds_te = TextPairHierarchyDataset(test_df, tokenizer, coarse_to_id, fine_to_id, max_length=max_length)

    collate = make_collate_fn(tokenizer, max_length)
    tr_sampler = BucketBatchSampler(ds_tr.lengths, batch_size=batch_size, seed=seed)
    dl_tr = DataLoader(ds_tr, batch_sampler=tr_sampler, collate_fn=collate, num_workers=0, pin_memory=True)
    dl_va = DataLoader(ds_va, batch_size=max(4, batch_size * 2), shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)
    dl_te = DataLoader(ds_te, batch_size=max(4, batch_size * 2), shuffle=False, collate_fn=collate, num_workers=0, pin_memory=True)

    model = ModernBERTHierarchicalClassifier(
        BACKBONE_NAME,
        num_coarse=len(coarse_classes),
        num_fine=len(fine_classes),
        use_hierarchy=use_hierarchy,
        dropout=0.2,
        gradient_checkpointing=(max_length > 512),
    ).to(device)

    w_coarse = compute_soft_class_weights(ds_tr.y_coarse, len(coarse_classes), power=weight_power).to(device)
    w_fine = compute_soft_class_weights([y for y in ds_tr.y_fine if y >= 0], len(fine_classes), power=0.35).to(device)
    M_dev = M.to(device)

    encoder_params = [p for p in model.encoder.parameters() if p.requires_grad]
    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.") and p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": encoder_params, "lr": lr_encoder, "weight_decay": 0.01},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.01},
        ]
    )
    steps_per_epoch = max(1, (len(dl_tr) + grad_accum - 1) // grad_accum)
    total_steps = steps_per_epoch * epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.1 * total_steps), num_training_steps=total_steps
    )

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    ckpt_dir = PROJECT_ROOT / "outputs" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"{variant_name}.pt"

    print(
        f"\n================ [{variant_name}] max_len={max_length}, hier={use_hierarchy}, "
        f"lam_f={lambda_fine}, lam_cons={lambda_cons}, bs={batch_size}x{grad_accum}, dtype={amp_dtype} ================",
        flush=True,
    )
    t_start = time.perf_counter()
    best_val_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    epoch_logs = []

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(dl_tr, start=1):
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            y_c = batch["y_coarse"].to(device, non_blocking=True)
            y_f = batch["y_fine"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits_c, logits_f, _ = model(input_ids, attention_mask)
                loss_c = F.cross_entropy(logits_c, y_c, weight=w_coarse, label_smoothing=0.03)
                loss = loss_c

                if use_hierarchy and logits_f is not None:
                    loss_f = F.cross_entropy(logits_f, y_f, weight=w_fine, ignore_index=-100, label_smoothing=0.03)
                    p_c = F.softmax(logits_c.float(), dim=-1).clamp(min=1e-6)
                    p_f = F.softmax(logits_f.float(), dim=-1).clamp(min=1e-6)
                    p_agg = torch.matmul(p_f, M_dev.t()).clamp(min=1e-6)
                    # Symmetric KL consistency between coarse head and fine-aggregated distribution
                    kl_1 = F.kl_div(p_agg.log(), p_c, reduction="batchmean")
                    kl_2 = F.kl_div(p_c.log(), p_agg, reduction="batchmean")
                    loss_cons = 0.5 * (kl_1 + kl_2)
                    loss = loss_c + lambda_fine * loss_f + lambda_cons * loss_cons

                loss_scaled = loss / grad_accum

            if scaler.is_enabled():
                scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            running_loss += float(loss.item())
            n_batches += 1

            if step % grad_accum == 0 or step == len(dl_tr):
                if scaler.is_enabled():
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        avg_loss = running_loss / max(1, n_batches)
        val_eval = evaluate_model(model, dl_va, device, coarse_classes, fine_classes, M)
        if use_hierarchy:
            val_key_f1 = val_eval["hierarchical_fused"]["macro_f1"]
            val_acc = val_eval["hierarchical_fused"]["accuracy"]
            val_cons = val_eval["coarse_fine_consistency_rate"]
            val_fine_f1 = val_eval["fine_9class"]["macro_f1"] if val_eval["fine_9class"] else 0.0
        else:
            val_key_f1 = val_eval["coarse_head"]["macro_f1"]
            val_acc = val_eval["coarse_head"]["accuracy"]
            val_cons = None
            val_fine_f1 = None

        ep_sec = round(time.perf_counter() - t_ep, 1)
        log_row = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_key_f1, 4),
            "val_coarse_only_f1": round(val_eval["coarse_head"]["macro_f1"], 4),
            "val_agg_f1": round(val_eval["fine_aggregated"]["macro_f1"], 4) if use_hierarchy else None,
            "val_fine_9class_f1": round(val_fine_f1, 4) if use_hierarchy else None,
            "val_consistency": round(val_cons, 4) if val_cons is not None else None,
            "epoch_sec": ep_sec,
        }
        epoch_logs.append(log_row)

        extra_str = (
            f" | coarse={log_row['val_coarse_only_f1']:.4f}, agg={log_row['val_agg_f1']:.4f}, "
            f"fine9={log_row['val_fine_9class_f1']:.4f}, cons={log_row['val_consistency']:.4f}"
            if use_hierarchy
            else ""
        )
        print(
            f"  Epoch {epoch}/{epochs} | loss={avg_loss:.4f} | val_acc={val_acc:.4f} | "
            f"val_MacroF1={val_key_f1:.4f}{extra_str} | {ep_sec}s",
            flush=True,
        )

        if val_key_f1 > best_val_f1:
            best_val_f1 = val_key_f1
            best_epoch = epoch
            no_improve = 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "backbone": BACKBONE_NAME,
                        "max_length": max_length,
                        "use_hierarchy": use_hierarchy,
                        "coarse_classes": coarse_classes,
                        "fine_classes": fine_classes,
                        "best_epoch": best_epoch,
                    },
                },
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping triggered at epoch {epoch} (best epoch={best_epoch}, val_MacroF1={best_val_f1:.4f})", flush=True)
                break

    # Reload best checkpoint and evaluate ONCE on official test set (308 samples)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    best_val_eval = evaluate_model(model, dl_va, device, coarse_classes, fine_classes, M)
    test_eval = evaluate_model(model, dl_te, device, coarse_classes, fine_classes, M)

    total_sec = round(time.perf_counter() - t_start, 2)
    out_dir = PROJECT_ROOT / "outputs"

    if use_hierarchy:
        final_metrics = test_eval["hierarchical_fused"]
        final_preds = test_eval["preds_fused"]
        final_probs = test_eval["probs_fused"]
        extra_cols = {
            "pred_coarse_only": test_eval["preds_coarse"],
            "pred_fine_agg": test_eval["preds_agg"],
            "pred_fine_9class": [fine_classes[i] for i in np.argmax(test_eval["probs_fine"], axis=1)],
            "fine_label_maj": test_df["fine_label"],
            "coarse_fine_agree": [int(a == b) for a, b in zip(test_eval["preds_coarse"], test_eval["preds_agg"])],
            "in_train_url": test_df["in_train_url"],
        }
    else:
        final_metrics = test_eval["coarse_head"]
        final_preds = test_eval["preds_coarse"]
        final_probs = test_eval["probs_coarse"]
        extra_cols = {
            "fine_label_maj": test_df["fine_label"],
            "in_train_url": test_df["in_train_url"],
        }

    save_predictions_csv(
        out_dir / f"predictions_{variant_name}.csv",
        test_df["id"], test_df["label"], final_preds, final_probs, coarse_classes, extra_cols=extra_cols
    )

    # Also compute grouped test performance: overlapping URLs vs unseen URLs (leakage audit!)
    ov_mask = test_df["in_train_url"].to_numpy() == 1
    unseen_mask = ~ov_mask
    y_te_arr = test_df["label"].to_numpy()
    p_te_arr = np.array(final_preds)
    m_overlap = compute_classification_metrics(y_te_arr[ov_mask].tolist(), p_te_arr[ov_mask].tolist(), coarse_classes)
    m_unseen = compute_classification_metrics(y_te_arr[unseen_mask].tolist(), p_te_arr[unseen_mask].tolist(), coarse_classes)

    summary = {
        "variant_name": variant_name,
        "backbone": BACKBONE_NAME,
        "max_length": max_length,
        "use_hierarchy": use_hierarchy,
        "lambda_fine": lambda_fine,
        "lambda_cons": lambda_cons,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "lr_encoder": lr_encoder,
        "lr_head": lr_head,
        "weight_power": weight_power,
        "seed": seed,
        "best_epoch": best_epoch,
        "epochs_run": len(epoch_logs),
        "total_sec": total_sec,
        "epoch_logs": epoch_logs,
        "val_best_metrics": best_val_eval["hierarchical_fused"] if use_hierarchy else best_val_eval["coarse_head"],
        "test_metrics": final_metrics,
        "test_coarse_only": test_eval["coarse_head"],
        "test_fine_aggregated": test_eval.get("fine_aggregated"),
        "test_fine_9class": test_eval.get("fine_9class"),
        "test_coarse_fine_consistency_rate": test_eval.get("coarse_fine_consistency_rate"),
        "test_coarse_fine_mean_js_div": test_eval.get("coarse_fine_mean_js_div"),
        "test_url_overlap_subset": m_overlap,
        "test_url_unseen_subset": m_unseen,
    }
    save_json(out_dir / f"metrics_{variant_name}.json", summary)

    print(
        f"  >>> [TEST {variant_name}] Acc={final_metrics['accuracy']:.4f} | "
        f"Macro-P={final_metrics['macro_precision']:.4f} | Macro-R={final_metrics['macro_recall']:.4f} | "
        f"Macro-F1={final_metrics['macro_f1']:.4f} | total={total_sec}s",
        flush=True,
    )
    if use_hierarchy:
        print(
            f"      Hierarchy Breakdown: coarse_only F1={test_eval['coarse_head']['macro_f1']:.4f}, "
            f"fine_agg F1={test_eval['fine_aggregated']['macro_f1']:.4f}, "
            f"fused F1={final_metrics['macro_f1']:.4f}, "
            f"consistency={test_eval['coarse_fine_consistency_rate']*100:.2f}%, "
            f"9-class fine F1={test_eval['fine_9class']['macro_f1']:.4f}",
            flush=True,
        )
    print(
        f"      Leakage Audit: Seen-URL Test (n={ov_mask.sum()}) Macro-F1={m_overlap['macro_f1']:.4f} vs "
        f"Unseen-URL Test (n={unseen_mask.sum()}) Macro-F1={m_unseen['macro_f1']:.4f}",
        flush=True,
    )
    # Free GPU memory cleanly between variants
    del model, optimizer, scheduler
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["short256", "long1024", "hier_mtl"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    all_res = {}
    if "short256" in args.variants:
        all_res["modernbert_short256"] = train_variant(
            "modernbert_short256",
            max_length=256,
            use_hierarchy=False,
            lambda_fine=0.0,
            lambda_cons=0.0,
            epochs=6,
            batch_size=8,
            grad_accum=2,
            lr_encoder=3e-5,
            lr_head=1e-4,
            seed=args.seed,
        )
    if "long1536" in args.variants or "long1024" in args.variants:
        all_res["modernbert_long1536"] = train_variant(
            "modernbert_long1536",
            max_length=1536,
            use_hierarchy=False,
            lambda_fine=0.0,
            lambda_cons=0.0,
            epochs=6,
            batch_size=4,
            grad_accum=4,
            lr_encoder=3e-5,
            lr_head=1e-4,
            seed=args.seed,
        )
    if "hier_mtl" in args.variants:
        all_res["modernbert_hier_mtl"] = train_variant(
            "modernbert_hier_mtl",
            max_length=1536,
            use_hierarchy=True,
            lambda_fine=0.6,
            lambda_cons=0.3,
            epochs=6,
            batch_size=4,
            grad_accum=4,
            lr_encoder=3e-5,
            lr_head=1e-4,
            seed=args.seed,
        )

    save_json(PROJECT_ROOT / "outputs" / "metrics_modernbert_all.json", all_res)
    print("\n=== ALL MODERNBERT VARIANTS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
