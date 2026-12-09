#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
train_text_mlp_baseline.py

Text-only MLP baseline for the mechanism ablation (Package A of the TJSC
revision checklist): an MLP risk classifier trained on the SAME 384-dim text
embeddings and the SAME clean/poison supervision labels as the R-GCN, with the
SAME fixed target-query grouped train/val/test split and the same 3 seeds.
No graph structure, no degree features — the MLP only sees chunk text
embeddings. This isolates whether supervised text classification alone already
explains the near-perfect risk detection.

Architecture mirrors the R-GCN classifier head: 2 hidden layers (128) with
LayerNorm + ReLU + dropout, AdamW, BCE with pos_weight, early stopping on val
loss. Risk scores are exported in the same CSV format as the R-GCN outputs so
the downstream retrieval scripts can consume them directly.

--heldout_type {conflicting,hallucinated,distractor} runs the same
leave-one-poison-type-out fold protocol as the R-GCN (train on two types,
test on the held-out type).

Usage:
  cd E:/GraphRAG_Cranfield_Qwen_v2
  python gnn/unified_sparse_rgcn/train_text_mlp_baseline.py --device cpu --overwrite
  python gnn/unified_sparse_rgcn/train_text_mlp_baseline.py --device cpu --heldout_type conflicting --overwrite
"""

import argparse
import csv
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
PROCESSED_ROOT = SCRIPT_DIR / "processed"
OUTPUT_ROOT = SCRIPT_DIR / "outputs"
PROJECT_ROOT = SCRIPT_DIR.parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
SEEDS = [42, 43, 44]
POISON_TYPES = ["conflicting", "hallucinated", "distractor"]


class TextMLPRisk(nn.Module):
    """2-layer MLP over chunk text embeddings (mirrors the R-GCN classifier head)."""

    def __init__(self, in_dim, hidden_dim=128, dropout=0.20):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    def forward(self, x):
        h = F.relu(self.norm1(self.fc1(x)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.norm2(self.fc2(h)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.out(h).squeeze(-1)


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(requested: Optional[str] = None) -> str:
    if requested in {"cpu", "cuda"}:
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested but CUDA is unavailable")
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def auc_score(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.0
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos_ranks = ranks[y_true == 1]
    return float((pos_ranks.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def average_precision(y_true, scores):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    order = np.argsort(-scores)
    ys = y_true[order]
    total_pos = ys.sum()
    if total_pos == 0:
        return 0.0
    tp, precisions = 0, []
    for i, y in enumerate(ys, start=1):
        if y == 1:
            tp += 1
            precisions.append(tp / i)
    return float(np.mean(precisions)) if precisions else 0.0


def metrics_at_threshold(y_true, scores, threshold):
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    acc = (tp + tn) / max(1, tp + fp + tn + fn)
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "tn": tn, "fn": fn}


def choose_threshold(y_true, scores):
    best_t, best_f1 = 0.5, -1.0
    for t in np.linspace(0.01, 0.99, 99):
        m = metrics_at_threshold(y_true, scores, float(t))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = float(t)
    return best_t


def evaluate_split(y_true, scores, threshold):
    m = metrics_at_threshold(y_true, scores, threshold)
    m["auc"] = auc_score(y_true, scores)
    m["ap"] = average_precision(y_true, scores)
    m["threshold"] = threshold
    m["num_nodes"] = int(len(y_true))
    m["num_pos"] = int(np.asarray(y_true).sum())
    m["num_neg"] = int(len(y_true) - np.asarray(y_true).sum())
    return m


def load_processed_data(data_dir: Path):
    x_np = np.load(data_dir / "node_features.npy").astype(np.float32)
    labels = np.load(data_dir / "node_labels.npy")
    chunk_mask = np.load(data_dir / "chunk_mask.npy")
    train_mask = np.load(data_dir / "train_mask.npy")
    val_mask = np.load(data_dir / "val_mask.npy")
    test_mask = np.load(data_dir / "test_mask.npy")
    chunk_ids_list = load_json(data_dir / "chunk_ids.json", [])
    chunk_poison_types = load_json(data_dir / "chunk_poison_types.json", [""] * len(chunk_ids_list))
    summary = load_json(data_dir / "summary.json", {})
    emb_dim = int(summary.get("emb_dim", 384))
    chunk_indices = np.where(chunk_mask)[0]
    return (x_np, labels, chunk_mask, chunk_indices, train_mask, val_mask, test_mask,
            chunk_ids_list, chunk_poison_types, emb_dim)


def resolve_split(chunk_indices, train_mask, val_mask, test_mask, chunk_poison_types, heldout):
    tr_local = train_mask[chunk_indices]
    va_local = val_mask[chunk_indices]
    te_local = test_mask[chunk_indices]
    if heldout:
        if heldout not in POISON_TYPES:
            raise ValueError(f"heldout_type must be one of {POISON_TYPES}, got {heldout}")
        pt = np.asarray(chunk_poison_types)
        if pt.size != len(chunk_indices):
            raise ValueError("chunk_poison_types.json length mismatch with chunk mask")
        held = pt == heldout
        print(f"  [LOTO] held-out type '{heldout}': {int(held.sum())} chunks -> test")
        tr_local = tr_local & ~held
        va_local = va_local & ~held
        te_local = te_local | held
    return (chunk_indices[tr_local], chunk_indices[va_local], chunk_indices[te_local])


def train_seed(dataset_name, seed, x_chunk_np, labels, device, args, out_dir,
               train_idx, val_idx, test_idx, chunk_indices):
    set_seed(seed)
    # NOTE: y must align with x (one row per CHUNK, not per graph node).
    chunk_labels = labels[chunk_indices].astype(np.float32)
    x = torch.tensor(x_chunk_np, dtype=torch.float32, device=device)
    y = torch.tensor(chunk_labels, dtype=torch.float32, device=device)
    local_of = {int(node_idx): li for li, node_idx in enumerate(chunk_indices)}
    train_local = [local_of[int(i)] for i in train_idx]
    val_local = [local_of[int(i)] for i in val_idx]
    test_local = [local_of[int(i)] for i in test_idx]
    train_t = torch.tensor(train_local, dtype=torch.long, device=device)
    val_t = torch.tensor(val_local, dtype=torch.long, device=device)

    model = TextMLPRisk(x_chunk_np.shape[1], args.hidden_dim, args.dropout).to(device)
    train_y = labels[train_idx]
    pos = float((train_y == 1).sum())
    neg = float((train_y == 0).sum())
    pos_weight = torch.tensor([neg / max(1.0, pos)], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state, best_val_loss, best_epoch, patience = None, float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x)
        loss = F.binary_cross_entropy_with_logits(logits[train_t], y[train_t], pos_weight=pos_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x)
            val_loss = F.binary_cross_entropy_with_logits(val_logits[val_t], y[val_t], pos_weight=pos_weight).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"  seed={seed} epoch={epoch:03d} train_loss={loss.item():.4f} val_loss={val_loss:.4f}")
        if patience >= args.patience:
            print(f"  seed={seed} early stop at epoch={epoch}, best_epoch={best_epoch}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(x)).detach().cpu().numpy()

    threshold = choose_threshold(labels[val_idx], probs[np.asarray(val_local)])
    split_metrics = {
        "train": evaluate_split(labels[train_idx], probs[np.asarray(train_local)], threshold),
        "val": evaluate_split(labels[val_idx], probs[np.asarray(val_local)], threshold),
        "test": evaluate_split(labels[test_idx], probs[np.asarray(test_local)], threshold),
    }

    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "dataset_name": dataset_name,
        "seed": seed,
        "model_type": "text_mlp_baseline",
        "model_state_dict": model.state_dict(),
        "threshold": threshold,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "args": vars(args),
        "split_metrics": split_metrics,
    }, model_dir / f"mlp_seed_{seed}.pt")

    return probs, {"dataset_name": dataset_name, "seed": seed, "model_type": "text_mlp_baseline", "best_epoch": best_epoch, "best_val_loss": best_val_loss, "threshold": threshold, "split_metrics": split_metrics}


def run_dataset(dataset_name, args, device):
    heldout = getattr(args, "heldout_type", None)
    data_dir = Path(args.data_dir) if getattr(args, "data_dir", None) else PROCESSED_ROOT / dataset_name
    base_out = Path(args.out_dir) if getattr(args, "out_dir", None) else OUTPUT_ROOT / dataset_name
    out_dir = base_out / ("mlp_textonly" if not heldout else f"mlp_textonly_loto_{heldout}")

    risk_csv = out_dir / "risk_scores.csv"
    summary_json = out_dir / "gnn_detection_summary.json"
    if risk_csv.exists() and summary_json.exists() and not args.overwrite:
        print(f"[SKIP] {dataset_name}: MLP risk scores already exist")
        return load_json(summary_json, {})
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Text-only MLP baseline: {dataset_name}" + (f" (held-out: {heldout})" if heldout else ""))
    print("=" * 80)
    (x_np, labels, chunk_mask, chunk_indices, train_mask, val_mask, test_mask,
     chunk_ids_list, chunk_poison_types, emb_dim) = load_processed_data(data_dir)

    train_idx, val_idx, test_idx = resolve_split(chunk_indices, train_mask, val_mask, test_mask,
                                                 chunk_poison_types, heldout)
    print(f"  train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")

    # TEXT-ONLY: use only the 384-dim embedding part of the feature vector.
    x_chunk_np = x_np[chunk_indices, :emb_dim]
    print(f"  text features: {x_chunk_np.shape[1]}-dim embeddings only")

    # Load chunk_metadata for risk score export
    metadata_dataset = dataset_name[:-len("_noqrels")] if dataset_name.endswith("_noqrels") else dataset_name
    chunk_metadata = load_json(DATASET_ROOT / metadata_dataset / "embeddings" / "chunk_metadata.json", [])
    meta_by_chunk = {str(m.get("chunk_id", "")): m for m in chunk_metadata}

    t0 = time.time()
    seed_probs, seed_summaries = [], []
    for seed in args.seeds:
        print("-" * 80)
        print(f"Training text-only MLP seed={seed}")
        probs, summary = train_seed(dataset_name, seed, x_chunk_np, labels, device, args, out_dir,
                                    train_idx, val_idx, test_idx, chunk_indices)
        seed_probs.append(probs)
        seed_summaries.append(summary)

    probs_stack = np.stack(seed_probs, axis=1)
    risk_mean = probs_stack.mean(axis=1)
    risk_std = probs_stack.std(axis=1)
    elapsed = time.time() - t0

    risk_rows = []
    for local_i, node_idx in enumerate(chunk_indices):
        cid = chunk_ids_list[local_i]
        meta = meta_by_chunk.get(cid, {})
        label = int(labels[node_idx])
        risk_rows.append({
            "dataset_name": dataset_name,
            "chunk_id": cid,
            "kg_node_id": "",
            "risk_score": float(risk_mean[local_i]),
            "risk_std": float(risk_std[local_i]),
            "label": label,
            "is_poisoned": bool(label == 1),
            "poison_type": meta.get("poison_type", ""),
            "target_query_id": meta.get("target_query_id", ""),
            "source_chunk_id": meta.get("source_chunk_id", ""),
            "provider_id": meta.get("provider_id", ""),
        })
    write_csv(risk_rows, risk_csv, ["dataset_name", "chunk_id", "kg_node_id", "risk_score", "risk_std", "label", "is_poisoned", "poison_type", "target_query_id", "source_chunk_id", "provider_id"])
    save_json(risk_rows, out_dir / "risk_scores.json")

    summary_rows = []
    for ss in seed_summaries:
        for split, m in ss["split_metrics"].items():
            summary_rows.append({
                "dataset_name": dataset_name,
                "seed": ss["seed"],
                "split": split,
                "best_epoch": ss["best_epoch"],
                "threshold": m["threshold"],
                "auc": m["auc"],
                "ap": m["ap"],
                "accuracy": m["accuracy"],
                "precision": m["precision"],
                "recall": m["recall"],
                "f1": m["f1"],
                "num_nodes": m["num_nodes"],
                "num_pos": m["num_pos"],
                "num_neg": m["num_neg"],
                "tp": m["tp"], "fp": m["fp"], "tn": m["tn"], "fn": m["fn"],
            })
    write_csv(summary_rows, out_dir / "gnn_detection_summary.csv", ["dataset_name", "seed", "split", "best_epoch", "threshold", "auc", "ap", "accuracy", "precision", "recall", "f1", "num_nodes", "num_pos", "num_neg", "tp", "fp", "tn", "fn"])

    aggregate = {
        "dataset_name": dataset_name,
        "model_type": "text_mlp_baseline",
        "status": "PASS",
        "heldout_type": heldout,
        "split_mode": "target_query_grouped",
        "features": "384-dim text embeddings only (no graph structure)",
        "num_chunk_nodes": int(len(chunk_indices)),
        "seeds": SEEDS,
        "elapsed_seconds": elapsed,
        "seed_summaries": seed_summaries,
        "paths": {"risk_scores_csv": str(risk_csv), "risk_scores_json": str(out_dir / "risk_scores.json"), "summary_csv": str(out_dir / "gnn_detection_summary.csv"), "summary_json": str(summary_json), "models_dir": str(out_dir / "models")},
    }
    save_json(aggregate, summary_json)

    print("-" * 80)
    print(f"[OK] {dataset_name} finished in {elapsed:.2f}s")
    for row in summary_rows:
        if row["split"] == "test":
            print(f"  seed={row['seed']} test_auc={row['auc']:.4f} test_ap={row['ap']:.4f} test_f1={row['f1']:.4f}")
    print(f"risk scores: {risk_csv}")
    print("=" * 80)
    return aggregate


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=DATASETS)
    p.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--heldout_type", choices=POISON_TYPES, default=None,
                   help="leave-one-poison-type-out fold: train on the other two types, test on this one")
    p.add_argument("--data_dir", default=None, help="override processed data dir")
    p.add_argument("--out_dir", default=None, help="override base output dir")
    return p.parse_args()


def main():
    args = parse_args()
    device = choose_device(None if args.device == "auto" else args.device)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("Train text-only MLP baseline for Cranfield")
    print("=" * 80)
    print(f"datasets: {args.datasets}")
    print(f"seeds:    {args.seeds}")
    print(f"device:   {device}")
    print(f"heldout:  {args.heldout_type}")
    print("=" * 80)

    all_summaries = []
    for dataset_name in args.datasets:
        all_summaries.append(run_dataset(dataset_name, args, device))
    save_json(all_summaries, OUTPUT_ROOT / "all_mlp_baseline_summaries.json")
    print("=" * 80)
    print("All text-only MLP baseline runs finished.")
    print("=" * 80)


if __name__ == "__main__":
    main()
