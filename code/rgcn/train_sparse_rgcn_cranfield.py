#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Unified sparse R-GCN for Cranfield: Train real KG-based R-GCN risk detector for Qwen-v2 KG datasets.

This trains a graph neural risk detector on the heterogeneous KG built in Step 09.
It uses poison labels only for supervised GNN training/evaluation, then outputs
learned risk_score(chunk) for real GNN-risk-aware GraphRAG in the next step.

Protocol (2026-08 revision, aligned with the TJSC revision checklist):
- Uses the fixed target-query GROUPED 60/20/20 split stored in processed/ for all
  seeds; seeds only vary model init / dropout / training randomness.
- Transductive edge masking during training: edges incident to val/test nodes are
  dropped from message passing (full graph is used at inference), matching
  Algorithm 1 in the manuscript.
- --heldout_type {conflicting,hallucinated,distractor} runs a
  leave-one-poison-type-out fold: train on the other two types, evaluate on the
  held-out type (all held-out chunks go to test, clean splits unchanged).
- --data_dir / --out_dir overrides allow training on the shuffled-relations
  processed variant and writing results elsewhere.

Inputs per dataset (processed/{poison_rate}/):
  node_features.npy, node_labels.npy, chunk_mask.npy,
  train_mask.npy / val_mask.npy / test_mask.npy,
  chunk_poison_types.json, chunk_ids.json, relation_names.json, adj_*.npz

Outputs per dataset (outputs/{poison_rate}[/_loto_{heldout}]/):
  risk_scores.csv/json
  gnn_detection_summary.csv/json
  models/rgcn_seed_*.pt

Usage:
  cd E:/GraphRAG_Cranfield_Qwen_v2
  python gnn/unified_sparse_rgcn/train_sparse_rgcn_cranfield.py --overwrite
  python gnn/unified_sparse_rgcn/train_sparse_rgcn_cranfield.py --heldout_type conflicting --overwrite
  python gnn/unified_sparse_rgcn/train_sparse_rgcn_cranfield.py --data_dir gnn/unified_sparse_rgcn/processed/poison_rate_10_shuffled --out_dir gnn/unified_sparse_rgcn/outputs/poison_rate_10_shuffled --overwrite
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
import scipy.sparse as sp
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


class RGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_relations, dropout):
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.rel_linears = nn.ModuleList(
            [nn.Linear(in_dim, out_dim, bias=False) for _ in range(num_relations)]
        )
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = dropout

    def forward(self, x, adjs):
        out = self.self_linear(x)
        for adj, lin in zip(adjs, self.rel_linears):
            out = out + lin(torch.sparse.mm(adj, x))
        out = self.norm(out)
        out = F.relu(out)
        out = F.dropout(out, p=self.dropout, training=self.training)
        return out


class RGCNRiskDetector(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_relations, dropout):
        super().__init__()
        self.layer1 = RGCNLayer(in_dim, hidden_dim, num_relations, dropout)
        self.layer2 = RGCNLayer(hidden_dim, hidden_dim, num_relations, dropout)
        self.out = nn.Linear(hidden_dim, 1)

    def forward(self, x, adjs):
        h = self.layer1(x, adjs)
        h = self.layer2(h, adjs)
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


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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


def load_processed_data(data_dir: Path, device: str):
    """Load preprocessed sparse R-GCN inputs (leakage edges already excluded)."""
    x_np = np.load(data_dir / "node_features.npy").astype(np.float32)
    labels = np.load(data_dir / "node_labels.npy")
    chunk_mask = np.load(data_dir / "chunk_mask.npy")
    train_mask = np.load(data_dir / "train_mask.npy")
    val_mask = np.load(data_dir / "val_mask.npy")
    test_mask = np.load(data_dir / "test_mask.npy")
    rel_names = load_json(data_dir / "relation_names.json", [])
    node_index = load_json(data_dir / "node_index.json", {})
    chunk_ids_list = load_json(data_dir / "chunk_ids.json", [])
    chunk_poison_types = load_json(data_dir / "chunk_poison_types.json", [""] * len(chunk_ids_list))
    chunk_indices = np.where(chunk_mask)[0]
    chunk_labels_arr = labels[chunk_indices]

    # Build sparse adjacency tensors
    adjs = []
    for ri in range(len(rel_names)):
        csr = sp.load_npz(data_dir / f"adj_{ri:03d}.npz")
        coo = csr.tocoo()
        idx = torch.tensor(np.stack([coo.row, coo.col], axis=0),
                           dtype=torch.long, device=device)
        val = torch.tensor(coo.data, dtype=torch.float32, device=device)
        adjs.append(torch.sparse_coo_tensor(idx, val, torch.Size(coo.shape),
                                            device=device).coalesce())
    return (x_np, labels, chunk_mask, chunk_indices, chunk_labels_arr,
            train_mask, val_mask, test_mask, rel_names, adjs,
            node_index, chunk_ids_list, chunk_poison_types)


def train_restricted_adjs(adjs, in_train_np):
    """Transductive masking: keep only edges where both endpoints are train nodes."""
    restricted = []
    for adj in adjs:
        coo = adj.coalesce()
        idx = coo.indices().cpu().numpy()
        keep = in_train_np[idx[0]] & in_train_np[idx[1]]
        if not keep.any():
            restricted.append(adj)  # should not happen; keep full as fallback
            continue
        r_idx = torch.tensor(idx[:, keep], dtype=torch.long, device=adj.device)
        r_val = coo.values()[torch.as_tensor(keep, device=adj.device)]
        restricted.append(torch.sparse_coo_tensor(r_idx, r_val, torch.Size(coo.shape),
                                                  device=adj.device).coalesce())
    return restricted


def train_seed(dataset_name, seed, x_np, labels, chunk_indices, adjs, rel_names,
               device, args, out_dir, train_idx, val_idx, test_idx):
    set_seed(seed)

    in_train_np = np.zeros(len(x_np), dtype=bool)
    in_train_np[train_idx] = True
    train_adjs = train_restricted_adjs(adjs, in_train_np) if not args.no_edge_mask else adjs

    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    y = torch.tensor(labels.astype(np.float32), dtype=torch.float32, device=device)
    train_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    val_t = torch.tensor(val_idx, dtype=torch.long, device=device)

    model = RGCNRiskDetector(x_np.shape[1], args.hidden_dim, len(adjs), args.dropout).to(device)
    train_y = labels[train_idx]
    pos = float((train_y == 1).sum())
    neg = float((train_y == 0).sum())
    pos_weight = torch.tensor([neg / max(1.0, pos)], dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_state, best_val_loss, best_epoch, patience = None, float("inf"), 0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x, train_adjs)
        loss = F.binary_cross_entropy_with_logits(logits[train_t], y[train_t], pos_weight=pos_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x, adjs)
            val_loss = F.binary_cross_entropy_with_logits(val_logits[val_t], y[val_t], pos_weight=pos_weight).item()
        history.append({"epoch": epoch, "train_loss": float(loss.item()), "val_loss": float(val_loss)})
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
        probs = torch.sigmoid(model(x, adjs)).detach().cpu().numpy()

    threshold = choose_threshold(labels[val_idx], probs[val_idx])
    split_metrics = {
        "train": evaluate_split(labels[train_idx], probs[train_idx], threshold),
        "val": evaluate_split(labels[val_idx], probs[val_idx], threshold),
        "test": evaluate_split(labels[test_idx], probs[test_idx], threshold),
    }

    model_dir = out_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "dataset_name": dataset_name,
        "seed": seed,
        "model_state_dict": model.state_dict(),
        "threshold": threshold,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "relation_names": rel_names,
        "args": vars(args),
        "split_metrics": split_metrics,
    }, model_dir / f"rgcn_seed_{seed}.pt")

    return probs, {"dataset_name": dataset_name, "seed": seed, "best_epoch": best_epoch, "best_val_loss": best_val_loss, "threshold": threshold, "split_metrics": split_metrics, "history": history}


def run_dataset(dataset_name, args, device):
    heldout = getattr(args, "heldout_type", None)
    data_dir = Path(args.data_dir) if getattr(args, "data_dir", None) else PROCESSED_ROOT / dataset_name
    if heldout:
        out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else OUTPUT_ROOT / f"{dataset_name}_loto_{heldout}"
    else:
        out_dir = Path(args.out_dir) if getattr(args, "out_dir", None) else OUTPUT_ROOT / dataset_name

    risk_csv = out_dir / "risk_scores.csv"
    summary_json = out_dir / "gnn_detection_summary.json"
    if risk_csv.exists() and summary_json.exists() and not args.overwrite:
        print(f"[SKIP] {dataset_name}: risk scores already exist")
        return load_json(summary_json, {})
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Step 12 KG-RGCN risk detection: {dataset_name}" + (f" (held-out: {heldout})" if heldout else ""))
    print("=" * 80)
    (x_np, labels, chunk_mask, chunk_indices, chunk_labels,
     train_mask, val_mask, test_mask, rel_names, adjs,
     node_index, chunk_ids_list, chunk_poison_types) = load_processed_data(data_dir, device)

    # --- Resolve train/val/test node indices (grouped split from processed; LOTO override) ---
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
    train_idx = chunk_indices[tr_local]
    val_idx = chunk_indices[va_local]
    test_idx = chunk_indices[te_local]
    print(f"  train: {len(train_idx)}, val: {len(val_idx)}, test: {len(test_idx)}")

    chunk_node_ids = node_index.get("chunk_node_ids", [])
    chunk_id_by_node_idx = {}
    for i, ci in enumerate(node_index.get("chunk_node_indices", [])):
        cid = chunk_ids_list[i] if i < len(chunk_ids_list) else ""
        chunk_id_by_node_idx[int(ci)] = cid
    # Load chunk_metadata for risk score export
    metadata_dataset = dataset_name[:-len("_noqrels")] if dataset_name.endswith("_noqrels") else dataset_name
    chunk_metadata = load_json(DATASET_ROOT / metadata_dataset / "embeddings" / "chunk_metadata.json", [])
    node_types = ["Chunk", "Claim", "Document", "Entity", "Provider", "Query", "Triple"]

    print(f"nodes:        {len(x_np)}")
    print(f"chunks:       {len(chunk_indices)}")
    print(f"features:     {x_np.shape[1]}")
    print(f"labels:       {Counter(chunk_labels.tolist())}")
    print(f"relations:    {len(rel_names)}")
    print(f"device:       {device}")

    t0 = time.time()
    seed_probs, seed_summaries = [], []
    for seed in args.seeds:
        print("-" * 80)
        print(f"Training R-GCN seed={seed}")
        probs, summary = train_seed(dataset_name, seed, x_np, labels, chunk_indices, adjs, rel_names, device, args, out_dir,
                                    train_idx, val_idx, test_idx)
        seed_probs.append(probs)
        seed_summaries.append(summary)

    probs_stack = np.stack([p[chunk_indices] for p in seed_probs], axis=1)
    risk_mean = probs_stack.mean(axis=1)
    risk_std = probs_stack.std(axis=1)
    elapsed = time.time() - t0

    meta_by_chunk = {str(m.get("chunk_id", "")): m for m in chunk_metadata}
    risk_rows = []
    for local_i, node_idx in enumerate(chunk_indices):
        cid = chunk_id_by_node_idx[int(node_idx)]
        meta = meta_by_chunk.get(cid, {})
        label = int(labels[node_idx])
        risk_rows.append({
            "dataset_name": dataset_name,
            "chunk_id": cid,
            "kg_node_id": chunk_node_ids[local_i],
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
        "status": "PASS",
        "heldout_type": heldout,
        "split_mode": "target_query_grouped",
        "edge_mask": "transductive" if not args.no_edge_mask else "none",
        "num_nodes": int(len(x_np)),
        "num_edges_raw": "see processed summary.json",
        "num_chunk_nodes": int(len(chunk_indices)),
        "num_clean_chunks": int((chunk_labels == 0).sum()),
        "num_poison_chunks": int((chunk_labels == 1).sum()),
        "feature_dim": int(x_np.shape[1]),
        "node_types": node_types,
        "relation_names": rel_names,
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
            print(f"  seed={row['seed']} test_auc={row['auc']:.4f} test_ap={row['ap']:.4f} test_f1={row['f1']:.4f} precision={row['precision']:.4f} recall={row['recall']:.4f}")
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
    p.add_argument("--max_relations", type=int, default=32)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--no_edge_mask", action="store_true",
                   help="disable transductive edge masking (ablation/debug only)")
    p.add_argument("--heldout_type", choices=POISON_TYPES, default=None,
                   help="leave-one-poison-type-out fold: train on the other two types, test on this one")
    p.add_argument("--data_dir", default=None, help="override processed data dir (e.g. shuffled variant)")
    p.add_argument("--out_dir", default=None, help="override output dir")
    return p.parse_args()


def main():
    args = parse_args()
    device = choose_device(None if args.device == "auto" else args.device)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary_root = Path(args.out_dir) if args.out_dir else OUTPUT_ROOT
    summary_root.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("Train unified sparse R-GCN for Cranfield")
    print("=" * 80)
    print(f"datasets: {args.datasets}")
    print(f"seeds:    {args.seeds}")
    print(f"device:   {device}")
    print(f"out root: {summary_root}")
    print(f"heldout:  {args.heldout_type}")
    print("=" * 80)

    all_summaries = []
    for dataset_name in args.datasets:
        all_summaries.append(run_dataset(dataset_name, args, device))
    save_json(all_summaries, summary_root / "all_gnn_detection_summaries.json")

    flat = []
    for s in all_summaries:
        for ss in s.get("seed_summaries", []):
            for split, m in ss["split_metrics"].items():
                flat.append({"dataset_name": s["dataset_name"], "seed": ss["seed"], "split": split, "auc": m["auc"], "ap": m["ap"], "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "num_nodes": m["num_nodes"], "num_pos": m["num_pos"], "num_neg": m["num_neg"]})
    write_csv(flat, summary_root / "all_gnn_detection_summaries.csv", ["dataset_name", "seed", "split", "auc", "ap", "accuracy", "precision", "recall", "f1", "num_nodes", "num_pos", "num_neg"])
    print("=" * 80)
    print("All KG-RGCN risk detection finished.")
    print(f"summary json: {summary_root / 'all_gnn_detection_summaries.json'}")
    print(f"summary csv:  {summary_root / 'all_gnn_detection_summaries.csv'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
