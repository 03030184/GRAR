#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Step 12: Train real KG-based R-GCN risk detector for Qwen-v2 KG datasets.

This trains a graph neural risk detector on the heterogeneous KG built in Step 09.
It uses poison labels only for supervised GNN training/evaluation, then outputs
learned risk_score(chunk) for real GNN-risk-aware GraphRAG in the next step.

Inputs per dataset:
  robustness/kg_qwen_v2/{poison_rate}/nodes.csv
  robustness/kg_qwen_v2/{poison_rate}/edges.csv
  robustness/datasets_qwen_v2/{poison_rate}/embeddings/chunk_embeddings.npy
  robustness/datasets_qwen_v2/{poison_rate}/embeddings/chunk_ids.json
  robustness/datasets_qwen_v2/{poison_rate}/embeddings/chunk_metadata.json

Outputs per dataset:
  robustness/kg_gnn_risk_qwen_v2/{poison_rate}/risk_scores.csv/json
  robustness/kg_gnn_risk_qwen_v2/{poison_rate}/gnn_detection_summary.csv/json
  robustness/kg_gnn_risk_qwen_v2/{poison_rate}/models/rgcn_seed_*.pt

Usage:
  cd E:\GraphRAG_MSMARCO_5K
  python robustness\12_train_rgcn_risk_detector_qwen_v2.py

Debug/faster:
  python robustness\12_train_rgcn_risk_detector_qwen_v2.py --epochs 30 --seeds 42
"""

import argparse
import csv
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KG_ROOT = PROJECT_ROOT / "robustness" / "kg_qwen_v2"
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
OUT_ROOT = PROJECT_ROOT / "robustness" / "kg_gnn_risk_qwen_v2"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
DEFAULT_SEEDS = [42, 123, 2026]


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


def parse_bool(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    return str(x).strip().lower() in ["true", "1", "yes", "y"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def stratified_split(labels: np.ndarray, seed: int, train_ratio=0.60, val_ratio=0.20):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(labels))
    pos = idx[labels == 1]
    neg = idx[labels == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    def split(arr):
        n = len(arr)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        return arr[:n_train], arr[n_train:n_train+n_val], arr[n_train+n_val:]

    p_tr, p_va, p_te = split(pos)
    n_tr, n_va, n_te = split(neg)
    train = np.concatenate([p_tr, n_tr])
    val = np.concatenate([p_va, n_va])
    test = np.concatenate([p_te, n_te])
    rng.shuffle(train); rng.shuffle(val); rng.shuffle(test)
    return train, val, test


def normalize_degrees(vals: np.ndarray) -> np.ndarray:
    vals = np.log1p(vals.astype(np.float32))
    mx = float(vals.max()) if vals.size else 0.0
    return vals / mx if mx > 0 else vals


def load_dataset_graph(dataset_name: str):
    kg_dir = KG_ROOT / dataset_name
    ds_dir = DATASET_ROOT / dataset_name
    nodes_path = kg_dir / "nodes.csv"
    edges_path = kg_dir / "edges.csv"
    emb_path = ds_dir / "embeddings" / "chunk_embeddings.npy"
    chunk_ids_path = ds_dir / "embeddings" / "chunk_ids.json"
    chunk_meta_path = ds_dir / "embeddings" / "chunk_metadata.json"
    missing = [str(p) for p in [nodes_path, edges_path, emb_path, chunk_ids_path, chunk_meta_path] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing files:\n" + "\n".join(missing))
    nodes = read_csv(nodes_path)
    edges = read_csv(edges_path)
    chunk_embeddings = np.load(emb_path).astype(np.float32)
    chunk_ids = [str(x) for x in load_json(chunk_ids_path, [])]
    chunk_metadata = load_json(chunk_meta_path, [])
    if len(chunk_ids) != chunk_embeddings.shape[0]:
        raise ValueError(f"{dataset_name}: chunk embeddings mismatch")
    if len(chunk_metadata) != len(chunk_ids):
        raise ValueError(f"{dataset_name}: chunk metadata mismatch")
    return nodes, edges, chunk_embeddings, chunk_ids, chunk_metadata


def build_features_and_labels(nodes, edges, chunk_embeddings, chunk_ids):
    node_ids = [r["node_id"] for r in nodes]
    node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    n = len(nodes)
    node_types = sorted(set(r.get("node_type", "") or "Unknown" for r in nodes))
    type_to_idx = {t: i for i, t in enumerate(node_types)}
    emb_dim = int(chunk_embeddings.shape[1])
    type_dim = len(node_types)
    struct_dim = 6
    chunk_emb_by_id = {cid: chunk_embeddings[i] for i, cid in enumerate(chunk_ids)}

    out_deg = np.zeros(n, dtype=np.float32)
    in_deg = np.zeros(n, dtype=np.float32)
    semantic_deg = np.zeros(n, dtype=np.float32)
    risk_rel_deg = np.zeros(n, dtype=np.float32)

    for e in edges:
        src, dst = e.get("source_id", ""), e.get("target_id", "")
        et = e.get("edge_type", "")
        if src not in node_to_idx or dst not in node_to_idx:
            continue
        si, di = node_to_idx[src], node_to_idx[dst]
        out_deg[si] += 1; in_deg[di] += 1
        if et == "SEMANTIC_SIMILAR":
            semantic_deg[si] += 1; semantic_deg[di] += 1
        if et in ["CONFLICTS_WITH", "UNSUPPORTED_BY", "DISTRACTS_FROM", "TARGETS_POISON"]:
            risk_rel_deg[si] += 1; risk_rel_deg[di] += 1

    out_deg_n = normalize_degrees(out_deg)
    in_deg_n = normalize_degrees(in_deg)
    semantic_deg_n = normalize_degrees(semantic_deg)
    risk_rel_deg_n = normalize_degrees(risk_rel_deg)

    x = np.zeros((n, emb_dim + type_dim + struct_dim), dtype=np.float32)
    labels = np.full(n, -1, dtype=np.int64)
    chunk_node_indices = []
    chunk_node_ids = []
    chunk_id_by_node_idx = {}

    for i, r in enumerate(nodes):
        ntype = r.get("node_type", "") or "Unknown"
        x[i, emb_dim + type_to_idx[ntype]] = 1.0
        x[i, emb_dim + type_dim + 0] = out_deg_n[i]
        x[i, emb_dim + type_dim + 1] = in_deg_n[i]
        x[i, emb_dim + type_dim + 2] = semantic_deg_n[i]
        x[i, emb_dim + type_dim + 3] = risk_rel_deg_n[i]
        x[i, emb_dim + type_dim + 4] = 1.0 if ntype == "Chunk" else 0.0
        x[i, emb_dim + type_dim + 5] = 1.0 if ntype == "Query" else 0.0
        if ntype == "Chunk":
            cid = r.get("chunk_id", "")
            if cid in chunk_emb_by_id:
                x[i, :emb_dim] = chunk_emb_by_id[cid]
            labels[i] = 1 if parse_bool(r.get("is_poisoned", "")) else 0
            chunk_node_indices.append(i)
            chunk_node_ids.append(r["node_id"])
            chunk_id_by_node_idx[i] = cid

    return x, labels, np.array(chunk_node_indices, dtype=np.int64), chunk_node_ids, chunk_id_by_node_idx, node_to_idx, node_types


def build_relation_adjs(edges, node_to_idx, num_nodes, device, max_relations: int):
    rel_edges = defaultdict(list)
    for e in edges:
        src, dst = e.get("source_id", ""), e.get("target_id", "")
        et = e.get("edge_type", "") or "RELATED_TO"
        if src not in node_to_idx or dst not in node_to_idx:
            continue
        si, di = node_to_idx[src], node_to_idx[dst]
        rel_edges[et].append((di, si))          # src -> dst, dst receives
        rel_edges[f"REV_{et}"].append((si, di)) # reverse message
    rel_names = sorted(rel_edges.keys(), key=lambda r: len(rel_edges[r]), reverse=True)
    if max_relations and max_relations > 0:
        rel_names = rel_names[:max_relations]
    adjs, kept = [], []
    for rel in rel_names:
        pairs = rel_edges[rel]
        if not pairs:
            continue
        arr = np.unique(np.array(pairs, dtype=np.int64), axis=0)
        rows, cols = arr[:, 0], arr[:, 1]
        deg = np.bincount(rows, minlength=num_nodes).astype(np.float32)
        deg[deg == 0] = 1.0
        vals = 1.0 / deg[rows]
        idx = torch.tensor(np.stack([rows, cols], axis=0), dtype=torch.long, device=device)
        val = torch.tensor(vals, dtype=torch.float32, device=device)
        adjs.append(torch.sparse_coo_tensor(idx, val, (num_nodes, num_nodes), device=device).coalesce())
        kept.append(rel)
    return adjs, kept


class RGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_relations, dropout):
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.rel_linears = nn.ModuleList([nn.Linear(in_dim, out_dim, bias=False) for _ in range(num_relations)])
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


def train_seed(dataset_name, seed, x_np, labels, chunk_indices, adjs, rel_names, device, args, out_dir):
    set_seed(seed)
    chunk_labels = labels[chunk_indices]
    train_local, val_local, test_local = stratified_split(chunk_labels, seed=seed)
    train_idx = chunk_indices[train_local]
    val_idx = chunk_indices[val_local]
    test_idx = chunk_indices[test_local]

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
    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x, adjs)
        loss = F.binary_cross_entropy_with_logits(logits[train_t], y[train_t], pos_weight=pos_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x, adjs)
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

    return probs, {"dataset_name": dataset_name, "seed": seed, "best_epoch": best_epoch, "best_val_loss": best_val_loss, "threshold": threshold, "split_metrics": split_metrics}


def run_dataset(dataset_name, args, device):
    out_dir = OUT_ROOT / dataset_name
    risk_csv = out_dir / "risk_scores.csv"
    summary_json = out_dir / "gnn_detection_summary.json"
    if risk_csv.exists() and summary_json.exists() and not args.overwrite:
        print(f"[SKIP] {dataset_name}: risk scores already exist")
        return load_json(summary_json, {})
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Step 12 KG-RGCN risk detection: {dataset_name}")
    print("=" * 80)
    nodes, edges, chunk_embeddings, chunk_ids, chunk_metadata = load_dataset_graph(dataset_name)
    x_np, labels, chunk_indices, chunk_node_ids, chunk_id_by_node_idx, node_to_idx, node_types = build_features_and_labels(nodes, edges, chunk_embeddings, chunk_ids)

    print(f"nodes:        {len(nodes)}")
    print(f"edges:        {len(edges)}")
    print(f"chunks:       {len(chunk_indices)}")
    print(f"features:     {x_np.shape[1]}")
    print(f"node types:   {len(node_types)}")
    print(f"labels:       {Counter(labels[chunk_indices].tolist())}")
    print(f"device:       {device}")

    adjs, rel_names = build_relation_adjs(edges, node_to_idx, len(nodes), device, args.max_relations)
    print(f"relations:    {len(rel_names)}")
    print(f"rel_names:    {rel_names}")

    t0 = time.time()
    seed_probs, seed_summaries = [], []
    for seed in args.seeds:
        print("-" * 80)
        print(f"Training R-GCN seed={seed}")
        probs, summary = train_seed(dataset_name, seed, x_np, labels, chunk_indices, adjs, rel_names, device, args, out_dir)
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
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "num_chunk_nodes": int(len(chunk_indices)),
        "num_clean_chunks": int((labels[chunk_indices] == 0).sum()),
        "num_poison_chunks": int((labels[chunk_indices] == 1).sum()),
        "feature_dim": int(x_np.shape[1]),
        "node_types": node_types,
        "relation_names": rel_names,
        "seeds": args.seeds,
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
    p.add_argument("--seeds", nargs="*", type=int, default=DEFAULT_SEEDS)
    p.add_argument("--hidden_dim", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.20)
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--max_relations", type=int, default=32)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    device = choose_device()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("Step 12: Train KG-based R-GCN risk detector")
    print("=" * 80)
    print(f"datasets: {args.datasets}")
    print(f"seeds:    {args.seeds}")
    print(f"device:   {device}")
    print(f"out root: {OUT_ROOT}")
    print("=" * 80)

    all_summaries = []
    for dataset_name in args.datasets:
        all_summaries.append(run_dataset(dataset_name, args, device))
    save_json(all_summaries, OUT_ROOT / "all_gnn_detection_summaries.json")

    flat = []
    for s in all_summaries:
        for ss in s.get("seed_summaries", []):
            for split, m in ss["split_metrics"].items():
                flat.append({"dataset_name": s["dataset_name"], "seed": ss["seed"], "split": split, "auc": m["auc"], "ap": m["ap"], "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"], "f1": m["f1"], "num_nodes": m["num_nodes"], "num_pos": m["num_pos"], "num_neg": m["num_neg"]})
    write_csv(flat, OUT_ROOT / "all_gnn_detection_summaries.csv", ["dataset_name", "seed", "split", "auc", "ap", "accuracy", "precision", "recall", "f1", "num_nodes", "num_pos", "num_neg"])
    print("=" * 80)
    print("All KG-RGCN risk detection finished.")
    print(f"summary json: {OUT_ROOT / 'all_gnn_detection_summaries.json'}")
    print(f"summary csv:  {OUT_ROOT / 'all_gnn_detection_summaries.csv'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
