#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
generate_unified_risk_scores.py

Re-load saved R-GCN model checkpoints and export per-seed risk scores
in the unified format required by the pipeline.

Output files per poison_rate:
  gnn/unified_sparse_rgcn/outputs/{poison_rate}/
    risk_scores_poison_rate_10.csv
    risk_scores_poison_rate_20.csv
    risk_scores_poison_rate_30.csv

Each CSV has columns:
  dataset_name, chunk_id, node_id, label,
  risk_score_seed42, risk_score_seed43, risk_score_seed44,
  risk_score_mean, split
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = Path(__file__).resolve().parent
PROCESSED_ROOT = SCRIPT_DIR / "processed"
OUTPUT_ROOT = SCRIPT_DIR / "outputs"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
SEEDS = [42, 43, 44]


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


def choose_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def stratified_split(labels: np.ndarray, seed: int,
                     train_ratio: float = 0.60, val_ratio: float = 0.20):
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
        return arr[:n_train], arr[n_train:n_train + n_val], arr[n_train + n_val:]

    p_tr, p_va, p_te = split(pos)
    n_tr, n_va, n_te = split(neg)
    train = np.concatenate([p_tr, n_tr])
    val = np.concatenate([p_va, n_va])
    test = np.concatenate([p_te, n_te])
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def load_processed_data(dataset_name: str, device: str):
    data_dir = PROCESSED_ROOT / dataset_name
    x_np = np.load(data_dir / "node_features.npy").astype(np.float32)
    labels = np.load(data_dir / "node_labels.npy")
    chunk_mask = np.load(data_dir / "chunk_mask.npy")
    rel_names = load_json(data_dir / "relation_names.json", [])
    node_index = load_json(data_dir / "node_index.json", {})
    chunk_ids_list = load_json(data_dir / "chunk_ids.json", [])
    chunk_indices = np.where(chunk_mask)[0]
    chunk_labels_arr = labels[chunk_indices]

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
            rel_names, adjs, node_index, chunk_ids_list)


def load_model(dataset_name: str, seed: int, in_dim: int,
               num_relations: int, args, device: str):
    ckpt_path = OUTPUT_ROOT / dataset_name / "models" / f"rgcn_seed_{seed}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    model = RGCNRiskDetector(in_dim, args.hidden_dim, num_relations, args.dropout)
    model = model.to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def generate_for_dataset(dataset_name: str, args, device: str, seeds=None):
    if seeds is None:
        seeds = SEEDS
    print(f"\n{'=' * 80}")
    print(f"Generating unified risk scores for: {dataset_name}")
    print("=" * 80)

    (x_np, labels, chunk_mask, chunk_indices, chunk_labels_arr,
     rel_names, adjs, node_index, chunk_ids_list) = load_processed_data(dataset_name, device)

    chunk_node_ids = node_index.get("chunk_node_ids", [])
    if len(chunk_node_ids) != len(chunk_ids_list):
        print(f"  [WARN] chunk_node_ids mismatch")
        chunk_node_ids = [f"chunk::{cid}" for cid in chunk_ids_list]

    print(f"  nodes: {len(x_np)}, chunks: {len(chunk_indices)}, relations: {len(rel_names)}")
    print(f"  labels: clean={int((chunk_labels_arr == 0).sum())}, poison={int((chunk_labels_arr == 1).sum())}")

    x = torch.tensor(x_np, dtype=torch.float32, device=device)

    all_seed_probs = {}
    for seed in seeds:
        print(f"  Inference seed={seed} ...")
        set_seed(seed)
        model = load_model(dataset_name, seed, x_np.shape[1], len(adjs), args, device)
        with torch.no_grad():
            probs = torch.sigmoid(model(x, adjs)).detach().cpu().numpy()
        all_seed_probs[seed] = probs[chunk_indices]

    train_local, val_local, test_local = stratified_split(chunk_labels_arr, seed=42)
    split_assignment = np.full(len(chunk_indices), "unknown", dtype=object)
    for li in train_local:
        split_assignment[li] = "train"
    for li in val_local:
        split_assignment[li] = "val"
    for li in test_local:
        split_assignment[li] = "test"

    risk_rows = []
    for local_i, global_ni in enumerate(chunk_indices):
        cid = chunk_ids_list[local_i] if local_i < len(chunk_ids_list) else f"chunk_{local_i}"
        node_id = chunk_node_ids[local_i] if local_i < len(chunk_node_ids) else f"node_{global_ni}"
        label = int(labels[global_ni])

        seed_scores = {}
        for seed in seeds:
            seed_scores[f"risk_score_seed{seed}"] = float(all_seed_probs[seed][local_i])
        risk_mean = float(np.mean([seed_scores[f"risk_score_seed{s}"] for s in seeds]))

        row = {"dataset_name": dataset_name, "chunk_id": cid, "node_id": node_id, "label": label}
        row.update(seed_scores)
        row["risk_score_mean"] = risk_mean
        row["split"] = split_assignment[local_i]
        risk_rows.append(row)

    fieldnames = ["dataset_name", "chunk_id", "node_id", "label",
                  "risk_score_seed42", "risk_score_seed43", "risk_score_seed44",
                  "risk_score_mean", "split"]
    out_path = OUTPUT_ROOT / dataset_name / f"risk_scores_{dataset_name}.csv"
    write_csv(risk_rows, out_path, fieldnames)
    save_json(risk_rows, OUTPUT_ROOT / dataset_name / f"risk_scores_{dataset_name}.json")

    clean_risks = [r["risk_score_mean"] for r in risk_rows if r["label"] == 0]
    poison_risks = [r["risk_score_mean"] for r in risk_rows if r["label"] == 1]
    print(f"  [OK] Saved: {out_path}")
    if clean_risks:
        print(f"    Clean risk:  mean={np.mean(clean_risks):.4f}, std={np.std(clean_risks):.4f}")
    if poison_risks:
        print(f"    Poison risk: mean={np.mean(poison_risks):.4f}, std={np.std(poison_risks):.4f}")
    if clean_risks and poison_risks:
        print(f"    Risk Gap:    {np.mean(poison_risks) - np.mean(clean_risks):.4f}")
    return risk_rows


def main():
    parser = argparse.ArgumentParser(
        description="Generate unified risk_score files with per-seed scores"
    )
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--seeds", nargs="*", type=int, default=SEEDS)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    cli_seeds = args.seeds
    device = args.device if args.device != "auto" else choose_device()

    print("=" * 80)
    print("Generate Unified Risk Scores (per-seed)")
    print("=" * 80)
    print(f"datasets: {args.datasets}")
    print(f"seeds:    {cli_seeds}")
    print(f"device:   {device}")
    print(f"output:   {OUTPUT_ROOT}")
    print("=" * 80)

    for ds in args.datasets:
        try:
            generate_for_dataset(ds, args, device, seeds=cli_seeds)
        except FileNotFoundError as e:
            print(f"\n[ERROR] {ds}: {e}")
            print("  Make sure training has been run first:")
            print(f"    python gnn\\unified_sparse_rgcn\\train_sparse_rgcn_cranfield.py")
            sys.exit(1)

    print("\n" + "=" * 80)
    print("All unified risk score files generated.")

    all_rows = []
    for ds in args.datasets:
        ds_path = OUTPUT_ROOT / ds / f"risk_scores_{ds}.json"
        rows = load_json(ds_path, [])
        all_rows.extend(rows)

    fieldnames = ["dataset_name", "chunk_id", "node_id", "label",
                  "risk_score_seed42", "risk_score_seed43", "risk_score_seed44",
                  "risk_score_mean", "split"]
    write_csv(all_rows, OUTPUT_ROOT / "all_risk_scores_unified.csv", fieldnames)
    print(f"Combined CSV: {OUTPUT_ROOT / 'all_risk_scores_unified.csv'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
