#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export per-seed risk scores from the no-qrels checkpoints.

Writes:
  outputs/{rate}_noqrels/risk_scores_seed{seed}.csv
  retrieval_risk_root_seed{seed}/{rate}/risk_scores.csv   (staging for the retriever)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
RATES = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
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


def load_processed(rate: str, device: str):
    d = ROOT / "processed" / (rate + "_noqrels")
    x = np.load(d / "node_features.npy").astype(np.float32)
    labels = np.load(d / "node_labels.npy")
    chunk_mask = np.load(d / "chunk_mask.npy")
    rel_names = json.loads((d / "relation_names.json").read_text(encoding="utf-8"))
    chunk_ids = json.loads((d / "chunk_ids.json").read_text(encoding="utf-8"))
    chunk_indices = np.where(chunk_mask)[0]
    adjs = []
    for i in range(len(rel_names)):
        csr = sp.load_npz(d / f"adj_{i:03d}.npz").tocoo()
        idx = torch.tensor(np.stack([csr.row, csr.col], axis=0), dtype=torch.long, device=device)
        val = torch.tensor(csr.data, dtype=torch.float32, device=device)
        adjs.append(torch.sparse_coo_tensor(idx, val, torch.Size(csr.shape), device=device).coalesce())
    return x, labels, chunk_mask, chunk_indices, chunk_ids, rel_names, adjs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--rates", nargs="*", default=RATES)
    parser.add_argument("--checkpoint-root", default=str(ROOT / "outputs"))
    parser.add_argument("--out-root", default=str(ROOT / "outputs"))
    args = parser.parse_args()
    device = args.device
    checkpoint_root = Path(args.checkpoint_root)
    out_root = Path(args.out_root)

    for rate in args.rates:
        x_np, labels, chunk_mask, chunk_indices, chunk_ids, rel_names, adjs = load_processed(rate, device)
        x = torch.tensor(x_np, dtype=torch.float32, device=device)
        print(f"{rate}: nodes={len(x_np)} chunks={len(chunk_indices)} relations={len(rel_names)}")
        for seed in SEEDS:
            ckpt_path = checkpoint_root / (rate + "_noqrels") / "models" / f"rgcn_seed_{seed}.pt"
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model = RGCNRiskDetector(x_np.shape[1], args.hidden_dim, len(adjs), args.dropout).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            with torch.no_grad():
                probs = torch.sigmoid(model(x, adjs)).detach().cpu().numpy()
            chunk_probs = probs[chunk_indices]
            out = out_root / (rate + "_noqrels") / f"risk_scores_seed{seed}.csv"
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["dataset_name", "chunk_id", "risk_score", "label"])
                for cid, p, ni in zip(chunk_ids, chunk_probs, chunk_indices):
                    w.writerow([rate, cid, f"{float(p):.9f}", int(labels[ni])])
            stage = ROOT / f"retrieval_risk_root_seed{seed}" / rate
            stage.mkdir(parents=True, exist_ok=True)
            with (stage / "risk_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["dataset_name", "chunk_id", "risk_score", "label"])
                for cid, p, ni in zip(chunk_ids, chunk_probs, chunk_indices):
                    w.writerow([rate, cid, f"{float(p):.9f}", int(labels[ni])])
            print(f"  seed {seed}: clean mean={chunk_probs[np.asarray([labels[i] for i in chunk_indices])==0].mean():.4f} "
                  f"poison mean={chunk_probs[np.asarray([labels[i] for i in chunk_indices])==1].mean():.4f} -> {out.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
