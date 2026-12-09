#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export per-seed text-only MLP risk scores for the same-protocol comparison."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[4]
GN = PROJECT / "gnn" / "unified_sparse_rgcn"
RATES = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
SEEDS = [42, 43, 44]


class TextMLPRisk(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, dropout=0.20):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    def forward(self, x):
        h = torch.relu(self.norm1(self.fc1(x)))
        h = torch.dropout(h, p=self.dropout, train=self.training)
        h = torch.relu(self.norm2(self.fc2(h)))
        h = torch.dropout(h, p=self.dropout, train=self.training)
        return self.out(h).squeeze(-1)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--rates", nargs="*", default=RATES)
    parser.add_argument("--suffix", default="")
    parser.add_argument("--data-root", default=str(GN / "processed"))
    parser.add_argument("--checkpoint-root", default=str(GN / "outputs"))
    args = parser.parse_args()
    device = args.device
    data_root = Path(args.data_root)
    checkpoint_root = Path(args.checkpoint_root)

    for rate in args.rates:
        d = data_root / (rate + args.suffix)
        x_np = np.load(d / "node_features.npy").astype(np.float32)
        labels = np.load(d / "node_labels.npy")
        chunk_mask = np.load(d / "chunk_mask.npy")
        chunk_indices = np.where(chunk_mask)[0]
        chunk_ids = json.loads((d / "chunk_ids.json").read_text(encoding="utf-8"))
        x_chunk = x_np[chunk_indices, :384]
        in_dim = x_chunk.shape[1]
        print(f"{rate}: chunks={len(chunk_indices)} in_dim={in_dim}")
        for seed in SEEDS:
            ckpt_path = checkpoint_root / (rate + args.suffix) / "mlp_textonly" / "models" / f"mlp_seed_{seed}.pt"
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            model = TextMLPRisk(in_dim, args.hidden_dim, args.dropout).to(device)
            model.load_state_dict(ckpt["model_state_dict"])
            model.eval()
            with torch.no_grad():
                probs = torch.sigmoid(model(torch.tensor(x_chunk, device=device))).cpu().numpy()
            stage = ROOT / f"retrieval_risk_root_mlp_seed{seed}" / rate
            stage.mkdir(parents=True, exist_ok=True)
            with (stage / "risk_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["dataset_name", "chunk_id", "risk_score", "label"])
                for cid, p, ni in zip(chunk_ids, probs, chunk_indices):
                    w.writerow([rate, cid, f"{float(p):.9f}", int(labels[ni])])
            print(f"  seed {seed}: clean mean={probs[labels[chunk_indices]==0].mean():.4f} "
                  f"poison mean={probs[labels[chunk_indices]==1].mean():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
