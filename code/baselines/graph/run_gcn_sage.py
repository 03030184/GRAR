#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Simple homogeneous GCN and GraphSAGE baselines on the Cranfield chunk graph.

The graph is the chunk-level CO_RETRIEVED_WITH relation from the qrels-free
processed graph (9134 edges at 20%). Features are the frozen 384-d MiniLM
embeddings. Same query-grouped split, labels, hidden size, and early stopping as
the text-only MLP / R-GCN comparisons.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
PROC = ROOT / "revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/experiments/cranfield_no_qrels_ablation_v1/processed"
OUT = HERE / "gcn_sage_results.json"
SEEDS = [42, 43, 44]


class GCN(nn.Module):
    def __init__(self, in_dim=384, hidden=128, dropout=0.2):
        super().__init__()
        self.w1 = nn.Linear(in_dim, hidden)
        self.w2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, a):
        h = F.relu(a @ self.w1(x))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = a @ self.w2(h)
        return self.out(h).squeeze(-1)


class GraphSAGE(nn.Module):
    def __init__(self, in_dim=384, hidden=128, dropout=0.2):
        super().__init__()
        self.w1 = nn.Linear(2 * in_dim, hidden)
        self.w2 = nn.Linear(2 * hidden, hidden)
        self.out = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, a_mean):
        h = F.relu(self.w1(torch.cat([x, a_mean @ x], dim=1)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.w2(torch.cat([h, a_mean @ h], dim=1)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.out(h).squeeze(-1)


def normalize(a):
    a = a + sp.eye(a.shape[0], format="csr") * 1.0
    deg = np.asarray(a.sum(axis=1)).ravel()
    dinv = 1.0 / np.sqrt(np.maximum(deg, 1e-12))
    d = sp.diags(dinv)
    return (d @ a @ d).tocsr()


def row_mean(a):
    deg = np.asarray(a.sum(axis=1)).ravel()
    dinv = 1.0 / np.maximum(deg, 1e-12)
    return (sp.diags(dinv) @ a).tocsr()


def load(rate):
    p = PROC / f"poison_rate_{rate}_noqrels"
    x = np.load(p / "node_features.npy").astype(np.float32)
    y = np.load(p / "node_labels.npy").astype(int)
    cm = np.load(p / "chunk_mask.npy").astype(bool)
    tr = np.load(p / "train_mask.npy").astype(bool)
    va = np.load(p / "val_mask.npy").astype(bool)
    te = np.load(p / "test_mask.npy").astype(bool)
    ci = np.where(cm)[0]
    # Chunk-chunk co-retrieval graph.
    a = sp.load_npz(p / "adj_004.npz").tocsr() + sp.load_npz(p / "adj_005.npz").tocsr()
    a = a[ci][:, ci]
    a = ((a + a.T) > 0).astype(np.float32)
    a_norm = normalize(a).astype(np.float32)
    a_mean = row_mean(a).astype(np.float32)
    return x[ci][:, :384], y[ci], ci, tr[ci], va[ci], te[ci], a_norm, a_mean


def train(model, x, y, tr, va, te, a_norm, a_mean, seed, device, kind):
    torch.manual_seed(seed); np.random.seed(seed)
    m = model.to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.tensor(x); yt = torch.tensor(y, dtype=torch.float32)
    at = torch.tensor(a_norm.toarray(), dtype=torch.float32).to(device) if kind == "gcn" else None
    am = torch.tensor(a_mean.toarray(), dtype=torch.float32).to(device) if kind == "sage" else None
    tr_t = torch.tensor(tr); va_t = torch.tensor(va); te_t = torch.tensor(te)
    pos = float((y[tr] == 1).sum()); neg = float((y[tr] == 0).sum())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(1.0, pos)], device=device))
    best, best_state, bad = 1e9, None, 0
    for epoch in range(80):
        m.train(); opt.zero_grad()
        logits = m(xt.to(device), at if kind == "gcn" else am)
        loss = lossf(logits[tr_t.to(device)], yt[tr_t].to(device))
        loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = lossf(m(xt.to(device), at if kind == "gcn" else am)[va_t.to(device)], yt[va_t].to(device)).item()
        if vl < best:
            best, best_state, bad = vl, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 12:
                break
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(xt.to(device), at if kind == "gcn" else am)).cpu().numpy()
    pred = (p[te] >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y[te], pred, average="binary", zero_division=0)
    return {"ap": round(float(average_precision_score(y[te], p[te])), 4),
            "auc": round(float(roc_auc_score(y[te], p[te])), 4),
            "precision": round(float(pr), 4), "recall": round(float(rc), 4), "f1": round(float(f1), 4)}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = []
    for rate in ["10", "20", "30"]:
        x, y, ci, tr, va, te, a_norm, a_mean = load(rate)
        print(f"rate {rate}: nodes {len(ci)}, edges {int((a_norm > 0).sum() - len(ci))}", flush=True)
        row = {"rate": rate, "num_nodes": int(len(ci))}
        for kind, model in [("gcn", GCN()), ("sage", GraphSAGE())]:
            ms = [train(model, x, y, tr, va, te, a_norm, a_mean, s, device, kind) for s in SEEDS]
            row[kind] = {k: round(float(np.mean([m[k] for m in ms])), 4) for k in ms[0]}
            print(rate, kind, row[kind], flush=True)
        out.append(row)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
