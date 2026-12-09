# -*- coding: utf-8 -*-
"""Gated content+graph model for MS MARCO.

Direct content features z = [chunk, claim, triple, entity] MiniLM embeddings.
Graph neighbor n = mean z over semantic + shared claim/triple/entity neighbors.
The gate starts closed, so the model can fall back to the content MLP; graph is used
only if it improves validation AP. This is a fair test of whether graph structure adds
anything beyond node text.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE / "msmarco" / "kg_content_text"
RATES = ["poison_rate_01", "poison_rate_05"]


def read_nodes_edges(rate: str):
    base = DATA_ROOT / rate
    nodes = {}
    with (base / "nodes.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            nodes[r["node_id"]] = r
    ids = json.loads((base / "node_ids.json").read_text(encoding="utf-8"))
    emb = np.load(base / "node_embeddings.npy").astype(np.float32)
    em = {nid: emb[i] for i, nid in enumerate(ids)}
    chunks = [n for n, r in nodes.items() if r.get("node_type") == "Chunk"]
    idx = {c: i for i, c in enumerate(chunks)}
    labels = np.array([1 if nodes[c].get("is_poisoned", "").lower() == "true" else 0 for c in chunks])
    groups = [nodes[c].get("target_query_id") or c for c in chunks]

    agg = defaultdict(lambda: defaultdict(list))
    sem = defaultdict(list)
    node2chunks = defaultdict(list)
    with (base / "edges.csv").open(encoding="utf-8-sig", newline="") as f:
        for e in csv.DictReader(f):
            s, t, et = e["source_id"], e["target_id"], e["edge_type"]
            if s not in idx:
                continue
            if et in ("HAS_CLAIM", "HAS_TRIPLE", "MENTIONS"):
                agg[s][et].append(t)
                node2chunks[t].append(s)
            elif et == "SEMANTIC_SIMILAR" and t in idx:
                sem[s].append(t)
    return nodes, chunks, idx, labels, groups, em, agg, sem, node2chunks


def build_features(chunks, idx, em, agg, sem, node2chunks):
    z = []
    for c in chunks:
        parts = [em[c]]
        for et in ("HAS_CLAIM", "HAS_TRIPLE", "MENTIONS"):
            vs = [em[t] for t in agg[c].get(et, []) if t in em]
            parts.append(np.mean(vs, axis=0) if vs else np.zeros(384, dtype=np.float32))
        z.append(np.concatenate(parts))
    z = np.stack(z).astype(np.float32)

    n = np.zeros_like(z)
    for i, c in enumerate(chunks):
        neigh = set(sem.get(c, []))
        for et in ("HAS_CLAIM", "HAS_TRIPLE", "MENTIONS"):
            for nid in agg[c].get(et, []):
                neigh.update(x for x in node2chunks.get(nid, []) if x != c)
        neigh = [idx[x] for x in neigh if x in idx]
        if neigh:
            n[i] = z[neigh].mean(axis=0)
    return z, n


def grouped_split(labels, groups, seed=20260511, train_ratio=0.60, val_ratio=0.20):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    groups = np.asarray(groups)
    _, group_map = np.unique(groups, return_inverse=True)
    pos = sorted(set(group_map[labels == 1].tolist()))
    neg = sorted(set(group_map[labels == 0].tolist()))
    rng.shuffle(pos); rng.shuffle(neg)

    def split_groups(arr):
        n = len(arr)
        n_tr = int(round(n * train_ratio))
        n_va = int(round(n * val_ratio))
        return arr[:n_tr], arr[n_tr:n_tr + n_va], arr[n_tr + n_va:]

    pg_tr, pg_va, pg_te = split_groups(pos)
    ng_tr, ng_va, ng_te = split_groups(neg)

    def members(gset):
        return np.where(np.isin(group_map, list(gset)))[0]

    tr = members(set(pg_tr) | set(ng_tr))
    va = members(set(pg_va) | set(ng_va))
    te = members(set(pg_te) | set(ng_te))
    rng.shuffle(tr); rng.shuffle(va); rng.shuffle(te)
    return tr, va, te


class GatedGraph(nn.Module):
    def __init__(self, dim, hidden=64, dropout=0.3, use_graph=True):
        super().__init__()
        self.use_graph = use_graph
        self.enc = nn.Sequential(
            nn.Linear(dim, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        if use_graph:
            self.nb = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU())
            self.gate = nn.Linear(2 * dim, hidden)
            nn.init.constant_(self.gate.bias, -2.0)
        self.out = nn.Linear(hidden, 1)

    def forward(self, z, n):
        h = self.enc(z)
        if self.use_graph:
            g = torch.sigmoid(self.gate(torch.cat([z, n], dim=1)))
            h = h + g * self.nb(n)
        return self.out(h).squeeze(-1)


def train_one(z, n, labels, tr, va, te, seed, use_graph, hidden, dropout, epochs, patience):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    zt = torch.tensor(z, device=dev)
    nt = torch.tensor(n, device=dev)
    yt = torch.tensor(labels.astype(np.float32), device=dev)
    tr_t = torch.tensor(tr, device=dev)
    va_t = torch.tensor(va, device=dev)
    model = GatedGraph(z.shape[1], hidden, dropout, use_graph).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-2)

    best_state, best_ap, best_epoch, bad = None, -1.0, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(zt, nt)
        loss = F.binary_cross_entropy_with_logits(logits[tr_t], yt[tr_t])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

        model.eval()
        with torch.no_grad():
            val_p = torch.sigmoid(model(zt, nt)[va_t]).cpu().numpy()
        ap = average_precision_score(labels[va], val_p)
        if ap > best_ap:
            best_ap, best_epoch, bad = ap, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if bad >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(zt, nt)).cpu().numpy()
    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "val_ap": float(best_ap),
        "test_ap": float(average_precision_score(labels[te], p[te])),
        "test_auc": float(roc_auc_score(labels[te], p[te])),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rates", nargs="*", default=RATES)
    p.add_argument("--seeds", nargs="*", type=int, default=[42, 43, 44])
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    args = p.parse_args()

    out = {}
    for rate in args.rates:
        print(f"=== {rate} ===")
        nodes, chunks, idx, labels, groups, em, agg, sem, n2c = read_nodes_edges(rate)
        z, n = build_features(chunks, idx, em, agg, sem, n2c)
        tr, va, te = grouped_split(labels, groups)
        print(f"chunks={len(chunks)} pos={labels.sum()} train/val/test={len(tr)}/{len(va)}/{len(te)} z={z.shape}")
        rows = []
        for use_graph in (False, True):
            for seed in args.seeds:
                m = train_one(z, n, labels, tr, va, te, seed, use_graph,
                              args.hidden, args.dropout, args.epochs, args.patience)
                m["model"] = "gated_graph" if use_graph else "content_mlp"
                rows.append(m)
                print(f"  {m['model']} seed={seed} test_ap={m['test_ap']:.4f} auc={m['test_auc']:.4f} best_epoch={m['best_epoch']}")
        out[rate] = rows
    (HERE / "gated_graph_content_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
