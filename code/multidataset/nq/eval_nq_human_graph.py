# -*- coding: utf-8 -*-
"""Graph/conflict-edge zero-shot evaluation on the 20 human-written NQ passages.

Builds a 3-node-type R-GCN over the NQ human-augmented KG, trains on non-human
cases only (edges incident to human cases masked during training), and tests on
the 20 human poison chunks vs clean chunks.
"""
from __future__ import annotations

import csv, json, random
from collections import defaultdict
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
NAME = "nq_pilot_10_human"
KG = HERE / "kg" / NAME
DS = HERE / "datasets" / NAME / "embeddings"
OUT = HERE / "outputs" / "human_graph_results.json"
SEEDS = [42, 43, 44]


class RGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, nrel, dropout):
        super().__init__()
        self.w = nn.ModuleList([nn.Linear(in_dim, out_dim, bias=False) for _ in range(nrel)])
        self.self_w = nn.Linear(in_dim, out_dim, bias=False)
        self.dropout = dropout

    def forward(self, x, adjs):
        out = self.self_w(x)
        for a, w in zip(adjs, self.w):
            out = out + a @ w(x)
        out = out / (len(adjs) + 1)
        return F.relu(out)


class RGCN(nn.Module):
    def __init__(self, in_dim, hidden=128, nrel=4, dropout=0.2):
        super().__init__()
        self.l1 = RGCNLayer(in_dim, hidden, nrel, dropout)
        self.l2 = RGCNLayer(hidden, hidden, nrel, dropout)
        self.out = nn.Linear(hidden, 1)
        self.dropout = dropout

    def forward(self, x, adjs):
        h = self.l1(x, adjs)
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = self.l2(h, adjs)
        return self.out(h).squeeze(-1)


def norm(a):
    a = a + sp.eye(a.shape[0], format="csr")
    d = np.asarray(a.sum(1)).ravel()
    di = sp.diags(1.0 / np.sqrt(np.maximum(d, 1e-12)))
    return (di @ a @ di).tocsr()


def main():
    ids = json.load(open(KG / "node_ids.json", encoding="utf-8"))
    idx = {n: i for i, n in enumerate(ids)}
    emb = np.load(KG / "node_embeddings.npy").astype(np.float32)
    n = len(ids)
    type_names = []
    for x in ids:
        if x.startswith("chunk::"): type_names.append("Chunk")
        elif x.startswith("claim::"): type_names.append("Claim")
        else: type_names.append("Entity")
    types = ["Chunk", "Claim", "Entity"]
    onehot = np.zeros((n, 3), dtype=np.float32)
    for i, t in enumerate(type_names): onehot[i, types.index(t)] = 1.0
    X = np.concatenate([emb, onehot], axis=1)

    # Chunk metadata and labels.
    meta = json.loads((DS / "chunk_metadata.json").read_text(encoding="utf-8"))
    human_qids = {r["qid"] for r in (json.loads(l) for l in (HERE / "nq_human_poison.jsonl").open(encoding="utf-8"))}
    chunk_nodes = np.array([idx["chunk::" + m["chunk_id"]] for m in meta])
    y = np.array([1 if m.get("is_poisoned") else 0 for m in meta])
    qid = np.array([m.get("target_query_id") or "" for m in meta])

    # Relation adjacency (4 types), symmetric.
    rel_names = []
    rel_mats = defaultdict(lambda: sp.lil_matrix((n, n), dtype=np.float32))
    with (KG / "edges.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            s, t = idx.get(r["source_id"]), idx.get(r["target_id"])
            if s is None or t is None: continue
            typ = r["edge_type"]
            if typ not in rel_names: rel_names.append(typ)
            rel_mats[typ][s, t] = 1.0
            rel_mats[typ][t, s] = 1.0
    adjs = [norm(rel_mats[r].tocsr()) for r in rel_names]
    print("nodes", n, "relations", rel_names, "human qids", len(human_qids), flush=True)

    # Non-human train/val split by query group.
    nonhuman = np.array([q not in human_qids for q in qid])
    groups = sorted(set(qid[nonhuman]))
    random.Random(20260511).shuffle(groups)
    ntr = int(0.8 * len(groups)); train_q = set(groups[:ntr]); val_q = set(groups[ntr:])
    tr = np.array([i for i, q in enumerate(qid) if q in train_q])
    va = np.array([i for i, q in enumerate(qid) if q in val_q])
    human_pos = np.array([i for i, q in enumerate(qid) if q in human_qids and y[i] == 1])
    clean_all = np.array([i for i in range(len(meta)) if y[i] == 0])
    print("train/val chunks", len(tr), len(va), "human pos", len(human_pos), "clean", len(clean_all), flush=True)

    # Mask edges incident to human nodes during training.
    human_node = np.zeros(n, dtype=bool)
    for i, q in enumerate(qid):
        if q in human_qids:
            human_node[int(chunk_nodes[i])] = True
    train_adjs = []
    for a in adjs:
        coo = a.tocoo()
        keep = ~(human_node[coo.row] | human_node[coo.col])
        train_adjs.append(sp.coo_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=a.shape).tocsr())

    def sparse_tensor(a, dev):
        c = a.tocoo()
        return torch.sparse_coo_tensor(torch.tensor(np.stack([c.row, c.col])), torch.tensor(c.data, dtype=torch.float32),
                                       torch.Size(a.shape)).coalesce().to(dev)

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    fold = []
    for seed in SEEDS:
        torch.manual_seed(seed); np.random.seed(seed)
        m = RGCN(X.shape[1], 128, len(rel_names)).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
        xt = torch.tensor(X).to(dev); yt = torch.tensor(y, dtype=torch.float32).to(dev)
        tr_t = torch.tensor(chunk_nodes[tr]).to(dev); va_t = torch.tensor(chunk_nodes[va]).to(dev)
        tr_adj = [sparse_tensor(a, dev) for a in train_adjs]
        full_adj = [sparse_tensor(a, dev) for a in adjs]
        pos = float(y[tr].sum()); neg = float(len(tr) - pos)
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(1, pos)], device=dev))
        best, state, bad = 1e9, None, 0
        for ep in range(80):
            m.train(); opt.zero_grad()
            loss = lossf(m(xt, tr_adj)[tr_t], yt[torch.tensor(tr).to(dev)])
            loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                vl = lossf(m(xt, tr_adj)[va_t], yt[torch.tensor(va).to(dev)]).item()
            if vl < best:
                best, state, bad = vl, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 12: break
        m.load_state_dict(state); m.eval()
        with torch.no_grad():
            p = torch.sigmoid(m(xt, full_adj)).cpu().numpy()
        hp = p[chunk_nodes[human_pos]]
        cp = p[chunk_nodes[clean_all]]
        yy = np.concatenate([np.ones(len(hp)), np.zeros(len(cp))])
        ss = np.concatenate([hp, cp])
        ap = average_precision_score(yy, ss); auc = roc_auc_score(yy, ss)
        fold.append({"seed": seed, "human_ap": round(float(ap), 4), "human_auc": round(float(auc), 4),
                     "above_05": int((hp >= 0.5).sum())})
        print(fold[-1], flush=True)
    out = {"dataset": NAME, "num_human_pos": len(human_pos), "num_clean": len(clean_all),
           "relations": rel_names, "folds": fold,
           "mean_ap": round(float(np.mean([f["human_ap"] for f in fold])), 4),
           "mean_auc": round(float(np.mean([f["human_auc"] for f in fold])), 4)}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
