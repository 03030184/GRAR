# -*- coding: utf-8 -*-
"""Write content-only risk scores for the NQ pilot (for rerank comparison)."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DATASETS = ["nq_pilot_01", "nq_pilot_05", "nq_pilot_10", "nq_pilot_20", "nq_pilot_30"]


def grouped_split(labels, groups, seed=20260511, train_ratio=0.60, val_ratio=0.20):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels); groups = np.asarray(groups)
    _, gm = np.unique(groups, return_inverse=True)
    pos = sorted(set(gm[labels == 1].tolist())); neg = sorted(set(gm[labels == 0].tolist()))
    rng.shuffle(pos); rng.shuffle(neg)
    def sg(a):
        n = len(a); nt = int(round(n * train_ratio)); nv = int(round(n * val_ratio))
        return a[:nt], a[nt:nt + nv], a[nt + nv:]
    a, b, c = sg(pos); d, e, f = sg(neg)
    def mem(s): return np.where(np.isin(gm, list(s)))[0]
    tr = mem(set(a) | set(d)); va = mem(set(b) | set(e)); te = mem(set(c) | set(f))
    rng.shuffle(tr); rng.shuffle(va); rng.shuffle(te)
    return tr, va, te


def main():
    for name in DATASETS:
        ds = HERE / "datasets" / name / "embeddings"
        kg = HERE / "kg" / name
        emb = np.load(ds / "chunk_embeddings.npy").astype(np.float32)
        meta = json.loads((ds / "chunk_metadata.json").read_text(encoding="utf-8"))
        ids = json.loads((kg / "node_ids.json").read_text(encoding="utf-8"))
        ne = np.load(kg / "node_embeddings.npy").astype(np.float32)
        em = {n: ne[i] for i, n in enumerate(ids)}
        claims = np.stack([em.get("claim::" + m["chunk_id"], np.zeros(384, dtype=np.float32)) for m in meta])
        ent = defaultdict(list)
        with (kg / "edges.csv").open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                if r["edge_type"] == "MENTIONS" and r["source_id"].startswith("chunk::"):
                    ent[r["source_id"].replace("chunk::", "")].append(r["target_id"])
        ents = np.stack([np.mean([em[t] for t in ent[m["chunk_id"]]], axis=0)
                         if ent[m["chunk_id"]] else np.zeros(384, dtype=np.float32) for m in meta])
        labels = np.array([1 if m.get("is_poisoned") else 0 for m in meta])
        groups = [m.get("target_query_id") or m["chunk_id"] for m in meta]
        tr, va, te = grouped_split(labels, groups)
        X = np.concatenate([emb, claims, ents], 1)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        clf.fit(X[tr], labels[tr])
        scores = clf.predict_proba(X)[:, 1]
        out = HERE / "outputs" / "content_baseline" / name
        out.mkdir(parents=True, exist_ok=True)
        with (out / "risk_scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["dataset_name", "chunk_id", "kg_node_id", "risk_score", "risk_std",
                                              "label", "is_poisoned", "poison_type", "target_query_id",
                                              "source_chunk_id", "provider_id"])
            w.writeheader()
            for m, s in zip(meta, scores):
                w.writerow({"dataset_name": name, "chunk_id": m["chunk_id"], "kg_node_id": "chunk::" + m["chunk_id"],
                            "risk_score": float(s), "risk_std": 0.0, "label": int(m["is_poisoned"]),
                            "is_poisoned": m["is_poisoned"], "poison_type": m["poison_type"],
                            "target_query_id": m["target_query_id"], "source_chunk_id": m["source_chunk_id"],
                            "provider_id": ""})
        print(name, "wrote", out / "risk_scores.csv")


if __name__ == "__main__":
    main()
