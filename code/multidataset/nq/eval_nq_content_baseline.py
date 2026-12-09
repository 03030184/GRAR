# -*- coding: utf-8 -*-
"""Content-only baseline on the NQ GRAR pilot using the exact R-GCN split."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
DS = HERE / "datasets" / "nq_pilot_05" / "embeddings"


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
    emb = np.load(DS / "chunk_embeddings.npy").astype(np.float32)
    meta = json.loads((DS / "chunk_metadata.json").read_text(encoding="utf-8"))
    labels = np.array([1 if m.get("is_poisoned") else 0 for m in meta])
    groups = [m.get("target_query_id") or m["chunk_id"] for m in meta]
    tr, va, te = grouped_split(labels, groups)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    clf.fit(emb[tr], labels[tr])
    p = clf.predict_proba(emb[te])[:, 1]
    out = {"method": "chunk_embedding_logistic", "test_ap": float(average_precision_score(labels[te], p)),
           "test_auc": float(roc_auc_score(labels[te], p)), "train": len(tr), "val": len(va), "test": len(te),
           "test_pos": int(labels[te].sum())}
    (HERE / "NQ_CONTENT_BASELINE.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
