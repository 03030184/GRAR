# -*- coding: utf-8 -*-
"""Query-level paired bootstrap for NQ GRAR graph vs strongest content baseline."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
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


def load(name):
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
    return emb, claims, ents, labels, groups, meta


def main():
    out = {}
    for name in DATASETS:
        emb, claims, ents, labels, groups, meta = load(name)
        tr, va, te = grouped_split(labels, groups)
        X = np.concatenate([emb, claims, ents], 1)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        clf.fit(X[tr], labels[tr])
        cscore = clf.predict_proba(X[te])[:, 1]
        risk = {}
        with (HERE / "outputs" / "rgcn" / name / "risk_scores.csv").open(encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                risk[r["chunk_id"]] = float(r["risk_score"])
        gscore = np.array([risk[meta[i]["chunk_id"]] for i in te])
        y = labels[te]
        gq = np.array([groups[i] for i in te])
        base_ap = average_precision_score(y, cscore)
        graph_ap = average_precision_score(y, gscore)
        diff = graph_ap - base_ap

        qidx = defaultdict(list)
        for k, q in enumerate(gq):
            qidx[q].append(k)
        qkeys = list(qidx)
        rng = np.random.default_rng(20261202)
        diffs = []
        for _ in range(2000):
            pick = rng.choice(len(qkeys), size=len(qkeys), replace=True)
            idx = np.concatenate([qidx[qkeys[p]] for p in pick])
            yy = y[idx]
            if yy.sum() == 0 or yy.sum() == len(yy):
                continue
            diffs.append(average_precision_score(yy, gscore[idx]) - average_precision_score(yy, cscore[idx]))
        diffs = np.array(diffs)
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        p = float((np.sum(diffs <= 0) + 1) / (len(diffs) + 1))
        out[name] = {"test_pos": int(y.sum()), "content_ap": float(base_ap), "graph_ap": float(graph_ap),
                     "diff": float(diff), "ci95": [float(lo), float(hi)], "p_one_sided": p,
                     "bootstrap_n": len(diffs)}
        print(name, out[name])
    (HERE / "NQ_BOOTSTRAP.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = ["# NQ GRAR Query-Level Paired Bootstrap", "", "| Dataset | content AP | graph AP | ΔAP | 95% CI | p(Δ≤0) |", "|---|---:|---:|---:|---|---:|"]
    for name, r in out.items():
        lines.append(f"| {name} | {r['content_ap']:.3f} | {r['graph_ap']:.3f} | {r['diff']:+.3f} | "
                     f"[{r['ci95'][0]:+.3f}, {r['ci95'][1]:+.3f}] | {r['p_one_sided']:.4f} |")
    (HERE / "NQ_BOOTSTRAP.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
