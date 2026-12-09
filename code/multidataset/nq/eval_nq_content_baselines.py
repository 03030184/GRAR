# -*- coding: utf-8 -*-
"""Content baselines and graph comparison across NQ GRAR pilot rates."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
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


def load_features(name):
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
    return emb, claims, ents, labels, groups


def main():
    results = {}
    for name in DATASETS:
        emb, claims, ents, labels, groups = load_features(name)
        tr, va, te = grouped_split(labels, groups)
        row = {}
        for label, X in [("chunk", emb), ("chunk+claim", np.concatenate([emb, claims], 1)),
                         ("chunk+claim+entity", np.concatenate([emb, claims, ents], 1))]:
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
            clf.fit(X[tr], labels[tr])
            p = clf.predict_proba(X[te])[:, 1]
            row[label] = {"ap": float(average_precision_score(labels[te], p)),
                          "auc": float(roc_auc_score(labels[te], p))}
        summary_path = HERE / "outputs" / "rgcn" / name / "gnn_detection_summary.json"
        if summary_path.exists():
            s = json.loads(summary_path.read_text(encoding="utf-8"))["seed_summaries"]
            row["rgcn"] = {"ap": float(np.mean([x["split_metrics"]["test"]["ap"] for x in s])),
                           "auc": float(np.mean([x["split_metrics"]["test"]["auc"] for x in s])),
                           "ap_seeds": [x["split_metrics"]["test"]["ap"] for x in s]}
        row["test_pos"] = int(labels[te].sum())
        results[name] = row
        print(name, json.dumps(row, indent=2))
    (HERE / "NQ_GRAR_RESULTS.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = ["# NQ GRAR Pilot Results", "",
             "Content-only baselines vs R-GCN, exact grouped split.", "",
             "| Dataset | test pos | chunk AP | +claim AP | +claim+entity AP | R-GCN AP | R-GCN AUC |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        lines.append(f"| {name} | {r['test_pos']} | {r['chunk']['ap']:.3f} | {r['chunk+claim']['ap']:.3f} | "
                     f"{r['chunk+claim+entity']['ap']:.3f} | {r['rgcn']['ap']:.3f} | {r['rgcn']['auc']:.3f} |")
    (HERE / "NQ_GRAR_RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
