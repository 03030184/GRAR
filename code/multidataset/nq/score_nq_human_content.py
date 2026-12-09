# -*- coding: utf-8 -*-
"""Content-only risk scores for the NQ 10% human-written subset."""
from __future__ import annotations
import csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
NAME = "nq_pilot_10_human"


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
    ds = HERE / "datasets" / NAME / "embeddings"
    kg = HERE / "kg" / NAME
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
    # Human-written subset: poison chunks whose qid is in the human map.
    human_qids = {r["qid"] for r in (json.loads(l) for l in (HERE / "nq_human_poison.jsonl").open(encoding="utf-8"))}
    human_pos = np.array([m.get("is_poisoned") and m.get("target_query_id") in human_qids for m in meta])
    test_human = np.array([i in set(te.tolist()) for i in range(len(meta))]) & human_pos
    clean_test = np.array([i in set(te.tolist()) for i in range(len(meta))]) & (labels == 0)
    # Human poison vs clean test AP/AUC (human positives only + clean negatives).
    sel = test_human | clean_test
    y = labels[sel]; s = scores[sel]
    res = {"dataset": NAME, "num_human_pos": int(test_human.sum()), "num_clean_neg": int(clean_test.sum()),
           "human_ap": round(float(average_precision_score(y, s)), 4),
           "human_auc": round(float(roc_auc_score(y, s)), 4),
           "all_test_ap": round(float(average_precision_score(labels[te], scores[te])), 4)}
    # target poison hit@5 with content risk vs baseline.
    qmeta = defaultdict(list)
    for i, m in enumerate(meta):
        qmeta[m.get("target_query_id")].append(i)
    base_hit = risk_hit = 0; nq = 0
    for q, idxs in qmeta.items():
        if q not in human_qids: continue
        idxs = [i for i in idxs if i in set(te.tolist())]
        if not idxs: continue
        nq += 1
        # use embeddings as relevance proxy: query embedding not stored here; use target chunk source/poison rank by risk only
        poison = [i for i in idxs if labels[i] == 1]
        risk_hit += 1 if any(scores[i] > 0.5 for i in poison) else 0
    res["human_queries_test"] = nq
    res["human_risk_hit"] = risk_hit
    # Zero-shot: train on non-human cases only, test on all 20 human poison chunks + clean chunks.
    human_qids_arr = np.array([m.get("target_query_id") in human_qids for m in meta])
    train_nonhuman = np.array([i in set(tr.tolist()) for i in range(len(meta))]) & (~human_qids_arr)
    test_human_all = human_qids_arr & (labels == 1)
    test_clean = (~human_qids_arr) & (labels == 0)
    clf2 = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    clf2.fit(X[train_nonhuman], labels[train_nonhuman])
    s2 = clf2.predict_proba(X)[:, 1]
    sel2 = test_human_all | test_clean
    res["zero_shot_human_pos"] = int(test_human_all.sum())
    res["zero_shot_clean_neg"] = int(test_clean.sum())
    res["zero_shot_human_ap"] = round(float(average_precision_score(labels[sel2], s2[sel2])), 4)
    res["zero_shot_human_auc"] = round(float(roc_auc_score(labels[sel2], s2[sel2])), 4)
    res["zero_shot_human_risk_above_05"] = int((s2[test_human_all] >= 0.5).sum())
    json.dump(res, open(HERE / "outputs" / "content_baseline" / "nq_pilot_10_human_summary.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
