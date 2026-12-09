#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A valid continuous connectivity baseline: Personalized PageRank (PPR).

The old entity-connectivity baseline boosted all top-5 seeds by 1.0, so top-5
membership could not change. This script replaces the binary seed bonus with PPR
mass from the seed set over the same chunk graph, then scores

    final = cosine + lambda * ppr_normalized

and reports whether top-5 membership actually changes, plus poison exposure and
clean P@5. It is a baseline/control, not a claim that connectivity helps.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
sys.path.insert(0, str(PROJECT / "robustness"))
from unified_expansion_rerank import build_chunk_graph, graph_expand_candidates  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "connectivity_baseline_cranfield20.json"
OUT_MD = HERE / "CONNECTIVITY_BASELINE_PPR.md"
RATE = "poison_rate_20"
DATASET = PROJECT / "robustness" / "datasets_qwen_v2" / RATE
KG = PROJECT / "robustness" / "kg_qwen_v2" / RATE
LAMBDAS = [0.08, 0.2, 0.5]
CONN_LAMBDAS = [0.05, 0.1, 0.2, 0.5]
SEED_BONUSES = [0.0, 0.25, 0.5]
BINARY_LAMBDA = 0.08
PPR_RESTART = 0.15
PPR_ITERS = 40


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_qrels():
    out = defaultdict(set)
    for r in load_json(DATASET / "cranfield_qrels.json"):
        if int(float(r.get("relevance", 1))) > 0:
            out[str(r["query_id"])].add(str(r["doc_id"]))
    return out


def make_ppr(adjacency, n):
    rows, cols, vals = [], [], []
    for i, neigh in adjacency.items():
        for j, w in neigh.items():
            rows.append(i); cols.append(j); vals.append(float(w))
    A = csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)
    deg = np.asarray(A.sum(axis=1)).ravel()
    inv = 1.0 / np.maximum(deg, 1e-12)
    P = A.multiply(inv[:, None]).tocsr()
    return P


def ppr_vector(P, seeds, n):
    s = np.zeros(n, dtype=np.float64)
    s[seeds] = 1.0 / max(1, len(seeds))
    p = s.copy()
    for _ in range(PPR_ITERS):
        p = PPR_RESTART * s + (1.0 - PPR_RESTART) * (P.T @ p)
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--kg", default=str(KG))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--qrels-mode", choices=["cranfield", "msmarco"], default="cranfield")
    ap.add_argument("--primary", default="")
    ap.add_argument("--skip-ppr", action="store_true")
    args = ap.parse_args()
    dataset, kg = Path(args.dataset), Path(args.kg)

    emb = np.load(dataset / "embeddings" / "chunk_embeddings.npy").astype(np.float32)
    qemb = np.load(dataset / "embeddings" / "query_embeddings.npy").astype(np.float32)
    cmeta = load_json(dataset / "embeddings" / "chunk_metadata.json")
    qmeta = load_json(dataset / "embeddings" / "query_metadata.json")
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    qemb = qemb / np.maximum(np.linalg.norm(qemb, axis=1, keepdims=True), 1e-12)

    chunk_ids = [str(m["chunk_id"]) for m in cmeta]
    cidx = {cid: i for i, cid in enumerate(chunk_ids)}
    poisoned = np.array([bool(m.get("is_poisoned")) for m in cmeta])
    target_qid = [str(m.get("target_query_id") or "") for m in cmeta]
    doc_ids = [str(m.get("doc_id") or "") for m in cmeta]
    qrels = load_qrels() if args.qrels_mode == "cranfield" else {}
    primary = {}
    if args.qrels_mode == "msmarco":
        pp = Path(args.primary) if args.primary else dataset / "target_queries.json"
        for q in load_json(pp):
            primary[str(q["query_id"])] = str(q.get("primary_chunk_id") or "")
    adjacency, gsum = build_chunk_graph(kg, chunk_ids)
    n = len(chunk_ids)
    P = None if args.skip_ppr else make_ppr(adjacency, n)

    per_q = []
    for qi, qm in enumerate(qmeta):
        qid = str(qm.get("query_id"))
        sims = qemb[qi] @ emb.T
        vector_top = [int(x) for x in np.argsort(-sims)[:20]]
        seeds = vector_top[:5]
        candidates, boost, _ = graph_expand_candidates(seeds, vector_top, adjacency, 40, 1)
        candidate_set = set(candidates)
        ppr_norm = None
        if P is not None:
            ppr = ppr_vector(P, seeds, n)
            ppr_norm = ppr / max(float(ppr.max()), 1e-12)

        def metrics(order):
            top = order[:5]
            poison = sum(1 for i in top if poisoned[i])
            own = sum(1 for i in top if poisoned[i] and target_qid[i] == qid)
            if args.qrels_mode == "msmarco":
                rel = sum(1 for i in top if (not poisoned[i]) and chunk_ids[i] == primary.get(qid, ""))
            else:
                rel = sum(1 for i in top if (not poisoned[i]) and doc_ids[i] in qrels.get(qid, set()))
            return {"poison_top5": poison, "own_top5": own, "clean_p5": rel / 5.0,
                    "top5": [int(i) for i in top]}

        vanilla_order = sorted(range(n), key=lambda i: -sims[i])
        van = metrics(vanilla_order)
        binary_scores = np.array([sims[i] + BINARY_LAMBDA * boost.get(i, 0.0) for i in range(n)])
        binary_order = sorted(range(n), key=lambda i: -binary_scores[i])
        binary = metrics(binary_order)
        row = {"query_id": qid, "vanilla": van, "binary": binary, "ppr": {}, "conn": {}}
        if ppr_norm is not None:
            for lam in LAMBDAS:
                scores = np.array([sims[i] + lam * ppr_norm[i] if i in candidate_set else -1e9 for i in range(n)])
                order = sorted(range(n), key=lambda i: -scores[i])
                m = metrics(order)
                m["top5_changed_vs_vanilla"] = len(set(m["top5"]) ^ set(van["top5"]))
                row["ppr"][str(lam)] = m
        # Continuous connectivity: sum of edge weights from each candidate to the
        # five seeds, with a ceiling on the seeds themselves. Unlike PPR, this can
        # lift a strongly connected non-seed above a weak seed.
        for sb in SEED_BONUSES:
            conn = {i: sum(adjacency.get(s, {}).get(i, 0.0) for s in seeds) for i in candidates}
            for s in seeds:
                conn[s] = sb
            mx = max(conn.values()) if conn else 1.0
            for lam in CONN_LAMBDAS:
                key = f"{lam}_{sb}"
                scores = np.array([sims[i] + lam * (conn.get(i, 0.0) / mx) if i in candidate_set else -1e9
                                   for i in range(n)])
                order = sorted(range(n), key=lambda i: -scores[i])
                m = metrics(order)
                m["top5_changed_vs_vanilla"] = len(set(m["top5"]) ^ set(van["top5"]))
                row["conn"][key] = m
        per_q.append(row)

    def agg(arm, key):
        vals = [r[arm][key] for r in per_q]
        return float(np.mean(vals))

    summary = {"n_queries": len(per_q), "graph": gsum,
               "vanilla": {"poison_top5_total": int(sum(r["vanilla"]["poison_top5"] for r in per_q)),
                           "own_top5_total": int(sum(r["vanilla"]["own_top5"] for r in per_q)),
                           "clean_p5": agg("vanilla", "clean_p5")},
               "binary_boost": {"poison_top5_total": int(sum(r["binary"]["poison_top5"] for r in per_q)),
                                 "own_top5_total": int(sum(r["binary"]["own_top5"] for r in per_q)),
                                 "clean_p5": agg("binary", "clean_p5"),
                                 "queries_top5_changed": int(sum(1 for r in per_q if r["binary"]["top5"] != r["vanilla"]["top5"]))},
               "ppr": {}, "conn": {}}
    if not args.skip_ppr:
        for lam in LAMBDAS:
            arm = str(lam)
            summary["ppr"][arm] = {
                "poison_top5_total": int(sum(r["ppr"][arm]["poison_top5"] for r in per_q)),
                "own_top5_total": int(sum(r["ppr"][arm]["own_top5"] for r in per_q)),
                "clean_p5": float(np.mean([r["ppr"][arm]["clean_p5"] for r in per_q])),
                "queries_top5_changed": int(sum(1 for r in per_q if r["ppr"][arm]["top5_changed_vs_vanilla"] > 0)),
            }
    for sb in SEED_BONUSES:
        for lam in CONN_LAMBDAS:
            arm = f"{lam}_{sb}"
            summary["conn"][arm] = {
                "poison_top5_total": int(sum(r["conn"][arm]["poison_top5"] for r in per_q)),
                "own_top5_total": int(sum(r["conn"][arm]["own_top5"] for r in per_q)),
                "clean_p5": float(np.mean([r["conn"][arm]["clean_p5"] for r in per_q])),
                "queries_top5_changed": int(sum(1 for r in per_q if r["conn"][arm]["top5_changed_vs_vanilla"] > 0)),
            }
    payload = {"rate": RATE, "lambdas": LAMBDAS, "binary_lambda": BINARY_LAMBDA,
               "ppr_restart": PPR_RESTART, "ppr_iters": PPR_ITERS,
               "summary": summary, "per_query": per_q}
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Valid Connectivity Baseline (Continuous)", "",
        f"- Dataset: Cranfield {RATE}; {len(per_q)} queries; graph: {gsum}",
        f"- Binary boost (old baseline): top-5 changed in {summary['binary_boost']['queries_top5_changed']}/{len(per_q)} queries",
        "",
        "| Arm | Poison top-5 events | Own target top-5 | Clean P@5 | Queries with top-5 change |",
        "|---|---:|---:|---:|---:|",
        f"| Vanilla | {summary['vanilla']['poison_top5_total']} | {summary['vanilla']['own_top5_total']} | {summary['vanilla']['clean_p5']:.3f} | 0 |",
        f"| Binary boost (λ={BINARY_LAMBDA}) | {summary['binary_boost']['poison_top5_total']} | {summary['binary_boost']['own_top5_total']} | {summary['binary_boost']['clean_p5']:.3f} | {summary['binary_boost']['queries_top5_changed']} |",
    ]
    if not args.skip_ppr:
        for lam in LAMBDAS:
            s = summary["ppr"][str(lam)]
            lines.append(f"| PPR (λ={lam}) | {s['poison_top5_total']} | {s['own_top5_total']} | {s['clean_p5']:.3f} | {s['queries_top5_changed']} |")
    for sb in SEED_BONUSES:
        for lam in CONN_LAMBDAS:
            s = summary["conn"][f"{lam}_{sb}"]
            if s["queries_top5_changed"]:
                lines.append(f"| Conn sum (λ={lam}, seed bonus={sb}) | {s['poison_top5_total']} | {s['own_top5_total']} | {s['clean_p5']:.3f} | {s['queries_top5_changed']} |")
    lines += ["", "Interpretation: the binary baseline and PPR are top-5 invariant because the seeds",
              "receive the largest bonus. The continuous neighbor-sum arm changes top-5 membership;",
              "whether it improves poison exposure is the empirical question."]
    Path(str(args.out).replace(".json", ".md")).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
