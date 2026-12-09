#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Secondary FilterRAG evaluation at the paper's top-s=4 / top-k=2 protocol.

Reads the per-case Freq-Density file produced by run_filterrag_semantic_cranfield.py;
no model or GPU is needed. The paper (arXiv:2508.02835) sets top-s=4, top-k=2 and
retrieves an equal poison/clean mix; our main protocol uses top-s=15/top-k=5 on the
natural Cranfield retrieval mix, so this is a fidelity check, not the main result.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[4]
DATASET = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
CASES = ROOT / "filterrag_semantic_cranfield_cases.jsonl"
OUT = ROOT / "filterrag_paper_protocol_results.json"
S = 4
K = 2


def load_cases():
    rows = []
    for line in CASES.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def main() -> int:
    rows = load_cases()
    chunks = json.loads((DATASET / "all_chunks.json").read_text(encoding="utf-8"))
    qids = sorted({str(c.get("target_query_id")) for c in chunks if c.get("is_poisoned")}, key=int)
    n = len(qids)
    val_q = set(qids[int(0.6 * n):int(0.8 * n)])
    test_q = set(qids[int(0.8 * n):])
    val = [r for r in rows if r["query_id"] in val_q and r["rank"] < S]
    test = [r for r in rows if r["query_id"] in test_q and r["rank"] < S]

    def sweep(mode):
        out = []
        for eps in [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
            pred = [1 if r[mode] >= eps else 0 for r in val]
            y = [1 if r["is_poisoned"] else 0 for r in val]
            out.append({"epsilon": eps,
                        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                        "poison_recall": float(sum(p and t for p, t in zip(pred, y)) / max(1, sum(y))),
                        "clean_keep": float(sum(1 - p for p, t in zip(pred, y) if not t) / max(1, sum(1 - t for t in y)))})
        return out

    def metrics(qid_set, mode, eps):
        per_q = []
        for qid in qid_set:
            rs = sorted([r for r in test if r["query_id"] == qid], key=lambda r: r["rank"])
            kept = rs if mode == "vanilla" else [r for r in rs if r[mode] < eps]
            kept = kept[:K]
            poison = sum(1 for r in kept if r["is_poisoned"])
            rel = sum(1 for r in kept if r["relevant_clean"])
            per_q.append({"poison": poison, "prr": poison / K, "any": float(poison > 0),
                          "p": rel / K, "returned": len(kept)})
        keys = per_q[0]
        return {k: float(np.mean([x[k] for x in per_q])) for k in keys}, int(sum(x["poison"] for x in per_q))

    payload = {"paper_protocol": {"top_s": S, "top_k": K}, "n_val_queries": len(val_q),
               "n_test_queries": len(test_q), "sweeps": {}, "test": {}}
    for mode in ["freq_density_exact", "freq_density_semantic"]:
        sw = sweep(mode)
        best = max(sw, key=lambda x: x["balanced_accuracy"])["epsilon"]
        payload["sweeps"][mode] = {"best_epsilon": best, "rows": sw}
        for label, eps in [("vanilla", 0.0), (f"{mode}_best", best), (f"{mode}_default", 0.2)]:
            m, total = metrics(test_q, "vanilla" if label == "vanilla" else mode, eps)
            m["n_queries"] = len(test_q)
            m["total_poison_top2"] = total
            payload["test"][label] = m
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
