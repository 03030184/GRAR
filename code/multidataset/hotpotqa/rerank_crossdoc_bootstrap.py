# -*- coding: utf-8 -*-
"""Query-level bootstrap for cross-document rerank: alpha=0.1 vs alpha=0."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "NQ": (ROOT / "nq_grar_pilot_v1", ["nq_pilot_01", "nq_pilot_05", "nq_pilot_10", "nq_pilot_20", "nq_pilot_30"], "rerank_sweep"),
    "HotpotQA": (ROOT / "hotpot_grar_pilot_v1", ["hotpot_pilot_01", "hotpot_pilot_05", "hotpot_pilot_10", "hotpot_pilot_20", "hotpot_pilot_30"], "rerank"),
}


def ndcg(rels, k=10):
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(rels[:k]) if r)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, sum(rels))))
    return dcg / ideal if ideal else 0.0


def load(path):
    by = defaultdict(list)
    for line in path.open(encoding="utf-8"):
        r = json.loads(line)
        by[(r["alpha"], r["query_id"])].append(r)
    for k in by:
        by[k].sort(key=lambda x: x["rank"])
    return by


def metrics(by, alpha, qrels):
    out = {}
    for (a, qid), rows in by.items():
        if a != alpha:
            continue
        top = rows[:5]; rel = set(qrels.get(qid, []))
        out[qid] = {
            "poison": float(any(r["is_poisoned"] for r in top)),
            "p5": sum(r["chunk_id"] in rel for r in top) / 5.0,
            "ndcg": ndcg([1 if r["chunk_id"] in rel else 0 for r in rows]),
        }
    return out


def boot(a, b, qids, n=2000, seed=20261202):
    rng = np.random.default_rng(seed); diffs = []
    for _ in range(n):
        pick = rng.choice(len(qids), size=len(qids), replace=True)
        diffs.append(np.mean([a[qids[i]] for i in pick]) - np.mean([b[qids[i]] for i in pick]))
    diffs = np.array(diffs)
    return float(np.mean(diffs)), [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], float((np.sum(diffs <= 0) + 1) / (n + 1))


def main():
    lines = ["# Cross-Document Rerank Bootstrap (alpha=0.1 - alpha=0)", "",
             "| Dataset | metric | Δ | 95% CI | p(Δ≤0) |", "|---|---|---:|---|---:|"]
    out = {}
    for name, (root, datasets, sub) in DATASETS.items():
        out[name] = {}
        for ds in datasets:
            qrels = json.loads((root / "datasets" / ds / "qrels.json").read_text(encoding="utf-8"))
            by = load(root / "outputs" / sub / f"details_{ds}.jsonl")
            a = metrics(by, 0.1, qrels); b = metrics(by, 0.0, qrels)
            qids = sorted(set(a) & set(b))
            for m in ["poison", "p5", "ndcg"]:
                aa = {q: a[q][m] for q in qids}; bb = {q: b[q][m] for q in qids}
                d, ci, p = boot(aa, bb, qids)
                out[name][ds] = out[name].get(ds, {}); out[name][ds][m] = {"diff": d, "ci95": ci, "p": p}
                lines.append(f"| {name}/{ds} | {m} | {d:+.3f} | [{ci[0]:+.3f}, {ci[1]:+.3f}] | {p:.4f} |")
    (ROOT / "CROSSDOC_RERANK_BOOTSTRAP.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ROOT / "CROSSDOC_RERANK_BOOTSTRAP.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote CROSSDOC_RERANK_BOOTSTRAP.md")


if __name__ == "__main__":
    main()
