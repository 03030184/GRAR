# -*- coding: utf-8 -*-
"""Standard retrieval metrics and paired bootstrap for NQ GRAR rerank."""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATASETS = ["nq_pilot_01", "nq_pilot_05", "nq_pilot_10", "nq_pilot_20", "nq_pilot_30"]


def load_details(path: Path):
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    by = defaultdict(list)
    for r in rows:
        by[(r["alpha"], r["query_id"])].append(r)
    for k in by:
        by[k].sort(key=lambda x: x["rank"])
    return by


def ndcg(rels, k=10):
    dcg = sum((1.0 / math.log2(i + 2)) for i, r in enumerate(rels[:k]) if r)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(k, sum(rels))))
    return dcg / ideal if ideal > 0 else 0.0


def metrics(by, alpha, qrels):
    out = {}
    qids = sorted({q for (a, q) in by if a == alpha})
    for qid in qids:
        rows = by[(alpha, qid)]
        top5 = rows[:5]
        rel = set(qrels.get(qid, []))
        out[qid] = {
            "poison_hit5": float(any(r["is_poisoned"] for r in top5)),
            "p5": sum(r["chunk_id"] in rel for r in top5) / 5.0,
            "r5": sum(r["chunk_id"] in rel for r in top5) / max(1, len(rel)),
            "ndcg10": ndcg([1 if r["chunk_id"] in rel else 0 for r in rows]),
        }
    return out


def boot_diff(a, b, qids, n=2000, seed=20261202):
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        pick = rng.choice(len(qids), size=len(qids), replace=True)
        aa = [a[qids[i]] for i in pick]
        bb = [b[qids[i]] for i in pick]
        diffs.append(np.mean(aa) - np.mean(bb))
    diffs = np.array(diffs)
    return float(np.mean(diffs)), [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))], float((np.sum(diffs <= 0) + 1) / (n + 1))


def main():
    out = {}
    lines = ["# NQ GRAR Retrieval Metrics", "",
             "| Dataset | method | alpha | poison hit@5 | P@5 clean | R@5 clean | nDCG@10 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for name in DATASETS:
        qrels = json.loads((HERE / "datasets" / name / "qrels.json").read_text(encoding="utf-8"))
        methods = {}
        for method, sub in [("graph", "rerank"), ("content", "rerank_content")]:
            path = HERE / "outputs" / sub / f"details_{name}.jsonl"
            by = load_details(path)
            for alpha in (0.0, 0.5):
                m = metrics(by, alpha, qrels)
                methods[(method, alpha)] = m
                lines.append(f"| {name} | {method} | {alpha} | "
                             f"{np.mean([v['poison_hit5'] for v in m.values()]):.3f} | "
                             f"{np.mean([v['p5'] for v in m.values()]):.3f} | "
                             f"{np.mean([v['r5'] for v in m.values()]):.3f} | "
                             f"{np.mean([v['ndcg10'] for v in m.values()]):.3f} |")
        qids = sorted(methods[("graph", 0.5)].keys())
        g = methods[("graph", 0.5)]; c = methods[("content", 0.5)]
        row = {}
        for metric in ["poison_hit5", "p5", "r5", "ndcg10"]:
            aa = {q: g[q][metric] for q in qids}
            bb = {q: c[q][metric] for q in qids}
            d, ci, p = boot_diff(aa, bb, qids)
            row[metric] = {"diff": d, "ci95": ci, "p": p}
        out[name] = row
    (HERE / "NQ_RETRIEVAL_METRICS.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (HERE / "NQ_RETRIEVAL_METRICS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    blines = ["# NQ Rerank Paired Bootstrap (alpha=0.5, graph - content)", "",
              "| Dataset | metric | Δ | 95% CI | p(Δ≤0) |", "|---|---|---:|---|---:|"]
    for name, row in out.items():
        for metric, v in row.items():
            blines.append(f"| {name} | {metric} | {v['diff']:+.3f} | [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}] | {v['p']:.4f} |")
    (HERE / "NQ_RETRIEVAL_BOOTSTRAP.md").write_text("\n".join(blines) + "\n", encoding="utf-8")
    print("wrote NQ_RETRIEVAL_METRICS.md / NQ_RETRIEVAL_BOOTSTRAP.md")


if __name__ == "__main__":
    main()
