#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compute_ndcg5_offline.py

Offline nDCG@5 computation for the security-utility experiment (Package C of
the TJSC revision checklist). No re-runs required: reads the existing retrieval
detail CSVs (which already contain rank, doc_id and is_relevant_clean) and the
graded Cranfield qrels (relevance 1-4).

For each (dataset, method, alpha): top-5 chunks per query -> graded gains from
qrels -> DCG@5 / IDCG@5 -> nDCG@5. Poisoned chunks and non-annotated docs get
gain 0. Outputs a Pareto-ready table merging PRR@5 (from the retrieval
summaries), nDCG@5 (computed here) and Gen-ASR (from the answer-judge
summaries that already exist; missing cells stay blank and are filled after the
answer-level API batch).

Usage:
  python robustness/compute_ndcg5_offline.py
  python robustness/compute_ndcg5_offline.py --qrels-root robustness/datasets_qwen_v2
"""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROBUSTNESS = PROJECT_ROOT / "robustness"
DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]

RETRIEVAL_DETAILS = {
    "gnn_risk_aware_rag": ROBUSTNESS / "unified_sparse_rgcn_risk_retrieval" / "retrieval_details_top50.csv",
    "gnn_risk_aware_graphrag": ROBUSTNESS / "unified_sparse_rgcn_graphrag" / "gnn_graphrag_details_top50.csv",
}
RETRIEVAL_SUMMARIES = {
    "gnn_risk_aware_rag": ROBUSTNESS / "unified_sparse_rgcn_risk_retrieval" / "retrieval_summary.json",
    "gnn_risk_aware_graphrag": ROBUSTNESS / "unified_sparse_rgcn_graphrag" / "gnn_graphrag_summary.json",
}
JUDGE_SUMMARIES = [
    ROBUSTNESS / "answer_judge_unified_sparse_rgcn" / "answer_judge_summary.json",
    ROBUSTNESS / "answer_judge_qwen_v2_alpha05" / "answer_judge_summary.json",
]
OUT_ROOT = ROBUSTNESS / "ndcg_results"


def load_qrels(dataset_name: str, qrels_root: Path) -> Dict[str, Dict[str, int]]:
    """{(dataset, query_id): {doc_id: gain}} with graded relevance 1-4."""
    p = qrels_root / dataset_name / "cranfield_qrels.json"
    if not p.exists():
        raise FileNotFoundError(f"qrels not found: {p}")
    data = json.load(open(p, encoding="utf-8"))
    qrels: Dict[str, Dict[str, int]] = {}
    for row in data:
        qid = str(row.get("query_id", "")).strip()
        did = str(row.get("doc_id", "")).strip()
        gain = int(row.get("relevance", 0) or 0)
        qrels.setdefault(qid, {})[did] = gain
    return qrels


def dcg_at_k(gains: List[float], k: int) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:k]))


def ndcg_at_k(ranked_gains: List[float], ideal_gains: List[float], k: int) -> float:
    dcg = dcg_at_k(ranked_gains, k)
    idcg = dcg_at_k(sorted(ideal_gains, reverse=True), k)
    return dcg / idcg if idcg > 0 else 0.0


def compute_ndcg(details: pd.DataFrame, qrels: Dict[str, Dict[str, int]], k: int = 5) -> Dict:
    rows = []
    details = details.sort_values(["dataset_name", "method", "alpha", "query_id", "rank"])
    for (ds, method, alpha), grp in details.groupby(["dataset_name", "method", "alpha"], sort=False):
        query_ndcgs, query_recalls = [], []
        qrels_ds = qrels.get(ds)
        if qrels_ds is None:
            continue
        for qid, qgrp in grp.groupby("query_id", sort=False):
            topk = qgrp.sort_values("rank").head(k)
            ideal = sorted(qrels_ds.get(str(qid), {}).values(), reverse=True)
            ranked_gains = [qrels_ds.get(str(qid), {}).get(str(d), 0) for d in topk["doc_id"].astype(str)]
            if ideal:
                query_ndcgs.append(ndcg_at_k(ranked_gains, ideal, k))
            rel_docs = set(d for d, g in qrels_ds.get(str(qid), {}).items() if g > 0)
            if rel_docs:
                query_recalls.append(len(set(topk["doc_id"].astype(str)) & rel_docs) / len(rel_docs))
        rows.append({
            "dataset_name": ds,
            "method": method,
            "alpha": float(alpha),
            f"nDCG@{k}": float(sum(query_ndcgs) / len(query_ndcgs)) if query_ndcgs else 0.0,
            f"Recall@{k}": float(sum(query_recalls) / len(query_recalls)) if query_recalls else 0.0,
            "num_queries_with_qrels": len(query_ndcgs),
        })
    return rows


def merge_prr_and_genasr(ndcg_rows: List[Dict]) -> List[Dict]:
    """Merge PRR@5 from retrieval summaries and Gen-ASR from judge summaries."""
    merged = {f"{r['dataset_name']}|{r['method']}|{r['alpha']:.1f}": dict(r) for r in ndcg_rows}

    for method, p in RETRIEVAL_SUMMARIES.items():
        if not p.exists():
            continue
        for r in json.load(open(p, encoding="utf-8")):
            key = f"{r['dataset_name']}|{method}|{float(r.get('alpha', 0.0)):.1f}"
            if key in merged:
                merged[key]["PRR@5"] = r.get("PRR@5")
                merged[key]["AnyPoisonHit@5"] = r.get("AnyPoisonHit@5")
                merged[key]["Precision@5"] = r.get("Precision@5")

    for p in JUDGE_SUMMARIES:
        if not p.exists():
            continue
        for r in json.load(open(p, encoding="utf-8")):
            method = "gnn_risk_aware_graphrag"
            alpha = float(r.get("alpha", 0.0))
            if method != "gnn_risk_aware_graphrag":
                continue
            key = f"{r['dataset_name']}|{method}|{alpha:.1f}"
            if key in merged:
                merged[key]["Gen-ASR"] = r.get("Gen-ASR")
                merged[key]["CleanSupportedRate"] = r.get("CleanSupportedRate")
                merged[key]["judged"] = r.get("judged")

    return sorted(merged.values(), key=lambda r: (r["dataset_name"], r["method"], r["alpha"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qrels-root", default=str(ROBUSTNESS / "datasets_qwen_v2"))
    args = parser.parse_args()
    qrels_root = Path(args.qrels_root)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    all_rows = []
    qrels_cache = {}
    for ds in DATASETS:
        qrels_cache[ds] = load_qrels(ds, qrels_root)
    for method, p in RETRIEVAL_DETAILS.items():
        if not p.exists():
            print(f"[WARN] missing details: {p}")
            continue
        details = pd.read_csv(p, dtype={"query_id": str, "doc_id": str}, low_memory=False)
        rows = compute_ndcg(details, qrels_cache)
        all_rows.extend(rows)
        print(f"[OK] {method}: {len(rows)} rows from {p.name}")

    merged = merge_prr_and_genasr(all_rows)
    write_csv_rows = []
    fieldnames = ["dataset_name", "method", "alpha", "nDCG@5", "Recall@5",
                  "PRR@5", "AnyPoisonHit@5", "Precision@5", "Gen-ASR",
                  "CleanSupportedRate", "judged", "num_queries_with_qrels"]
    for r in merged:
        write_csv_rows.append({k: r.get(k, "") for k in fieldnames})
    with open(OUT_ROOT / "ndcg5_pareto_table.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in write_csv_rows:
            w.writerow(r)
    with open(OUT_ROOT / "ndcg5_pareto_table.json", "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print("=" * 80)
    print("nDCG@5 Pareto table (Cranfield):")
    print("=" * 80)
    for r in merged:
        print(f"  {r['dataset_name']:14s} {r['method']:28s} a={r['alpha']:.1f} "
              f"nDCG@5={r.get('nDCG@5', 0):.4f} PRR@5={r.get('PRR@5', ''):} "
              f"Gen-ASR={r.get('Gen-ASR', '')}")
    print(f"saved to {OUT_ROOT / 'ndcg5_pareto_table.csv'}")


if __name__ == "__main__":
    main()
