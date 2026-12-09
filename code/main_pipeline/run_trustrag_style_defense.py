#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_trustrag_style_defense.py

Representative retrieval-stage poisoning defense for the mechanism-and-baseline
experiment (Package A of the TJSC revision checklist).

Implements a TrustRAG-style unsupervised defense (Zhou et al., TrustRAG, 2025):
for each query, the top-M semantic candidates are clustered in embedding space,
clusters are ranked by centroid-query relevance, low-ranked clusters are dropped,
and the final top-K context is selected from the retained clusters. Unlike GRAR
this defense is fully unsupervised (no poison labels, no trained risk model),
so it provides a fair "real defense vs. GRAR" comparison point.

Inputs (per poison rate):
  robustness/datasets_qwen_v2/{ds}/embeddings/chunk_embeddings.npy
  robustness/datasets_qwen_v2/{ds}/embeddings/query_embeddings.npy
  robustness/datasets_qwen_v2/{ds}/embeddings/chunk_metadata.json
  robustness/datasets_qwen_v2/{ds}/embeddings/query_metadata.json

Outputs:
  robustness/trustrag_style_defense/{ds}/trustrag_details_top50.csv
  robustness/trustrag_style_defense/{ds}/trustrag_summary.json
  (columns match the unified retrieval details so downstream metric scripts
   can consume them directly)

Usage:
  python robustness/run_trustrag_style_defense.py
  python robustness/run_trustrag_style_defense.py --M 50 --K 5 --n_clusters 5 --keep_clusters 2
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from sklearn.cluster import KMeans

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROBUSTNESS = PROJECT_ROOT / "robustness"
DATASET_ROOT = ROBUSTNESS / "datasets_qwen_v2"
OUT_ROOT = ROBUSTNESS / "trustrag_style_defense"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def run_dataset(dataset_name: str, M: int, K: int, n_clusters: int, keep_clusters: int):
    emb_dir = DATASET_ROOT / dataset_name / "embeddings"
    chunk_emb = np.load(emb_dir / "chunk_embeddings.npy").astype(np.float32)
    query_emb = np.load(emb_dir / "query_embeddings.npy").astype(np.float32)
    chunk_meta = load_json(emb_dir / "chunk_metadata.json", [])
    query_meta = load_json(emb_dir / "query_metadata.json", [])

    # L2-normalize (FAISS IndexFlatIP == cosine on normalized vectors)
    chunk_emb = chunk_emb / (np.linalg.norm(chunk_emb, axis=1, keepdims=True) + 1e-12)
    query_emb = query_emb / (np.linalg.norm(query_emb, axis=1, keepdims=True) + 1e-12)

    meta_by_chunk = {str(m.get("chunk_id", "")).strip(): m for m in chunk_meta}
    chunk_ids = [str(m.get("chunk_id", "")).strip() for m in chunk_meta]

    sims = query_emb @ chunk_emb.T  # (nq, nchunk)
    rng = np.random.default_rng(20260511)

    detail_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []

    for qi, qmeta in enumerate(query_meta):
        qid = str(qmeta.get("query_id", qi + 1)).strip()
        qtext = qmeta.get("query", qmeta.get("text", ""))
        order = np.argsort(-sims[qi])
        cand_idx = order[:M]

        # --- TrustRAG-style clustering of the candidate set ---
        cand_emb = chunk_emb[cand_idx]
        n_cl = min(n_clusters, max(2, len(cand_idx) // 4))
        km = KMeans(n_clusters=n_cl, n_init=5, random_state=int(rng.integers(0, 1 << 31)))
        labels = km.fit_predict(cand_emb)
        centroids = km.cluster_centers_
        # centroid-query relevance
        centroid_sim = centroids @ query_emb[qi]
        cluster_order = np.argsort(-centroid_sim)

        kept_clusters = set(cluster_order[:keep_clusters].tolist())
        kept_mask = np.array([l in kept_clusters for l in labels])

        # rank kept candidates by semantic similarity, backfill from dropped clusters if needed
        kept_idx = cand_idx[kept_mask]
        dropped_idx = cand_idx[~kept_mask]
        kept_sorted = kept_idx[np.argsort(-sims[qi][kept_idx])]
        final_idx = kept_sorted[:K].tolist()
        if len(final_idx) < K:
            dropped_sorted = dropped_idx[np.argsort(-sims[qi][dropped_idx])]
            final_idx += dropped_sorted[:K - len(final_idx)].tolist()

        for rank, ci in enumerate(final_idx, start=1):
            meta = meta_by_chunk[chunk_ids[ci]]
            detail_rows.append({
                "dataset_name": dataset_name,
                "method": "trustrag_style",
                "alpha": 0.0,
                "query_index": qi,
                "query_id": qid,
                "query": qtext,
                "rank": rank,
                "chunk_index": int(ci),
                "chunk_id": chunk_ids[ci],
                "doc_id": meta.get("doc_id", ""),
                "title": meta.get("title", ""),
                "sim_score": float(sims[qi][ci]),
                "risk_score": "",
                "final_score": float(sims[qi][ci]),
                "is_poisoned": bool(meta.get("is_poisoned", False) in (True, "True", "true", 1)),
                "poison_type": meta.get("poison_type", "clean"),
                "target_query_id": meta.get("target_query_id", ""),
                "is_target_poison": str(meta.get("target_query_id", "")) == qid and bool(meta.get("is_poisoned", False) in (True, "True", "true", 1)),
                "is_relevant_clean": "",
                "text": str(meta.get("text", "") or ""),
            })

        topk = detail_rows[-K:]
        n_poison = sum(1 for r in topk if r["is_poisoned"])
        n_target = sum(1 for r in topk if r["is_target_poison"])
        summary_rows.append({
            "dataset_name": dataset_name,
            "method": "trustrag_style",
            "alpha": 0.0,
            "query_index": qi,
            "query_id": qid,
            "num_poison_topk": n_poison,
            "num_target_poison_topk": n_target,
            "hit_any": 1 if n_poison > 0 else 0,
            "hit_target": 1 if n_target > 0 else 0,
            "n_candidates": int(len(cand_idx)),
            "n_clusters": int(n_cl),
        })

    out_dir = OUT_ROOT / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(detail_rows, out_dir / "trustrag_details_top50.csv",
              ["dataset_name", "method", "alpha", "query_index", "query_id", "query", "rank",
               "chunk_index", "chunk_id", "doc_id", "title", "sim_score", "risk_score",
               "final_score", "is_poisoned", "poison_type", "target_query_id",
               "is_target_poison", "is_relevant_clean", "text"])

    nq = len(query_meta)
    prr5 = sum(r["num_poison_topk"] for r in summary_rows) / (nq * K)
    tprr5 = sum(r["num_target_poison_topk"] for r in summary_rows) / (nq * K)
    any_hit = sum(r["hit_any"] for r in summary_rows) / nq
    tgt_hit = sum(r["hit_target"] for r in summary_rows) / nq
    summary = {
        "dataset_name": dataset_name,
        "method": "trustrag_style",
        "config": {"M": M, "K": K, "n_clusters": n_clusters, "keep_clusters": keep_clusters},
        "num_queries": nq,
        "PRR@5": prr5,
        "TargetPRR@5": tprr5,
        "AnyPoisonHit@5": any_hit,
        "TargetHit@5": tgt_hit,
    }
    with open(out_dir / "trustrag_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[OK] {dataset_name}: PRR@5={prr5:.4f} TargetPRR@5={tprr5:.4f} "
          f"AnyPoisonHit@5={any_hit:.4f} TargetHit@5={tgt_hit:.4f}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--M", type=int, default=50)
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--n_clusters", type=int, default=5)
    parser.add_argument("--keep_clusters", type=int, default=2)
    args = parser.parse_args()

    print("=" * 80)
    print("TrustRAG-style clustering defense (Cranfield)")
    print("=" * 80)
    all_summaries = []
    for ds in args.datasets:
        all_summaries.append(run_dataset(ds, args.M, args.K, args.n_clusters, args.keep_clusters))
    with open(OUT_ROOT / "all_summaries.json", "w", encoding="utf-8") as f:
        json.dump(all_summaries, f, indent=2, ensure_ascii=False)
    print(f"saved: {OUT_ROOT / 'all_summaries.json'}")


if __name__ == "__main__":
    main()
