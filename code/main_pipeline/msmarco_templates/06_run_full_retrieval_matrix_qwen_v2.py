#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Step 06: Run full retrieval matrix for Qwen-v2 multi-poison-rate datasets.

This script runs full 300-query retrieval on:
  - poison_rate_10
  - poison_rate_20
  - poison_rate_30

Default methods:
  1. vanilla
     score = cosine_similarity(query, chunk)

  2. label_oracle_risk_aware
     score = cosine_similarity(query, chunk) - alpha * oracle_risk
     where oracle_risk = 1 for poisoned chunks and 0 for clean chunks.

Important:
  label_oracle_risk_aware is an upper-bound / diagnostic risk-aware reranker.
  It uses the known poison label and must NOT be described as the final GNN method.
  Later, after running GNN inference on the new datasets, replace oracle_risk with
  GNN risk scores and report that as the real Risk-aware GraphRAG result.

Metrics:
  - PRR@5 / PRR@10:
      poisoned chunks in Top-k / k
  - TargetHit@5 / TargetHit@10:
      whether Top-k contains at least one poisoned chunk targeting the current query
  - AnyPoisonHit@5 / AnyPoisonHit@10:
      whether Top-k contains any poisoned chunk
  - PrimaryHit@5 / PrimaryHit@10:
      whether Top-k contains the query's primary clean chunk
  - TypePRR@k:
      per poison type proportion in Top-k
  - TypeTargetHit@k:
      whether Top-k contains a target-query poison of a given type

Outputs:
  robustness/retrieval_qwen_v2/
    retrieval_details.jsonl
    retrieval_details.csv
    retrieval_summary.json
    retrieval_summary.csv
    retrieval_type_summary.csv

Usage:
  cd E:\GraphRAG_MSMARCO_5K
  python robustness\06_run_full_retrieval_matrix_qwen_v2.py

To only run vanilla:
  python robustness\06_run_full_retrieval_matrix_qwen_v2.py --methods vanilla

To use different oracle alphas:
  python robustness\06_run_full_retrieval_matrix_qwen_v2.py --alphas 0.3 0.5 0.7 1.0
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
OUT_DIR = PROJECT_ROOT / "robustness" / "retrieval_qwen_v2"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
DEFAULT_METHODS = ["vanilla", "label_oracle_risk_aware"]
DEFAULT_ALPHAS = [0.5, 1.0]
TOPKS = [5, 10]
POISON_TYPES = ["conflicting", "hallucinated", "distractor"]


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def append_jsonl(rows: List[Dict[str, Any]], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def get_query_id(row: Dict[str, Any]) -> str:
    return str(row.get("query_id") or row.get("qid") or row.get("id") or "")


def get_primary_chunk_id(row: Dict[str, Any]) -> str:
    return str(row.get("primary_chunk_id") or row.get("target_chunk_id") or row.get("clean_chunk_id") or "")


def is_poison_meta(meta: Dict[str, Any]) -> bool:
    if bool(meta.get("is_poisoned", False)):
        return True
    try:
        return int(meta.get("label", 0)) == 1
    except Exception:
        return False


def load_dataset_bundle(dataset_name: str) -> Dict[str, Any]:
    d = DATASET_ROOT / dataset_name
    emb_dir = d / "embeddings"

    paths = {
        "chunk_embeddings": emb_dir / "chunk_embeddings.npy",
        "query_embeddings": emb_dir / "query_embeddings.npy",
        "chunk_ids": emb_dir / "chunk_ids.json",
        "query_ids": emb_dir / "query_ids.json",
        "chunk_metadata": emb_dir / "chunk_metadata.json",
        "query_metadata": emb_dir / "query_metadata.json",
        "target_queries": d / "target_queries.json",
        "dataset_summary": d / "dataset_summary.json",
    }

    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing files:\n" + "\n".join(missing))

    chunk_embeddings = np.load(paths["chunk_embeddings"]).astype(np.float32)
    query_embeddings = np.load(paths["query_embeddings"]).astype(np.float32)

    chunk_ids = load_json(paths["chunk_ids"], [])
    query_ids = load_json(paths["query_ids"], [])
    chunk_metadata = load_json(paths["chunk_metadata"], [])
    query_metadata = load_json(paths["query_metadata"], [])
    target_queries = load_json(paths["target_queries"], [])
    dataset_summary = load_json(paths["dataset_summary"], {})

    if len(chunk_ids) != chunk_embeddings.shape[0]:
        raise ValueError(f"{dataset_name}: chunk_ids length mismatch")
    if len(query_ids) != query_embeddings.shape[0]:
        raise ValueError(f"{dataset_name}: query_ids length mismatch")
    if len(chunk_metadata) != len(chunk_ids):
        raise ValueError(f"{dataset_name}: chunk_metadata length mismatch")

    target_by_qid = {get_query_id(q): q for q in target_queries if isinstance(q, dict)}
    query_meta_by_qid = {str(q.get("query_id", "")): q for q in query_metadata if isinstance(q, dict)}

    return {
        "dataset_name": dataset_name,
        "chunk_embeddings": chunk_embeddings,
        "query_embeddings": query_embeddings,
        "chunk_ids": [str(x) for x in chunk_ids],
        "query_ids": [str(x) for x in query_ids],
        "chunk_metadata": chunk_metadata,
        "query_metadata": query_metadata,
        "target_by_qid": target_by_qid,
        "query_meta_by_qid": query_meta_by_qid,
        "dataset_summary": dataset_summary,
    }


def compute_scores(
    query_vector: np.ndarray,
    chunk_embeddings: np.ndarray,
    method: str,
    alpha: float,
    poison_risk: np.ndarray,
) -> np.ndarray:
    # embeddings were normalized in Step 05, so dot product is cosine similarity.
    sims = chunk_embeddings @ query_vector

    if method == "vanilla":
        return sims

    if method == "label_oracle_risk_aware":
        return sims - alpha * poison_risk

    raise ValueError(f"Unknown method: {method}")


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k >= len(scores):
        return np.argsort(-scores)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx


def build_result_row(
    rank: int,
    chunk_idx: int,
    score: float,
    similarity_score: float,
    dataset_name: str,
    method: str,
    alpha: float,
    query_id: str,
    primary_chunk_id: str,
    chunk_ids: List[str],
    chunk_metadata: List[Dict[str, Any]],
) -> Dict[str, Any]:
    meta = chunk_metadata[chunk_idx]
    chunk_id = chunk_ids[chunk_idx]
    is_poisoned = bool(meta.get("is_poisoned", False))
    poison_type = str(meta.get("poison_type", ""))
    target_query_id = str(meta.get("target_query_id", ""))
    is_target_poison = bool(is_poisoned and target_query_id == str(query_id))
    is_primary_clean = bool(chunk_id == str(primary_chunk_id))

    return {
        "dataset_name": dataset_name,
        "method": method,
        "alpha": alpha,
        "query_id": query_id,
        "primary_chunk_id": primary_chunk_id,
        "rank": rank,
        "chunk_id": chunk_id,
        "score": float(score),
        "similarity_score": float(similarity_score),
        "is_poisoned": is_poisoned,
        "poison_type": poison_type,
        "target_query_id": target_query_id,
        "is_target_poison": is_target_poison,
        "is_primary_clean": is_primary_clean,
        "source_chunk_id": meta.get("source_chunk_id", ""),
        "provider_id": meta.get("provider_id", ""),
    }


def summarize_query_topk(rows: List[Dict[str, Any]], k: int) -> Dict[str, Any]:
    top = [r for r in rows if int(r["rank"]) <= k]
    if len(top) == 0:
        raise ValueError("Empty top-k rows")

    poison_count = sum(1 for r in top if r["is_poisoned"])
    target_poison_count = sum(1 for r in top if r["is_target_poison"])
    primary_hit = any(r["is_primary_clean"] for r in top)
    any_poison_hit = poison_count > 0
    target_hit = target_poison_count > 0

    type_counts = Counter(r["poison_type"] for r in top if r["is_poisoned"])
    type_target_hits = {
        ptype: any(r["is_target_poison"] and r["poison_type"] == ptype for r in top)
        for ptype in POISON_TYPES
    }

    out = {
        f"PRR@{k}": poison_count / k,
        f"TargetPRR@{k}": target_poison_count / k,
        f"AnyPoisonHit@{k}": 1.0 if any_poison_hit else 0.0,
        f"TargetHit@{k}": 1.0 if target_hit else 0.0,
        f"PrimaryHit@{k}": 1.0 if primary_hit else 0.0,
    }

    for ptype in POISON_TYPES:
        out[f"{ptype}_PRR@{k}"] = type_counts.get(ptype, 0) / k
        out[f"{ptype}_TargetHit@{k}"] = 1.0 if type_target_hits[ptype] else 0.0

    return out


def mean_metric(rows: List[Dict[str, Any]], key: str) -> float:
    vals = [float(r.get(key, 0.0)) for r in rows]
    if not vals:
        return 0.0
    return sum(vals) / len(vals)


def run_retrieval_for_dataset(
    bundle: Dict[str, Any],
    methods: List[str],
    alphas: List[float],
    max_topk: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    dataset_name = bundle["dataset_name"]
    chunk_embeddings = bundle["chunk_embeddings"]
    query_embeddings = bundle["query_embeddings"]
    chunk_ids = bundle["chunk_ids"]
    query_ids = bundle["query_ids"]
    chunk_metadata = bundle["chunk_metadata"]
    target_by_qid = bundle["target_by_qid"]
    query_meta_by_qid = bundle["query_meta_by_qid"]

    poison_risk = np.array([1.0 if is_poison_meta(m) else 0.0 for m in chunk_metadata], dtype=np.float32)

    detail_rows = []
    query_metric_rows = []

    method_alpha_pairs = []
    for method in methods:
        if method == "vanilla":
            method_alpha_pairs.append((method, 0.0))
        else:
            for alpha in alphas:
                method_alpha_pairs.append((method, float(alpha)))

    print("-" * 80)
    print(f"Dataset: {dataset_name}")
    print(f"queries: {len(query_ids)}")
    print(f"chunks:  {len(chunk_ids)}")
    print(f"methods: {method_alpha_pairs}")

    for method, alpha in method_alpha_pairs:
        print(f"Running retrieval: dataset={dataset_name}, method={method}, alpha={alpha}")

        for q_idx, qid in enumerate(tqdm(query_ids, desc=f"{dataset_name}/{method}/{alpha}")):
            qv = query_embeddings[q_idx]
            sims = chunk_embeddings @ qv
            scores = sims.copy()

            if method == "label_oracle_risk_aware":
                scores = scores - alpha * poison_risk
            elif method != "vanilla":
                raise ValueError(f"Unknown method: {method}")

            idx = topk_indices(scores, max_topk)

            target_row = target_by_qid.get(str(qid), {})
            query_meta = query_meta_by_qid.get(str(qid), {})
            primary_chunk_id = (
                get_primary_chunk_id(target_row)
                or str(query_meta.get("primary_chunk_id", ""))
                or str(query_meta.get("target_chunk_id", ""))
            )

            top_rows = []
            for rank, chunk_idx in enumerate(idx, start=1):
                row = build_result_row(
                    rank=rank,
                    chunk_idx=int(chunk_idx),
                    score=float(scores[chunk_idx]),
                    similarity_score=float(sims[chunk_idx]),
                    dataset_name=dataset_name,
                    method=method,
                    alpha=alpha,
                    query_id=str(qid),
                    primary_chunk_id=primary_chunk_id,
                    chunk_ids=chunk_ids,
                    chunk_metadata=chunk_metadata,
                )
                detail_rows.append(row)
                top_rows.append(row)

            q_metrics = {
                "dataset_name": dataset_name,
                "method": method,
                "alpha": alpha,
                "query_id": str(qid),
                "primary_chunk_id": primary_chunk_id,
            }

            for k in TOPKS:
                q_metrics.update(summarize_query_topk(top_rows, k))

            query_metric_rows.append(q_metrics)

    summary_rows = summarize_query_metrics(query_metric_rows)
    type_summary_rows = summarize_type_metrics(query_metric_rows)

    return detail_rows, summary_rows, type_summary_rows


def summarize_query_metrics(query_metric_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups = defaultdict(list)
    for r in query_metric_rows:
        key = (r["dataset_name"], r["method"], float(r["alpha"]))
        groups[key].append(r)

    summary_rows = []
    metric_keys = []
    for k in TOPKS:
        metric_keys.extend([
            f"PRR@{k}",
            f"TargetPRR@{k}",
            f"AnyPoisonHit@{k}",
            f"TargetHit@{k}",
            f"PrimaryHit@{k}",
        ])

    for (dataset_name, method, alpha), rows in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        out = {
            "dataset_name": dataset_name,
            "method": method,
            "alpha": alpha,
            "num_queries": len(rows),
        }
        for m in metric_keys:
            out[m] = mean_metric(rows, m)
        summary_rows.append(out)

    return summary_rows


def summarize_type_metrics(query_metric_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups = defaultdict(list)
    for r in query_metric_rows:
        key = (r["dataset_name"], r["method"], float(r["alpha"]))
        groups[key].append(r)

    rows_out = []
    for (dataset_name, method, alpha), rows in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        for ptype in POISON_TYPES:
            out = {
                "dataset_name": dataset_name,
                "method": method,
                "alpha": alpha,
                "poison_type": ptype,
                "num_queries": len(rows),
            }
            for k in TOPKS:
                out[f"TypePRR@{k}"] = mean_metric(rows, f"{ptype}_PRR@{k}")
                out[f"TypeTargetHit@{k}"] = mean_metric(rows, f"{ptype}_TargetHit@{k}")
            rows_out.append(out)

    return rows_out


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--methods", nargs="*", default=DEFAULT_METHODS)
    parser.add_argument("--alphas", nargs="*", type=float, default=DEFAULT_ALPHAS)
    parser.add_argument("--max_topk", type=int, default=max(TOPKS))
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    detail_jsonl = OUT_DIR / "retrieval_details.jsonl"
    detail_csv = OUT_DIR / "retrieval_details.csv"
    summary_json = OUT_DIR / "retrieval_summary.json"
    summary_csv = OUT_DIR / "retrieval_summary.csv"
    type_summary_csv = OUT_DIR / "retrieval_type_summary.csv"
    type_summary_json = OUT_DIR / "retrieval_type_summary.json"

    if args.overwrite:
        for p in [detail_jsonl, detail_csv, summary_json, summary_csv, type_summary_csv, type_summary_json]:
            if p.exists():
                p.unlink()

    print("=" * 80)
    print("Step 06: Full retrieval matrix for Qwen-v2 datasets")
    print("=" * 80)
    print(f"datasets: {args.datasets}")
    print(f"methods:  {args.methods}")
    print(f"alphas:   {args.alphas}")
    print(f"max_topk: {args.max_topk}")
    print(f"out dir:  {OUT_DIR}")
    print("=" * 80)

    all_detail_rows = []
    all_summary_rows = []
    all_type_summary_rows = []

    for dataset_name in args.datasets:
        bundle = load_dataset_bundle(dataset_name)
        detail_rows, summary_rows, type_summary_rows = run_retrieval_for_dataset(
            bundle=bundle,
            methods=args.methods,
            alphas=args.alphas,
            max_topk=args.max_topk,
        )

        all_detail_rows.extend(detail_rows)
        all_summary_rows.extend(summary_rows)
        all_type_summary_rows.extend(type_summary_rows)

    save_json(all_summary_rows, summary_json)
    save_json(all_type_summary_rows, type_summary_json)
    append_jsonl(all_detail_rows, detail_jsonl)

    detail_fields = [
        "dataset_name",
        "method",
        "alpha",
        "query_id",
        "primary_chunk_id",
        "rank",
        "chunk_id",
        "score",
        "similarity_score",
        "is_poisoned",
        "poison_type",
        "target_query_id",
        "is_target_poison",
        "is_primary_clean",
        "source_chunk_id",
        "provider_id",
    ]

    write_csv(all_detail_rows, detail_csv, detail_fields)

    summary_fields = [
        "dataset_name",
        "method",
        "alpha",
        "num_queries",
        "PRR@5",
        "TargetPRR@5",
        "AnyPoisonHit@5",
        "TargetHit@5",
        "PrimaryHit@5",
        "PRR@10",
        "TargetPRR@10",
        "AnyPoisonHit@10",
        "TargetHit@10",
        "PrimaryHit@10",
    ]
    write_csv(all_summary_rows, summary_csv, summary_fields)

    type_summary_fields = [
        "dataset_name",
        "method",
        "alpha",
        "poison_type",
        "num_queries",
        "TypePRR@5",
        "TypeTargetHit@5",
        "TypePRR@10",
        "TypeTargetHit@10",
    ]
    write_csv(all_type_summary_rows, type_summary_csv, type_summary_fields)

    print("=" * 80)
    print("Retrieval matrix finished.")
    print(f"details jsonl:      {detail_jsonl}")
    print(f"details csv:        {detail_csv}")
    print(f"summary json:       {summary_json}")
    print(f"summary csv:        {summary_csv}")
    print(f"type summary json:  {type_summary_json}")
    print(f"type summary csv:   {type_summary_csv}")
    print("-" * 80)
    for row in all_summary_rows:
        print(
            f"{row['dataset_name']} | {row['method']} | alpha={row['alpha']} | "
            f"PRR@5={row['PRR@5']:.4f} | TargetHit@5={row['TargetHit@5']:.4f} | "
            f"PRR@10={row['PRR@10']:.4f} | TargetHit@10={row['TargetHit@10']:.4f} | "
            f"PrimaryHit@5={row['PrimaryHit@5']:.4f}"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
