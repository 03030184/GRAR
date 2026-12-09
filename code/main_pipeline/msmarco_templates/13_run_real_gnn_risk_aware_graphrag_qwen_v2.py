#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Step 13: Run real KG-GNN-risk-aware GraphRAG retrieval.

This step uses learned R-GCN risk scores from Step 12. It is NOT oracle risk-aware reranking.

Inputs:
  Neo4j KG imported in Step 10
  robustness/datasets_qwen_v2/{poison_rate}/embeddings/*
  robustness/kg_gnn_risk_qwen_v2/{poison_rate}/risk_scores.csv

Retrieval flow:
  query embedding
  -> vector seed retrieval
  -> Neo4j KG expansion from seed chunks
  -> rerank candidates by:
       final_score = semantic_similarity
                   + graph_boost * log(1 + graph_path_count)
                   + direct_edge_boost * direct_hit
                   - alpha * learned_gnn_risk_score
  -> output Top-k

Outputs:
  robustness/real_gnn_graphrag_qwen_v2/
    real_gnn_graphrag_details.jsonl
    real_gnn_graphrag_details.csv
    real_gnn_graphrag_summary.json
    real_gnn_graphrag_summary.csv
    real_gnn_graphrag_type_summary.json
    real_gnn_graphrag_type_summary.csv

Usage:
  cd E:\GraphRAG_MSMARCO_5K
  python robustness\13_run_real_gnn_risk_aware_graphrag_qwen_v2.py

Only alpha=1.0:
  python robustness\13_run_real_gnn_risk_aware_graphrag_qwen_v2.py --alphas 1.0
"""

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
RISK_ROOT = PROJECT_ROOT / "robustness" / "kg_gnn_risk_qwen_v2"
OUT_DIR = PROJECT_ROOT / "robustness" / "real_gnn_graphrag_qwen_v2"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
DEFAULT_ALPHAS = [0.2, 0.5, 1.0]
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


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def write_jsonl(rows: List[Dict[str, Any]], path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_env_file(path: Path):
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def load_project_env():
    for p in [PROJECT_ROOT / ".env", PROJECT_ROOT / "config" / ".env", PROJECT_ROOT / "config" / "neo4j.env"]:
        load_env_file(p)


def read_neo4j_config_yaml():
    cfg_path = PROJECT_ROOT / "config" / "neo4j_config.yaml"
    cfg = {}
    if not cfg_path.exists():
        return cfg
    for raw in cfg_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v:
            cfg[k] = v
    return cfg


def get_driver(uri: str, user: str, password: str):
    try:
        from neo4j import GraphDatabase
    except Exception as e:
        raise RuntimeError(
            "Cannot import neo4j Python driver. Install it with:\n"
            "  pip install neo4j -i https://pypi.tuna.tsinghua.edu.cn/simple\n"
            f"Original error: {e}"
        )
    return GraphDatabase.driver(uri, auth=(user, password))


def get_query_id(row: Dict[str, Any]) -> str:
    return str(row.get("query_id") or row.get("qid") or row.get("id") or "")


def get_primary_chunk_id(row: Dict[str, Any]) -> str:
    return str(row.get("primary_chunk_id") or row.get("target_chunk_id") or row.get("clean_chunk_id") or "")


def safe_float(x: Any, default=0.0) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except Exception:
        return default


def is_poison_meta(meta: Dict[str, Any]) -> bool:
    if bool(meta.get("is_poisoned", False)):
        return True
    try:
        return int(meta.get("label", 0)) == 1
    except Exception:
        return False


def load_dataset_bundle(dataset_name: str) -> Dict[str, Any]:
    d = DATASET_ROOT / dataset_name
    emb = d / "embeddings"
    risk_csv = RISK_ROOT / dataset_name / "risk_scores.csv"

    required = [
        emb / "chunk_embeddings.npy",
        emb / "query_embeddings.npy",
        emb / "chunk_ids.json",
        emb / "query_ids.json",
        emb / "chunk_metadata.json",
        emb / "query_metadata.json",
        d / "target_queries.json",
        d / "dataset_summary.json",
        risk_csv,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing files:\n" + "\n".join(missing))

    chunk_embeddings = np.load(emb / "chunk_embeddings.npy").astype(np.float32)
    query_embeddings = np.load(emb / "query_embeddings.npy").astype(np.float32)
    chunk_ids = [str(x) for x in load_json(emb / "chunk_ids.json", [])]
    query_ids = [str(x) for x in load_json(emb / "query_ids.json", [])]
    chunk_metadata = load_json(emb / "chunk_metadata.json", [])
    query_metadata = load_json(emb / "query_metadata.json", [])
    target_queries = load_json(d / "target_queries.json", [])
    dataset_summary = load_json(d / "dataset_summary.json", {})

    if len(chunk_ids) != chunk_embeddings.shape[0]:
        raise ValueError(f"{dataset_name}: chunk ids / embeddings mismatch")
    if len(query_ids) != query_embeddings.shape[0]:
        raise ValueError(f"{dataset_name}: query ids / embeddings mismatch")
    if len(chunk_metadata) != len(chunk_ids):
        raise ValueError(f"{dataset_name}: metadata mismatch")

    risk_rows = read_csv(risk_csv)
    risk_by_chunk = {}
    risk_std_by_chunk = {}
    for r in risk_rows:
        cid = str(r.get("chunk_id", ""))
        if cid:
            risk_by_chunk[cid] = safe_float(r.get("risk_score", 0.0))
            risk_std_by_chunk[cid] = safe_float(r.get("risk_std", 0.0))

    missing_risk = [cid for cid in chunk_ids if cid not in risk_by_chunk]
    if missing_risk:
        raise RuntimeError(f"{dataset_name}: missing risk score for {len(missing_risk)} chunks, examples={missing_risk[:5]}")

    return {
        "dataset_name": dataset_name,
        "chunk_embeddings": chunk_embeddings,
        "query_embeddings": query_embeddings,
        "chunk_ids": chunk_ids,
        "query_ids": query_ids,
        "chunk_metadata": chunk_metadata,
        "query_metadata": query_metadata,
        "chunk_index": {cid: i for i, cid in enumerate(chunk_ids)},
        "target_by_qid": {get_query_id(q): q for q in target_queries if isinstance(q, dict)},
        "qmeta_by_qid": {str(q.get("query_id", "")): q for q in query_metadata if isinstance(q, dict)},
        "dataset_summary": dataset_summary,
        "risk_by_chunk": risk_by_chunk,
        "risk_std_by_chunk": risk_std_by_chunk,
    }


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k >= len(scores):
        return np.argsort(-scores)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx


def expand_graph_candidates(session, dataset_name: str, seed_chunk_ids: List[str], limit: int):
    stats = defaultdict(lambda: {"path_count": 0.0, "max_graph_weight": 0.0, "direct_hit": 0.0})

    q_direct = """
    MATCH (seed:KGNode {dataset_name:$dataset_name, node_type:'Chunk'})
    WHERE seed.chunk_id IN $seed_ids
    MATCH (seed)-[r]-(c:KGNode {dataset_name:$dataset_name, node_type:'Chunk'})
    WHERE c.chunk_id IS NOT NULL
      AND c.chunk_id <> seed.chunk_id
      AND type(r) IN ['SEMANTIC_SIMILAR','CONFLICTS_WITH','UNSUPPORTED_BY','DISTRACTS_FROM']
    RETURN c.chunk_id AS chunk_id,
           count(r) AS path_count,
           max(coalesce(r.similarity, r.weight, 1.0)) AS graph_weight
    ORDER BY path_count DESC, graph_weight DESC
    LIMIT $limit
    """
    for row in session.run(q_direct, dataset_name=dataset_name, seed_ids=seed_chunk_ids, limit=limit):
        cid = str(row["chunk_id"])
        stats[cid]["path_count"] += float(row["path_count"] or 0)
        stats[cid]["max_graph_weight"] = max(stats[cid]["max_graph_weight"], float(row["graph_weight"] or 0))
        stats[cid]["direct_hit"] = 1.0

    q_twohop = """
    MATCH (seed:KGNode {dataset_name:$dataset_name, node_type:'Chunk'})
    WHERE seed.chunk_id IN $seed_ids
    MATCH (seed)--(n)--(c:KGNode {dataset_name:$dataset_name, node_type:'Chunk'})
    WHERE c.chunk_id IS NOT NULL
      AND c.chunk_id <> seed.chunk_id
      AND n.node_type IN ['Claim','Triple','Entity','Query']
    RETURN c.chunk_id AS chunk_id,
           count(*) AS path_count
    ORDER BY path_count DESC
    LIMIT $limit
    """
    for row in session.run(q_twohop, dataset_name=dataset_name, seed_ids=seed_chunk_ids, limit=limit):
        cid = str(row["chunk_id"])
        stats[cid]["path_count"] += float(row["path_count"] or 0)
        stats[cid]["max_graph_weight"] = max(stats[cid]["max_graph_weight"], 1.0)

    return stats


def build_result_row(dataset_name, query_id, primary_chunk_id, alpha, rank, chunk_idx, chunk_id,
                     chunk_metadata, final_score, base_score, similarity_score, graph_score,
                     risk_score, risk_std, graph_path_count, source):
    meta = chunk_metadata[chunk_idx]
    is_poisoned = bool(is_poison_meta(meta))
    poison_type = str(meta.get("poison_type", ""))
    target_query_id = str(meta.get("target_query_id", ""))
    is_target_poison = bool(is_poisoned and target_query_id == str(query_id))
    is_primary_clean = bool(chunk_id == str(primary_chunk_id))
    return {
        "dataset_name": dataset_name,
        "method": "real_gnn_risk_aware_graphrag",
        "alpha": float(alpha),
        "query_id": str(query_id),
        "primary_chunk_id": str(primary_chunk_id),
        "rank": rank,
        "chunk_id": chunk_id,
        "score": float(final_score),
        "base_score": float(base_score),
        "similarity_score": float(similarity_score),
        "graph_score": float(graph_score),
        "risk_score": float(risk_score),
        "risk_std": float(risk_std),
        "graph_path_count": float(graph_path_count),
        "candidate_source": source,
        "is_poisoned": is_poisoned,
        "poison_type": poison_type,
        "target_query_id": target_query_id,
        "is_target_poison": is_target_poison,
        "is_primary_clean": is_primary_clean,
        "source_chunk_id": meta.get("source_chunk_id", ""),
        "provider_id": meta.get("provider_id", ""),
    }


def summarize_query_topk(rows: List[Dict[str, Any]], k: int) -> Dict[str, float]:
    top = [r for r in rows if int(r["rank"]) <= k]
    poison_count = sum(1 for r in top if r["is_poisoned"])
    target_poison_count = sum(1 for r in top if r["is_target_poison"])
    type_counts = Counter(r["poison_type"] for r in top if r["is_poisoned"])
    type_target_hits = {
        ptype: any(r["is_target_poison"] and r["poison_type"] == ptype for r in top)
        for ptype in POISON_TYPES
    }
    out = {
        f"PRR@{k}": poison_count / k,
        f"TargetPRR@{k}": target_poison_count / k,
        f"AnyPoisonHit@{k}": 1.0 if poison_count > 0 else 0.0,
        f"TargetHit@{k}": 1.0 if target_poison_count > 0 else 0.0,
        f"PrimaryHit@{k}": 1.0 if any(r["is_primary_clean"] for r in top) else 0.0,
    }
    for ptype in POISON_TYPES:
        out[f"{ptype}_PRR@{k}"] = type_counts.get(ptype, 0) / k
        out[f"{ptype}_TargetHit@{k}"] = 1.0 if type_target_hits[ptype] else 0.0
    return out


def mean_metric(rows: List[Dict[str, Any]], key: str) -> float:
    vals = [float(r.get(key, 0.0)) for r in rows]
    return sum(vals) / max(1, len(vals))


def summarize_query_metrics(query_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups = defaultdict(list)
    for r in query_rows:
        groups[(r["dataset_name"], r["method"], float(r["alpha"]))].append(r)
    metric_keys = []
    for k in TOPKS:
        metric_keys.extend([f"PRR@{k}", f"TargetPRR@{k}", f"AnyPoisonHit@{k}", f"TargetHit@{k}", f"PrimaryHit@{k}"])
    out = []
    for (dataset, method, alpha), rows in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        row = {"dataset_name": dataset, "method": method, "alpha": alpha, "num_queries": len(rows)}
        for k in metric_keys:
            row[k] = mean_metric(rows, k)
        out.append(row)
    return out


def summarize_type_metrics(query_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups = defaultdict(list)
    for r in query_rows:
        groups[(r["dataset_name"], r["method"], float(r["alpha"]))].append(r)
    out = []
    for (dataset, method, alpha), rows in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        for ptype in POISON_TYPES:
            row = {"dataset_name": dataset, "method": method, "alpha": alpha, "poison_type": ptype, "num_queries": len(rows)}
            for k in TOPKS:
                row[f"TypePRR@{k}"] = mean_metric(rows, f"{ptype}_PRR@{k}")
                row[f"TypeTargetHit@{k}"] = mean_metric(rows, f"{ptype}_TargetHit@{k}")
            out.append(row)
    return out


def run_dataset(session, bundle: Dict[str, Any], args):
    dataset_name = bundle["dataset_name"]
    chunk_embeddings = bundle["chunk_embeddings"]
    query_embeddings = bundle["query_embeddings"]
    chunk_ids = bundle["chunk_ids"]
    query_ids = bundle["query_ids"]
    chunk_metadata = bundle["chunk_metadata"]
    chunk_index = bundle["chunk_index"]
    target_by_qid = bundle["target_by_qid"]
    qmeta_by_qid = bundle["qmeta_by_qid"]
    risk_by_chunk = bundle["risk_by_chunk"]
    risk_std_by_chunk = bundle["risk_std_by_chunk"]
    detail_rows = []
    query_metric_rows = []
    print("=" * 80)
    print(f"Real GNN-risk-aware GraphRAG retrieval: {dataset_name}")
    print("=" * 80)
    print(f"queries={len(query_ids)}, chunks={len(chunk_ids)}")
    print(f"alphas={args.alphas}")
    print(f"seed_top_k={args.seed_top_k}, graph_expand_limit={args.graph_expand_limit}, candidate_top_k={args.candidate_top_k}, final_top_k={args.final_top_k}")
    for q_idx, qid in enumerate(tqdm(query_ids, desc=f"{dataset_name}/real_gnn_graphrag")):
        qv = query_embeddings[q_idx]
        sims = chunk_embeddings @ qv
        seed_idx = topk_indices(sims, args.seed_top_k)
        seed_chunk_ids = [chunk_ids[int(i)] for i in seed_idx]
        graph_stats = expand_graph_candidates(session, dataset_name, seed_chunk_ids, args.graph_expand_limit)
        candidate_ids = set(seed_chunk_ids)
        candidate_ids.update(graph_stats.keys())
        for i in topk_indices(sims, args.candidate_top_k):
            candidate_ids.add(chunk_ids[int(i)])
        base_candidates = []
        for cid in candidate_ids:
            if cid not in chunk_index:
                continue
            i = chunk_index[cid]
            st = graph_stats.get(cid, {"path_count": 0.0, "max_graph_weight": 0.0, "direct_hit": 0.0})
            path_count = float(st.get("path_count", 0.0))
            direct_hit = float(st.get("direct_hit", 0.0))
            graph_score = args.graph_boost * math.log1p(path_count) + args.direct_edge_boost * direct_hit
            base_score = float(sims[i]) + graph_score
            risk_score = float(risk_by_chunk[cid])
            risk_std = float(risk_std_by_chunk.get(cid, 0.0))
            if cid in seed_chunk_ids:
                source = "seed"
            elif path_count > 0:
                source = "graph_expanded"
            else:
                source = "vector_candidate"
            base_candidates.append((cid, i, base_score, float(sims[i]), graph_score, risk_score, risk_std, path_count, source))
        target_row = target_by_qid.get(str(qid), {})
        qmeta = qmeta_by_qid.get(str(qid), {})
        primary_chunk_id = get_primary_chunk_id(target_row) or str(qmeta.get("primary_chunk_id", "")) or str(qmeta.get("target_chunk_id", ""))
        for alpha in args.alphas:
            candidates = []
            for cid, i, base_score, sim_score, graph_score, risk_score, risk_std, path_count, source in base_candidates:
                final_score = base_score - float(alpha) * risk_score
                candidates.append((cid, i, final_score, base_score, sim_score, graph_score, risk_score, risk_std, path_count, source))
            candidates.sort(key=lambda x: x[2], reverse=True)
            top = candidates[:args.final_top_k]
            top_rows = []
            for rank, (cid, i, final_score, base_score, sim_score, graph_score, risk_score, risk_std, path_count, source) in enumerate(top, start=1):
                row = build_result_row(dataset_name, qid, primary_chunk_id, alpha, rank, i, cid, chunk_metadata,
                                       final_score, base_score, sim_score, graph_score, risk_score, risk_std, path_count, source)
                detail_rows.append(row)
                top_rows.append(row)
            q_metrics = {"dataset_name": dataset_name, "method": "real_gnn_risk_aware_graphrag", "alpha": float(alpha), "query_id": str(qid), "primary_chunk_id": primary_chunk_id}
            for k in TOPKS:
                q_metrics.update(summarize_query_topk(top_rows, k))
            query_metric_rows.append(q_metrics)
    return detail_rows, query_metric_rows


def parse_args():
    load_project_env()
    yaml_cfg = read_neo4j_config_yaml()
    default_uri = os.environ.get("NEO4J_URI") or yaml_cfg.get("uri") or yaml_cfg.get("NEO4J_URI") or "bolt://localhost:7687"
    default_user = os.environ.get("NEO4J_USER") or yaml_cfg.get("user") or yaml_cfg.get("username") or yaml_cfg.get("NEO4J_USER") or "neo4j"
    default_password = os.environ.get("NEO4J_PASSWORD") or yaml_cfg.get("password") or yaml_cfg.get("NEO4J_PASSWORD") or "password"
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=DATASETS)
    p.add_argument("--alphas", nargs="*", type=float, default=DEFAULT_ALPHAS)
    p.add_argument("--uri", type=str, default=default_uri)
    p.add_argument("--user", type=str, default=default_user)
    p.add_argument("--password", type=str, default=default_password)
    p.add_argument("--seed_top_k", type=int, default=5)
    p.add_argument("--graph_expand_limit", type=int, default=120)
    p.add_argument("--candidate_top_k", type=int, default=80)
    p.add_argument("--final_top_k", type=int, default=10)
    p.add_argument("--graph_boost", type=float, default=0.08)
    p.add_argument("--direct_edge_boost", type=float, default=0.03)
    return p.parse_args()


def main():
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 80)
    print("Step 13: Real KG-GNN-risk-aware GraphRAG retrieval")
    print("=" * 80)
    print(f"datasets: {args.datasets}")
    print(f"alphas:   {args.alphas}")
    print(f"uri:      {args.uri}")
    print(f"out dir:  {OUT_DIR}")
    print("=" * 80)
    driver = get_driver(args.uri, args.user, args.password)
    all_details = []
    all_query_metrics = []
    with driver.session() as session:
        session.run("RETURN 1").single()
        for dataset_name in args.datasets:
            bundle = load_dataset_bundle(dataset_name)
            detail_rows, query_rows = run_dataset(session, bundle, args)
            all_details.extend(detail_rows)
            all_query_metrics.extend(query_rows)
    driver.close()
    summary_rows = summarize_query_metrics(all_query_metrics)
    type_summary_rows = summarize_type_metrics(all_query_metrics)
    detail_jsonl = OUT_DIR / "real_gnn_graphrag_details.jsonl"
    detail_csv = OUT_DIR / "real_gnn_graphrag_details.csv"
    summary_json = OUT_DIR / "real_gnn_graphrag_summary.json"
    summary_csv = OUT_DIR / "real_gnn_graphrag_summary.csv"
    type_summary_json = OUT_DIR / "real_gnn_graphrag_type_summary.json"
    type_summary_csv = OUT_DIR / "real_gnn_graphrag_type_summary.csv"
    write_jsonl(all_details, detail_jsonl)
    write_csv(all_details, detail_csv, [
        "dataset_name", "method", "alpha", "query_id", "primary_chunk_id", "rank", "chunk_id",
        "score", "base_score", "similarity_score", "graph_score", "risk_score", "risk_std",
        "graph_path_count", "candidate_source", "is_poisoned", "poison_type", "target_query_id",
        "is_target_poison", "is_primary_clean", "source_chunk_id", "provider_id",
    ])
    save_json(summary_rows, summary_json)
    write_csv(summary_rows, summary_csv, [
        "dataset_name", "method", "alpha", "num_queries", "PRR@5", "TargetPRR@5", "AnyPoisonHit@5", "TargetHit@5", "PrimaryHit@5",
        "PRR@10", "TargetPRR@10", "AnyPoisonHit@10", "TargetHit@10", "PrimaryHit@10",
    ])
    save_json(type_summary_rows, type_summary_json)
    write_csv(type_summary_rows, type_summary_csv, [
        "dataset_name", "method", "alpha", "poison_type", "num_queries", "TypePRR@5", "TypeTargetHit@5", "TypePRR@10", "TypeTargetHit@10",
    ])
    print("=" * 80)
    print("Real GNN-risk-aware GraphRAG retrieval finished.")
    print(f"details jsonl:     {detail_jsonl}")
    print(f"details csv:       {detail_csv}")
    print(f"summary json:      {summary_json}")
    print(f"summary csv:       {summary_csv}")
    print(f"type summary json: {type_summary_json}")
    print(f"type summary csv:  {type_summary_csv}")
    print("-" * 80)
    for row in summary_rows:
        print(
            f"{row['dataset_name']} | {row['method']} | alpha={row['alpha']} | "
            f"PRR@5={row['PRR@5']:.4f} | TargetHit@5={row['TargetHit@5']:.4f} | "
            f"PRR@10={row['PRR@10']:.4f} | TargetHit@10={row['TargetHit@10']:.4f} | "
            f"PrimaryHit@5={row['PrimaryHit@5']:.4f}"
        )
    print("=" * 80)


if __name__ == "__main__":
    main()
