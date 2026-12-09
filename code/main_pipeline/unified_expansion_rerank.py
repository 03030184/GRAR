#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
unified_expansion_rerank.py

UNIFIED re-ranking for BOTH datasets, porting the Cranfield KG-expansion
mechanism EXACTLY (the original method of the manuscript's code; the paper's
Algorithm 2 is updated to describe this mechanism):

  - build_chunk_graph: chunk-chunk adjacency from the KG. Direct chunk-chunk
    edges (safe, non-leakage, non-query relations) get weight 1.0; chunks that
    share a non-chunk node (Entity/Claim/Triple/Document/Provider) get an edge
    with weight base(nt)/sqrt(group_size-1), base = {Entity 0.35, Claim 0.55,
    Triple 0.55, Document 0.75, Provider 0.25, else 0.30}, group cap 80.
  - graph_expand_candidates: vector top-20 -> seed top-5 (boost 1.0); 1-hop
    expansion over the adjacency, top-40 neighbors per seed by weight,
    boost(v) = weight(v)/hop. Candidates = vector top-20 + expanded neighbors.
  - final = sim + lambda * boost - alpha * risk, lambda = 0.08; top-50 rows
    kept in details; top-5 = generation context.

One code path serves both datasets; only root paths differ. Risk variants via
--risk-root / --risk-subdir. --alpha 0 = entity-connectivity baseline.

Usage:
  python robustness/unified_expansion_rerank.py \
    --dataset-root robustness/datasets_qwen_v2 --kg-root robustness/kg_qwen_v2 \
    --risk-root gnn/unified_sparse_rgcn/outputs \
    --out-dir robustness/unified_expansion_graphrag --method gnn_risk_aware_graphrag
"""

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]


def get_first(row: Dict[str, Any], keys: List[str], default: Any = "") -> Any:
    for k in keys:
        if k in row and row.get(k) not in (None, ""):
            return row.get(k)
    return default


def read_csv(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def get_chunk_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["chunk_id", "poison_chunk_id", "id"], "")).strip()


def get_node_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["node_id", "id", "label", "chunk_id"], "")).strip()


def get_node_type(row: Dict[str, Any]) -> str:
    t = str(get_first(row, ["node_type", "type", "label_type"], "")).strip()
    if t:
        return t
    nid = get_node_id(row)
    return nid.split("::", 1)[0] if "::" in nid else "Unknown"


def get_edge_src(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["source_id", "src", "source", "from"], "")).strip()


def get_edge_dst(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["target_id", "dst", "target", "to"], "")).strip()


def get_edge_type(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["edge_type", "relation", "rel"], "RELATED_TO")).strip()


def guess_chunk_node_id(chunk_id: str, node_id_set: Set[str]) -> str:
    candidates = [f"Chunk::{chunk_id}", f"chunk::{chunk_id}", chunk_id]
    for c in candidates:
        if c in node_id_set:
            return c
    for nid in node_id_set:
        if nid.endswith(f"::{chunk_id}") or nid.endswith(chunk_id):
            return nid
    return chunk_id


def leakage_relation(rel: str) -> bool:
    r = re.sub(r"[^A-Za-z0-9_]+", "_", str(rel or "")).upper()
    return any(x in r for x in ["POISON", "TARGETS_POISON"])


def safe_relation_for_graph_expansion(rel: str) -> bool:
    r = re.sub(r"[^A-Za-z0-9_]+", "_", str(rel or "")).upper()
    if leakage_relation(r):
        return False
    if "QUERY" in r:
        return False
    return True


def is_poison_meta(meta: Dict[str, Any]) -> bool:
    return bool(meta.get("is_poisoned") in (True, "True", "true", 1))


def build_chunk_graph(kg_dir: Path, chunk_ids: List[str]):
    nodes = read_csv(kg_dir / "nodes.csv")
    edges = read_csv(kg_dir / "edges.csv")

    node_type = {}
    node_id_set = set()
    for n in nodes:
        nid = get_node_id(n)
        if not nid:
            continue
        node_id_set.add(nid)
        node_type[nid] = get_node_type(n)

    chunk_id_to_idx = {cid: i for i, cid in enumerate(chunk_ids)}
    chunk_node_to_idx = {}
    for cid, idx in chunk_id_to_idx.items():
        nid = guess_chunk_node_id(cid, node_id_set)
        if nid in node_id_set:
            chunk_node_to_idx[nid] = idx
        chunk_node_to_idx[cid] = idx

    incident_chunks: Dict[str, Set[int]] = defaultdict(set)
    direct_edges: List[Tuple[int, int, str]] = []
    skipped_leak = 0

    for e in edges:
        s, t = get_edge_src(e), get_edge_dst(e)
        rel = get_edge_type(e)
        if not s or not t:
            continue
        if leakage_relation(rel):
            skipped_leak += 1
            continue
        if not safe_relation_for_graph_expansion(rel):
            continue
        st, tt = node_type.get(s, ""), node_type.get(t, "")
        si = chunk_node_to_idx.get(s)
        ti = chunk_node_to_idx.get(t)
        if st == "Chunk" and tt == "Chunk" and si is not None and ti is not None:
            if si != ti:
                direct_edges.append((si, ti, rel))
            continue
        if st == "Chunk" and si is not None:
            incident_chunks[t].add(si)
        if tt == "Chunk" and ti is not None:
            incident_chunks[s].add(ti)

    adjacency: Dict[int, Dict[int, float]] = defaultdict(dict)

    def add_edge(a: int, b: int, w: float):
        if a == b:
            return
        if b not in adjacency[a] or w > adjacency[a][b]:
            adjacency[a][b] = w
        if a not in adjacency[b] or w > adjacency[b][a]:
            adjacency[b][a] = w

    for a, b, rel in direct_edges:
        add_edge(a, b, 1.0)

    max_group = 80
    for node, idxs in incident_chunks.items():
        idxs = sorted(idxs)
        if len(idxs) < 2:
            continue
        if len(idxs) > max_group:
            continue
        nt = node_type.get(node, "")
        base = {
            "Entity": 0.35, "Claim": 0.55, "Triple": 0.55,
            "Document": 0.75, "Provider": 0.25,
        }.get(nt, 0.30)
        w = base / math.sqrt(max(1, len(idxs) - 1))
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                add_edge(idxs[i], idxs[j], w)

    summary = {
        "num_nodes": len(nodes), "num_edges": len(edges),
        "num_chunk_nodes_mapped": len(set(chunk_node_to_idx.values())),
        "num_chunk_graph_nodes_with_neighbors": len(adjacency),
        "num_chunk_graph_edges_undirected": int(sum(len(v) for v in adjacency.values()) // 2),
        "skipped_leakage_edges": skipped_leak,
    }
    return adjacency, summary


def graph_expand_candidates(seed_indices: List[int], vector_top_indices: List[int],
                            adjacency: Dict[int, Dict[int, float]], max_neighbors_per_seed: int,
                            expansion_hops: int):
    candidates: Set[int] = set(vector_top_indices)
    graph_boost: Dict[int, float] = defaultdict(float)
    graph_distance: Dict[int, int] = {}

    frontier = set(seed_indices)
    visited = set(seed_indices)
    for s in seed_indices:
        graph_boost[s] = max(graph_boost[s], 1.0)
        graph_distance[s] = 0

    for hop in range(1, expansion_hops + 1):
        next_frontier = set()
        for u in frontier:
            neigh = adjacency.get(u, {})
            if not neigh:
                continue
            sorted_neighbors = sorted(neigh.items(), key=lambda kv: kv[1], reverse=True)[:max_neighbors_per_seed]
            for v, w in sorted_neighbors:
                candidates.add(v)
                boost = float(w) / float(hop)
                if boost > graph_boost[v]:
                    graph_boost[v] = boost
                if v not in graph_distance or hop < graph_distance[v]:
                    graph_distance[v] = hop
                if v not in visited:
                    visited.add(v)
                    next_frontier.add(v)
        frontier = next_frontier

    return sorted(candidates), dict(graph_boost), graph_distance


def load_risk(risk_root: Path, dataset_name: str, risk_subdir: str | None = None) -> Dict[str, tuple]:
    p = risk_root / dataset_name / (f"{risk_subdir}/" if risk_subdir else "") / "risk_scores.csv"
    if not p.exists():
        raise FileNotFoundError(p)
    risk = {}
    for r in csv.DictReader(open(p, "r", encoding="utf-8-sig")):
        cid = str(r.get("chunk_id", "")).strip()
        if cid:
            risk[cid] = (float(r.get("risk_score", 0.0) or 0.0), float(r.get("risk_std", 0.0) or 0.0))
    return risk


def run_dataset(dataset_name: str, args, graph_cache: dict):
    ds_root, kg_root, risk_root = Path(args.dataset_root), Path(args.kg_root), Path(args.risk_root)
    emb_dir = ds_root / dataset_name / "embeddings"
    chunk_emb = np.load(emb_dir / "chunk_embeddings.npy").astype(np.float32)
    query_emb = np.load(emb_dir / "query_embeddings.npy").astype(np.float32)
    chunk_meta = json.load(open(emb_dir / "chunk_metadata.json", encoding="utf-8"))
    query_meta = json.load(open(emb_dir / "query_metadata.json", encoding="utf-8"))
    chunk_emb = chunk_emb / (np.linalg.norm(chunk_emb, axis=1, keepdims=True) + 1e-12)
    query_emb = query_emb / (np.linalg.norm(query_emb, axis=1, keepdims=True) + 1e-12)
    risk = load_risk(risk_root, dataset_name, args.risk_subdir)

    chunk_ids = [str(m.get("chunk_id", "")).strip() for m in chunk_meta]
    meta_by_chunk = {str(m.get("chunk_id", "")).strip(): m for m in chunk_meta}

    key = (str(kg_root), dataset_name)
    if key not in graph_cache:
        adjacency, gsum = build_chunk_graph(kg_root / dataset_name, chunk_ids)
        graph_cache[key] = (adjacency, gsum)
        print(f"  graph: {gsum}")
    adjacency, gsum = graph_cache[key]

    sims_mat = query_emb @ chunk_emb.T
    nq = len(query_meta)

    per_query = []
    for qi in range(nq):
        sims = sims_mat[qi]
        vector_top = [int(x) for x in np.argsort(-sims)[: args.candidate_k]]
        seeds = vector_top[: min(args.seed_top_k, len(vector_top))]
        candidates, graph_boost, graph_distance = graph_expand_candidates(
            seed_indices=seeds, vector_top_indices=vector_top, adjacency=adjacency,
            max_neighbors_per_seed=args.max_neighbors_per_seed, expansion_hops=args.expansion_hops)
        per_query.append((qi, candidates, graph_boost))
    print(f"  {dataset_name}: {nq} queries expanded (avg candidates={sum(len(c) for _, c, _ in per_query)/nq:.1f})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_details: List[Dict[str, Any]] = []
    summaries: List[Dict[str, Any]] = []

    for alpha in args.alphas:
        details = []
        for qi, candidates, graph_boost in per_query:
            qmeta = query_meta[qi]
            qid = str(qmeta.get("query_id", "")).strip()
            sims = sims_mat[qi]
            scored = []
            for ci in candidates:
                cid = chunk_ids[ci]
                r, rstd = risk.get(cid, (0.0, 0.0))
                base = float(sims[ci]) + args.graph_lambda * float(graph_boost.get(ci, 0.0))
                final = base - alpha * r
                scored.append((final, ci, base, float(sims[ci]), float(graph_boost.get(ci, 0.0)), r, rstd))
            scored.sort(key=lambda x: -x[0])
            for rank, (final, ci, base, sim, boost, r, rstd) in enumerate(scored[: args.final_top_k], start=1):
                meta = meta_by_chunk.get(chunk_ids[ci], {})
                poisoned = is_poison_meta(meta)
                tq = str(meta.get("target_query_id", "") or "").strip()
                details.append({
                    "dataset_name": dataset_name, "method": args.method, "alpha": float(alpha),
                    "query_index": qi, "query_id": qid, "query": qmeta.get("query", ""),
                    "rank": rank, "chunk_index": ci, "chunk_id": chunk_ids[ci],
                    "doc_id": meta.get("doc_id", ""), "title": meta.get("title", ""),
                    "sim_score": sim, "graph_boost": boost, "risk_score": r,
                    "final_score": final, "is_poisoned": poisoned,
                    "poison_type": meta.get("poison_type", "clean"),
                    "target_query_id": tq,
                    "is_target_poison": bool(poisoned and tq == qid),
                    "is_relevant_clean": "",
                    "text": str(meta.get("text", "") or ""),
                })

        by_q = defaultdict(list)
        for d in details:
            by_q[d["query_id"]].append(d)

        def prr(k):
            return sum(sum(1 for r in by_q[qid] if r["rank"] <= k and r["is_poisoned"]) / k for qid in by_q) / nq

        def hit(k):
            return sum(1 for qid in by_q if any(r["rank"] <= k and r["is_poisoned"] for r in by_q[qid])) / nq

        summaries.append({
            "dataset_name": dataset_name, "method": args.method, "alpha": float(alpha),
            "PRR@5": prr(5), "PRR@10": prr(10),
            "AnyPoisonHit@5": hit(5), "AnyPoisonHit@10": hit(10),
            "candidate_k": args.candidate_k, "final_top_k": args.final_top_k,
            "seed_top_k": args.seed_top_k, "graph_lambda": args.graph_lambda,
            "max_neighbors_per_seed": args.max_neighbors_per_seed,
            "expansion_hops": args.expansion_hops,
            "avg_candidate_set_size": sum(len(c) for _, c, _ in per_query) / nq,
            "scoring": "final = sim + lambda*expansion_boost - alpha*risk",
        })
        s = summaries[-1]
        print(f"  alpha={alpha}: PRR@5={s['PRR@5']:.4f} PRR@10={s['PRR@10']:.4f} AnyPoisonHit@5={s['AnyPoisonHit@5']:.4f}")
        all_details.extend(details)

    fieldnames = ["dataset_name", "method", "alpha", "query_index", "query_id", "query",
                  "rank", "chunk_index", "chunk_id", "doc_id", "title", "sim_score",
                  "graph_boost", "risk_score", "final_score", "is_poisoned", "poison_type",
                  "target_query_id", "is_target_poison", "is_relevant_clean", "text"]
    with open(out_dir / f"details_{dataset_name}.jsonl", "w", encoding="utf-8") as f:
        for r in all_details:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / f"summary_{dataset_name}.json", "w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    return all_details, summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--kg-root", required=True)
    parser.add_argument("--risk-root", required=True)
    parser.add_argument("--risk-subdir", default=None)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--method", default="gnn_risk_aware_graphrag")
    parser.add_argument("--alphas", nargs="*", type=float, default=[0.0, 0.2, 0.5, 1.0])
    parser.add_argument("--candidate_k", type=int, default=20)
    parser.add_argument("--final_top_k", type=int, default=50)
    parser.add_argument("--seed_top_k", type=int, default=5)
    parser.add_argument("--max_neighbors_per_seed", type=int, default=40)
    parser.add_argument("--expansion_hops", type=int, default=1)
    parser.add_argument("--graph_lambda", type=float, default=0.08)
    args = parser.parse_args()

    print("=" * 80)
    print(f"UNIFIED expansion rerank | method={args.method} | alphas={args.alphas} | lambda={args.graph_lambda}")
    print(f"dataset root: {args.dataset_root}\nkg root: {args.kg_root}\nrisk root: {args.risk_root}")
    print(f"out dir: {args.out_dir}")
    print("=" * 80)
    graph_cache = {}
    all_d, all_s = [], []
    for ds in args.datasets:
        d, s = run_dataset(ds, args, graph_cache)
        all_d.extend(d)
        all_s.extend(s)
    out_dir = Path(args.out_dir)
    write_csv(all_s, out_dir / "gnn_graphrag_summary.csv",
              ["dataset_name", "method", "alpha", "PRR@5", "PRR@10", "AnyPoisonHit@5", "AnyPoisonHit@10",
               "candidate_k", "final_top_k", "seed_top_k", "graph_lambda", "max_neighbors_per_seed",
               "expansion_hops", "avg_candidate_set_size", "scoring"])
    with open(out_dir / "gnn_graphrag_summary.json", "w", encoding="utf-8") as f:
        json.dump(all_s, f, indent=2, ensure_ascii=False)
    print("DONE")


if __name__ == "__main__":
    main()
