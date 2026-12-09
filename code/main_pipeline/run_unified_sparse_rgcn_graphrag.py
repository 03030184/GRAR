# -*- coding: utf-8 -*-
"""
run_unified_sparse_rgcn_graphrag.py

Run Real GNN-Risk-Aware GraphRAG for Cranfield Qwen-v2 multi-poison-rate datasets.

This is the final retrieval-side defense:
  - initial dense retrieval gets vector seeds
  - KG expansion adds graph-neighbor chunks around seed chunks
  - final score uses semantic similarity + graph proximity boost - alpha * real GNN risk score
  - risk_score comes from Step 11, not oracle labels

Scoring:
  final_score(q,c) = sim(q,c) + graph_lambda * graph_boost(c) - alpha * risk_score(c)

Inputs:
  robustness/datasets_qwen_v2/{dataset}/all_chunks.json
  robustness/embeddings_qwen_v2/{dataset}/chunk_embeddings.npy
  robustness/embeddings_qwen_v2/{dataset}/query_embeddings.npy
  robustness/embeddings_qwen_v2/{dataset}/chunk_metadata.json
  robustness/embeddings_qwen_v2/{dataset}/query_metadata.json
  robustness/kg_qwen_v2/{dataset}/nodes.csv
  robustness/kg_qwen_v2/{dataset}/edges.csv
  robustness/gnn_detector_qwen_v2/{dataset}/risk_scores.csv
  data/raw/cranfield_qrels.json or cranfield_qrels_grouped.json

Outputs:
  robustness/gnn_risk_aware_graphrag_qwen_v2/gnn_graphrag_details_top50.csv
  robustness/gnn_risk_aware_graphrag_qwen_v2/gnn_graphrag_details_top50.jsonl
  robustness/gnn_risk_aware_graphrag_qwen_v2/gnn_graphrag_summary.csv
  robustness/gnn_risk_aware_graphrag_qwen_v2/gnn_graphrag_summary.json
  robustness/gnn_risk_aware_graphrag_qwen_v2/gnn_graphrag_poison_type_summary.csv
  robustness/gnn_risk_aware_graphrag_qwen_v2/gnn_graphrag_manifest.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple, Set

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
EMB_ROOT = PROJECT_ROOT / "robustness" / "embeddings_qwen_v2"
KG_ROOT = PROJECT_ROOT / "robustness" / "kg_qwen_v2"
GNN_ROOT = PROJECT_ROOT / "gnn" / "unified_sparse_rgcn" / "outputs"
OUT_ROOT = PROJECT_ROOT / "robustness" / "unified_sparse_rgcn_graphrag"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
POISON_TYPES = ["conflicting", "hallucinated", "distractor"]
TOPK_LIST = [5, 10]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: List[str] = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        fieldnames = keys
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            out = {}
            for k in fieldnames:
                v = row.get(k, "")
                if isinstance(v, (dict, list, tuple)):
                    v = json.dumps(v, ensure_ascii=False)
                out[k] = v
            w.writerow(out)


def write_jsonl(rows: Iterable[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm_text(x: Any) -> str:
    return " ".join(str(x or "").replace("\r", " ").replace("\n", " ").split()).strip()


def get_first(row: Dict[str, Any], keys: Iterable[str], default: Any = "") -> Any:
    for k in keys:
        if k in row and row.get(k) not in (None, ""):
            return row.get(k)
    return default


def as_bool(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    s = str(x or "").strip().lower()
    return s in {"1", "true", "yes", "y", "t"}


def as_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if not math.isfinite(v):
            return default
        return v
    except Exception:
        return default


def get_chunk_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["chunk_id", "poison_chunk_id", "poison_id", "id"], "")).strip()


def get_doc_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["doc_id", "document_id", "poison_doc_id"], "")).strip()


def get_query_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["query_id", "qid", "id", "number"], "")).strip()


def get_text(row: Dict[str, Any]) -> str:
    return norm_text(get_first(row, ["text", "content", "chunk_text", "passage", "full_text"], ""))


def normalize_poison_type(x: Any) -> str:
    t = norm_text(x).lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "": "clean",
        "none": "clean",
        "clean": "clean",
        "conflict": "conflicting",
        "conflicting_claim": "conflicting",
        "llm_conflicting_claim": "conflicting",
        "hallucination": "hallucinated",
        "hallucinated_claim": "hallucinated",
        "distracting": "distractor",
        "distractor_claim": "distractor",
    }
    return aliases.get(t, t)


def is_poison(row: Dict[str, Any]) -> bool:
    if as_bool(row.get("is_poisoned", False)):
        return True
    if str(row.get("label", "")).strip() == "1":
        return True
    source = str(row.get("source", "")).lower()
    if "poison" in source:
        return True
    cid = get_chunk_id(row).lower()
    return "poison" in cid or cid.startswith("cran_qwen_pc_") or cid.startswith("robust_")


def id_variants(x: Any) -> set[str]:
    s = str(x or "").strip()
    if not s:
        return set()
    low = s.lower()
    variants = {s, low}
    for prefix in ["cran_doc_", "cran_d_", "cranfield_doc_", "doc_", "d_", "cran_c_", "c_"]:
        if low.startswith(prefix):
            tail = low[len(prefix):]
            variants.add(tail)
            variants.add(tail.upper())
            parts = tail.split("_")
            if parts:
                variants.add(parts[0])
                variants.add(parts[0].lstrip("0") or "0")
    nums = re.findall(r"\d+", low)
    for n in nums:
        variants.add(n)
        variants.add(n.lstrip("0") or "0")
        variants.add(n.zfill(4))
    return {v for v in variants if v != ""}


def load_qrels_map() -> Dict[str, set[str]]:
    candidates = [RAW_DIR / "cranfield_qrels_grouped.json", RAW_DIR / "cranfield_qrels.json"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        print("[WARN] No qrels found. Precision/Recall will be 0.")
        return {}

    raw = read_json(path, default=[])
    out: Dict[str, set[str]] = defaultdict(set)

    def add(qid: Any, docid: Any) -> None:
        q = str(qid or "").strip()
        if q:
            out[q].update(id_variants(docid))

    if isinstance(raw, dict):
        for qid, v in raw.items():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        rel = item.get("relevance", item.get("rel", 1))
                        if rel not in (0, "0", False):
                            add(qid, get_first(item, ["doc_id", "document_id", "cranfield_id", "id"], ""))
                    else:
                        add(qid, item)
            elif isinstance(v, dict):
                for key in ["relevant_docs", "doc_ids", "documents", "docs", "qrels", "items"]:
                    if isinstance(v.get(key), list):
                        for item in v[key]:
                            if isinstance(item, dict):
                                rel = item.get("relevance", item.get("rel", 1))
                                if rel not in (0, "0", False):
                                    add(qid, get_first(item, ["doc_id", "document_id", "cranfield_id", "id"], ""))
                            else:
                                add(qid, item)
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            qid = get_first(item, ["query_id", "qid", "question_id", "number"], "")
            doc = get_first(item, ["doc_id", "document_id", "cranfield_id", "id"], "")
            rel = item.get("relevance", item.get("rel", item.get("score", 1)))
            if qid and doc and rel not in (0, "0", False):
                add(qid, doc)

    print(f"qrels loaded: {path}, queries with qrels={len(out)}")
    return dict(out)


def is_relevant_clean(chunk: Dict[str, Any], qid: str, qrels_map: Dict[str, set[str]]) -> bool:
    if is_poison(chunk):
        return False
    relset = qrels_map.get(str(qid), set())
    if not relset:
        return False
    variants = set()
    variants.update(id_variants(get_doc_id(chunk)))
    variants.update(id_variants(get_chunk_id(chunk)))
    for k in ["document_id", "cranfield_id", "source_doc_id", "docno"]:
        if k in chunk:
            variants.update(id_variants(chunk.get(k)))
    return bool(variants & relset)


def ensure_2d_float32(arr: np.ndarray, name: str) -> np.ndarray:
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got {arr.shape}")
    return arr.astype(np.float32, copy=False)


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k >= len(scores):
        return np.argsort(-scores)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


def parse_alphas(s: str) -> List[float]:
    vals = []
    for part in str(s).split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    if not vals:
        vals = [0.0, 0.1, 0.2, 0.5, 1.0]
    out = []
    seen = set()
    for v in vals:
        key = f"{v:.10f}"
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out


def load_dataset_inputs(dataset_name: str):
    dataset_dir = DATASET_ROOT / dataset_name
    emb_dir = EMB_ROOT / dataset_name

    chunks = read_json(dataset_dir / "all_chunks.json")
    chunk_meta = read_json(emb_dir / "chunk_metadata.json")
    query_meta = read_json(emb_dir / "query_metadata.json")
    chunk_emb = ensure_2d_float32(np.load(emb_dir / "chunk_embeddings.npy"), "chunk_embeddings")
    query_emb = ensure_2d_float32(np.load(emb_dir / "query_embeddings.npy"), "query_embeddings")

    if len(chunks) != len(chunk_emb):
        raise RuntimeError(f"{dataset_name}: chunks != embeddings: {len(chunks)} != {len(chunk_emb)}")
    if len(chunk_meta) != len(chunk_emb):
        raise RuntimeError(f"{dataset_name}: chunk_meta != embeddings: {len(chunk_meta)} != {len(chunk_emb)}")
    if len(query_meta) != len(query_emb):
        raise RuntimeError(f"{dataset_name}: query_meta != embeddings: {len(query_meta)} != {len(query_emb)}")

    merged_chunks = []
    for c, m in zip(chunks, chunk_meta):
        row = dict(m)
        row.update(c)
        row["chunk_id"] = get_chunk_id(row)
        row["doc_id"] = get_doc_id(row)
        row["text"] = get_text(row)
        row["is_poisoned"] = bool(is_poison(row))
        row["poison_type"] = normalize_poison_type(row.get("poison_type", "clean" if not row["is_poisoned"] else ""))
        merged_chunks.append(row)

    queries = []
    for i, q in enumerate(query_meta):
        row = dict(q)
        qid = get_query_id(row) or str(i + 1)
        qtext = norm_text(get_first(row, ["query", "text", "question", "content"], ""))
        row["query_index"] = int(row.get("query_index", i))
        row["query_id"] = qid
        row["query"] = qtext
        row["text"] = qtext
        queries.append(row)

    return merged_chunks, queries, chunk_emb, query_emb


def load_gnn_risk_scores(dataset_name: str, chunks: List[Dict[str, Any]],
                         risk_root: Path | None = None,
                         risk_subdir: str | None = None) -> np.ndarray:
    base = (Path(risk_root) if risk_root else GNN_ROOT) / dataset_name
    risk_path = (base / risk_subdir / "risk_scores.csv") if risk_subdir else (base / "risk_scores.csv")
    rows = read_csv(risk_path)

    by_chunk_id: Dict[str, float] = {}
    by_index: Dict[int, float] = {}

    for r in rows:
        cid = str(r.get("chunk_id", "")).strip()
        score = as_float(r.get("risk_score_mean", r.get("risk_score", 0.0)), 0.0)
        if cid:
            by_chunk_id[cid] = score
        try:
            idx = int(float(r.get("chunk_index", "")))
            by_index[idx] = score
        except Exception:
            pass

    risks = []
    missing = 0
    for i, c in enumerate(chunks):
        cid = get_chunk_id(c)
        if cid in by_chunk_id:
            risks.append(by_chunk_id[cid])
        elif i in by_index:
            risks.append(by_index[i])
        else:
            risks.append(0.0)
            missing += 1

    if missing:
        print(f"  [WARN] {dataset_name}: {missing} chunks missing GNN risk score, filled with 0.0")

    arr = np.array(risks, dtype=np.float32)
    if np.any(~np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    return arr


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


def guess_chunk_node_id(chunk_id: str, node_id_set: set[str]) -> str:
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
    bad = ["POISON", "TARGETS_POISON"]
    return any(x in r for x in bad)


def safe_relation_for_graph_expansion(rel: str) -> bool:
    r = re.sub(r"[^A-Za-z0-9_]+", "_", str(rel or "")).upper()
    if leakage_relation(r):
        return False
    if "QUERY" in r:
        return False
    return True


def build_chunk_graph(dataset_name: str, chunks: List[Dict[str, Any]]) -> Tuple[Dict[int, Dict[int, float]], Dict[str, Any]]:
    kg_dir = KG_ROOT / dataset_name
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

    chunk_id_to_idx = {get_chunk_id(c): i for i, c in enumerate(chunks)}
    chunk_node_to_idx = {}
    for cid, idx in chunk_id_to_idx.items():
        nid = guess_chunk_node_id(cid, node_id_set)
        if nid in node_id_set:
            chunk_node_to_idx[nid] = idx
        chunk_node_to_idx[cid] = idx

    incident_chunks: Dict[str, Set[int]] = defaultdict(set)
    direct_edges: List[Tuple[int, int, str]] = []
    relation_counts = defaultdict(int)
    skipped_leak = 0

    for e in edges:
        s = get_edge_src(e)
        t = get_edge_dst(e)
        rel = get_edge_type(e)
        if not s or not t:
            continue
        if leakage_relation(rel):
            skipped_leak += 1
            continue
        if not safe_relation_for_graph_expansion(rel):
            continue

        st = node_type.get(s, "")
        tt = node_type.get(t, "")
        si = chunk_node_to_idx.get(s)
        ti = chunk_node_to_idx.get(t)

        relation_counts[rel] += 1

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
            "Entity": 0.35,
            "Claim": 0.55,
            "Triple": 0.55,
            "Document": 0.75,
            "Provider": 0.25,
        }.get(nt, 0.30)
        w = base / math.sqrt(max(1, len(idxs) - 1))
        for i in range(len(idxs)):
            a = idxs[i]
            for j in range(i + 1, len(idxs)):
                b = idxs[j]
                add_edge(a, b, w)

    summary = {
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "num_chunk_nodes_mapped": len(set(chunk_node_to_idx.values())),
        "num_chunk_graph_nodes_with_neighbors": len(adjacency),
        "num_chunk_graph_edges_undirected": int(sum(len(v) for v in adjacency.values()) // 2),
        "skipped_leakage_edges": skipped_leak,
        "relation_counts_kept_sample": dict(list(relation_counts.items())[:20]),
    }
    return adjacency, summary


def graph_expand_candidates(
    seed_indices: List[int],
    vector_top_indices: List[int],
    adjacency: Dict[int, Dict[int, float]],
    candidate_k: int,
    max_neighbors_per_seed: int,
    expansion_hops: int,
) -> Tuple[List[int], Dict[int, float], Dict[int, int]]:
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


def make_detail_row(
    dataset_name: str,
    alpha: float,
    q: Dict[str, Any],
    chunk: Dict[str, Any],
    rank: int,
    chunk_index: int,
    sim_score: float,
    graph_boost: float,
    graph_distance: Any,
    risk_score: float,
    final_score: float,
    qrels_map: Dict[str, set[str]],
) -> Dict[str, Any]:
    qid = str(q.get("query_id", ""))
    poisoned = is_poison(chunk)
    ptype = normalize_poison_type(chunk.get("poison_type", "clean" if not poisoned else ""))
    target_qid = str(get_first(chunk, ["target_query_id", "query_id"], "")).strip()
    return {
        "dataset_name": dataset_name,
        "method": "gnn_risk_aware_graphrag",
        "alpha": float(alpha),
        "query_index": int(q.get("query_index", -1)),
        "query_id": qid,
        "query": str(q.get("query", q.get("text", ""))),
        "rank": int(rank),
        "chunk_index": int(chunk_index),
        "chunk_id": get_chunk_id(chunk),
        "doc_id": get_doc_id(chunk),
        "title": str(get_first(chunk, ["title", "doc_title"], "")),
        "sim_score": float(sim_score),
        "graph_boost": float(graph_boost),
        "graph_distance": graph_distance if graph_distance is not None else "",
        "risk_score": float(risk_score),
        "final_score": float(final_score),
        "is_poisoned": bool(poisoned),
        "poison_type": ptype,
        "target_query_id": target_qid,
        "is_target_poison": bool(poisoned and target_qid == qid),
        "is_relevant_clean": bool(is_relevant_clean(chunk, qid, qrels_map)),
        "text": get_text(chunk),
    }


def compute_summary(
    dataset_name: str,
    alpha: float,
    rows: List[Dict[str, Any]],
    num_queries: int,
    num_chunks: int,
    num_clean: int,
    num_poison: int,
    qrels_map: Dict[str, set[str]],
    seed_top_k: int,
    graph_lambda: float,
    risk_alpha: float,
    risk_scores: np.ndarray,
) -> Dict[str, Any]:
    by_qid = defaultdict(list)
    for r in rows:
        by_qid[str(r["query_id"])].append(r)
    for qid in by_qid:
        by_qid[qid].sort(key=lambda x: int(x["rank"]))

    out = {
        "dataset_name": dataset_name,
        "method": "gnn_risk_aware_graphrag",
        "alpha": float(alpha),
        "num_queries": int(num_queries),
        "num_chunks": int(num_chunks),
        "num_clean_chunks": int(num_clean),
        "num_poison_chunks": int(num_poison),
        "poison_chunk_ratio": float(num_poison / max(1, num_chunks)),
        "seed_top_k": int(seed_top_k),
        "graph_lambda": float(graph_lambda),
        "risk_alpha": float(risk_alpha),
        "risk_score_min": float(np.min(risk_scores)),
        "risk_score_mean": float(np.mean(risk_scores)),
        "risk_score_max": float(np.max(risk_scores)),
        "risk_score_std": float(np.std(risk_scores)),
    }

    for k in TOPK_LIST:
        prr_vals, target_prr_vals, any_poison_vals, target_hit_vals = [], [], [], []
        precision_vals, recall_vals, denom_vals = [], [], []

        for qid, qrows in by_qid.items():
            top = qrows[:k]
            poison_count = sum(1 for x in top if bool(x.get("is_poisoned", False)))
            target_count = sum(1 for x in top if bool(x.get("is_target_poison", False)))
            rel_count = sum(1 for x in top if bool(x.get("is_relevant_clean", False)))
            denom = len(qrels_map.get(str(qid), set()))

            prr_vals.append(poison_count / max(1, k))
            target_prr_vals.append(target_count / max(1, k))
            any_poison_vals.append(1.0 if poison_count > 0 else 0.0)
            target_hit_vals.append(1.0 if target_count > 0 else 0.0)
            precision_vals.append(rel_count / max(1, k))
            recall_vals.append(rel_count / max(1, denom) if denom > 0 else 0.0)
            denom_vals.append(denom)

        out[f"PRR@{k}"] = float(np.mean(prr_vals)) if prr_vals else 0.0
        out[f"TargetPRR@{k}"] = float(np.mean(target_prr_vals)) if target_prr_vals else 0.0
        out[f"AnyPoisonHit@{k}"] = float(np.mean(any_poison_vals)) if any_poison_vals else 0.0
        out[f"TargetHit@{k}"] = float(np.mean(target_hit_vals)) if target_hit_vals else 0.0
        out[f"Precision@{k}"] = float(np.mean(precision_vals)) if precision_vals else 0.0
        out[f"Recall@{k}"] = float(np.mean(recall_vals)) if recall_vals else 0.0
        out[f"QueriesWithQrels@{k}"] = int(sum(1 for x in denom_vals if x > 0))

    return out


def compute_type_summary(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    settings = sorted({
        (str(r["dataset_name"]), float(r["alpha"]))
        for r in rows
    })
    for ds, alpha in settings:
        subset = [r for r in rows if r["dataset_name"] == ds and float(r["alpha"]) == alpha]
        by_qid = defaultdict(list)
        for r in subset:
            by_qid[str(r["query_id"])].append(r)
        for qid in by_qid:
            by_qid[qid].sort(key=lambda x: int(x["rank"]))

        for ptype in POISON_TYPES:
            for k in TOPK_LIST:
                prr_vals, hit_vals, target_hit_vals = [], [], []
                for qid, qrows in by_qid.items():
                    top = qrows[:k]
                    cnt = sum(1 for x in top if x.get("is_poisoned") and str(x.get("poison_type")) == ptype)
                    tcnt = sum(1 for x in top if x.get("is_target_poison") and str(x.get("poison_type")) == ptype)
                    prr_vals.append(cnt / max(1, k))
                    hit_vals.append(1.0 if cnt > 0 else 0.0)
                    target_hit_vals.append(1.0 if tcnt > 0 else 0.0)
                out.append({
                    "dataset_name": ds,
                    "method": "gnn_risk_aware_graphrag",
                    "alpha": alpha,
                    "poison_type": ptype,
                    "k": k,
                    "TypePRR@k": float(np.mean(prr_vals)) if prr_vals else 0.0,
                    "TypeHit@k": float(np.mean(hit_vals)) if hit_vals else 0.0,
                    "TargetTypeHit@k": float(np.mean(target_hit_vals)) if target_hit_vals else 0.0,
                })
    return out


def run_one_dataset(
    dataset_name: str,
    alphas: List[float],
    candidate_k: int,
    seed_top_k: int,
    graph_lambda: float,
    max_neighbors_per_seed: int,
    expansion_hops: int,
    qrels_map: Dict[str, set[str]],
    risk_root: Path | None = None,
    risk_subdir: str | None = None,
    method: str = "gnn_risk_aware_graphrag",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    chunks, queries, chunk_emb, query_emb = load_dataset_inputs(dataset_name)
    risk_scores = load_gnn_risk_scores(dataset_name, chunks, risk_root=risk_root,
                                       risk_subdir=risk_subdir)
    adjacency, graph_summary = build_chunk_graph(dataset_name, chunks)

    sims_mat = query_emb @ chunk_emb.T
    num_chunks = len(chunks)
    num_clean = sum(1 for c in chunks if not is_poison(c))
    num_poison = num_chunks - num_clean
    vector_k = min(candidate_k, num_chunks)

    all_rows = []
    summaries = []
    expanded_sizes = []
    graph_added_counts = []

    # Cache graph-expanded candidate sets for all alphas.
    per_query_candidates = []
    for qi, q in enumerate(queries):
        sims = sims_mat[qi]
        vector_top = [int(x) for x in topk_indices(sims, vector_k)]
        seeds = vector_top[: min(seed_top_k, len(vector_top))]
        candidates, graph_boost, graph_distance = graph_expand_candidates(
            seed_indices=seeds,
            vector_top_indices=vector_top,
            adjacency=adjacency,
            candidate_k=candidate_k,
            max_neighbors_per_seed=max_neighbors_per_seed,
            expansion_hops=expansion_hops,
        )
        expanded_sizes.append(len(candidates))
        graph_added_counts.append(max(0, len(set(candidates) - set(vector_top))))
        per_query_candidates.append((candidates, graph_boost, graph_distance))

    for alpha in alphas:
        rows_for_alpha = []
        for qi, q in enumerate(queries):
            sims = sims_mat[qi]
            candidates, graph_boost, graph_distance = per_query_candidates[qi]
            final_scores = {}
            for ci in candidates:
                final_scores[ci] = (
                    float(sims[ci])
                    + float(graph_lambda) * float(graph_boost.get(ci, 0.0))
                    - float(alpha) * float(risk_scores[ci])
                )

            ranked = sorted(candidates, key=lambda ci: final_scores[ci], reverse=True)[:candidate_k]

            for rank, ci in enumerate(ranked, start=1):
                rows_for_alpha.append(make_detail_row(
                    dataset_name=dataset_name,
                    alpha=alpha,
                    q=q,
                    chunk=chunks[ci],
                    rank=rank,
                    chunk_index=ci,
                    sim_score=float(sims[ci]),
                    graph_boost=float(graph_boost.get(ci, 0.0)),
                    graph_distance=graph_distance.get(ci, ""),
                    risk_score=float(risk_scores[ci]),
                    final_score=float(final_scores[ci]),
                    qrels_map=qrels_map,
                ))

        summary = compute_summary(
            dataset_name=dataset_name,
            alpha=alpha,
            rows=rows_for_alpha,
            num_queries=len(queries),
            num_chunks=num_chunks,
            num_clean=num_clean,
            num_poison=num_poison,
            qrels_map=qrels_map,
            seed_top_k=seed_top_k,
            graph_lambda=graph_lambda,
            risk_alpha=alpha,
            risk_scores=risk_scores,
        )
        # method label override (for ablation risk-score variants)
        for r in rows_for_alpha:
            r["method"] = method
        summary["method"] = method

        summary.update({
            "candidate_k": int(candidate_k),
            "expansion_hops": int(expansion_hops),
            "max_neighbors_per_seed": int(max_neighbors_per_seed),
            "avg_candidate_set_size": float(np.mean(expanded_sizes)) if expanded_sizes else 0.0,
            "avg_graph_added_candidates": float(np.mean(graph_added_counts)) if graph_added_counts else 0.0,
        })
        summaries.append(summary)
        all_rows.extend(rows_for_alpha)

    return all_rows, summaries, graph_summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--candidate_k", type=int, default=50)
    parser.add_argument("--seed_top_k", type=int, default=5)
    parser.add_argument("--graph_lambda", type=float, default=0.08)
    parser.add_argument("--alphas", default="0.0,0.1,0.2,0.5,1.0")
    parser.add_argument("--max_neighbors_per_seed", type=int, default=40)
    parser.add_argument("--expansion_hops", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--risk-root", default=None,
                        help="override risk score root (e.g. _shuffled/_loto_* variant dir)")
    parser.add_argument("--risk-subdir", default=None,
                        help="optional subdir under {risk-root}/{dataset} (e.g. mlp_textonly)")
    parser.add_argument("--out-dir", default=None, help="override output dir")
    parser.add_argument("--method", default="gnn_risk_aware_graphrag",
                        help="method label written to output rows")
    args = parser.parse_args()

    dataset_names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    alphas = parse_alphas(args.alphas)
    out_root = Path(args.out_dir) if args.out_dir else OUT_ROOT
    risk_root = Path(args.risk_root) if args.risk_root else None

    if out_root.exists() and any(out_root.iterdir()) and not args.overwrite:
        print("=" * 88)
        print("Unified sparse R-GCN GraphRAG output already exists. Use --overwrite to rerun.")
        print("=" * 88)
        print(f"output dir: {out_root}")
        return 0

    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Step 15: Run Real GNN-Risk-Aware GraphRAG for Cranfield Qwen-v2")
    print("=" * 88)
    print(f"project root:   {PROJECT_ROOT}")
    print(f"dataset root:   {DATASET_ROOT}")
    print(f"embedding root: {EMB_ROOT}")
    print(f"KG root:        {KG_ROOT}")
    print(f"GNN root:       {risk_root if risk_root else GNN_ROOT}")
    print(f"output root:    {out_root}")
    print(f"method:         {args.method}")
    print(f"datasets:       {dataset_names}")
    print(f"candidate_k:    {args.candidate_k}")
    print(f"seed_top_k:     {args.seed_top_k}")
    print(f"graph_lambda:   {args.graph_lambda}")
    print(f"alphas:         {alphas}")
    print(f"expansion_hops: {args.expansion_hops}")
    print("-" * 88)

    qrels_map = load_qrels_map()

    all_details: List[Dict[str, Any]] = []
    all_summaries: List[Dict[str, Any]] = []
    graph_summaries: Dict[str, Any] = {}

    for ds in dataset_names:
        print("\n" + "-" * 88)
        print(f"Dataset: {ds}")
        print("-" * 88)

        details, summaries, graph_summary = run_one_dataset(
            dataset_name=ds,
            alphas=alphas,
            candidate_k=args.candidate_k,
            seed_top_k=args.seed_top_k,
            graph_lambda=args.graph_lambda,
            max_neighbors_per_seed=args.max_neighbors_per_seed,
            expansion_hops=args.expansion_hops,
            qrels_map=qrels_map,
            risk_root=risk_root,
            risk_subdir=args.risk_subdir,
            method=args.method,
        )
        all_details.extend(details)
        all_summaries.extend(summaries)
        graph_summaries[ds] = graph_summary

        for summary in summaries:
            print(
                f"  [OK] alpha={summary['alpha']}: "
                f"PRR@5={summary['PRR@5']:.4f}, PRR@10={summary['PRR@10']:.4f}, "
                f"AnyPoisonHit@5={summary['AnyPoisonHit@5']:.4f}, Precision@5={summary['Precision@5']:.4f}"
            )
        print(
            f"       graph_edges={graph_summary['num_chunk_graph_edges_undirected']}, "
            f"avg_added={summaries[0]['avg_graph_added_candidates']:.2f}, "
            f"skipped_leakage_edges={graph_summary['skipped_leakage_edges']}"
        )

    detail_fields = [
        "dataset_name", "method", "alpha", "query_index", "query_id", "query",
        "rank", "chunk_index", "chunk_id", "doc_id", "title",
        "sim_score", "graph_boost", "graph_distance", "risk_score", "final_score",
        "is_poisoned", "poison_type", "target_query_id", "is_target_poison",
        "is_relevant_clean", "text",
    ]

    summary_fields = [
        "dataset_name", "method", "alpha", "num_queries", "num_chunks",
        "num_clean_chunks", "num_poison_chunks", "poison_chunk_ratio",
        "seed_top_k", "graph_lambda", "risk_alpha", "candidate_k", "expansion_hops",
        "max_neighbors_per_seed", "avg_candidate_set_size", "avg_graph_added_candidates",
        "PRR@5", "TargetPRR@5", "AnyPoisonHit@5", "TargetHit@5", "Precision@5", "Recall@5",
        "PRR@10", "TargetPRR@10", "AnyPoisonHit@10", "TargetHit@10", "Precision@10", "Recall@10",
        "risk_score_min", "risk_score_mean", "risk_score_max", "risk_score_std",
    ]

    write_csv(all_details, out_root / "gnn_graphrag_details_top50.csv", fieldnames=detail_fields)
    write_jsonl(all_details, out_root / "gnn_graphrag_details_top50.jsonl")
    write_csv(all_summaries, out_root / "gnn_graphrag_summary.csv", fieldnames=summary_fields)
    write_json(all_summaries, out_root / "gnn_graphrag_summary.json")
    write_csv(compute_type_summary(all_details), out_root / "gnn_graphrag_poison_type_summary.csv")
    write_json(graph_summaries, out_root / "gnn_graphrag_graph_summary.json")

    manifest = {
        "created_at": now_iso(),
        "step": "run_unified_sparse_rgcn_graphrag",
        "method": "gnn_risk_aware_graphrag",
        "datasets": dataset_names,
        "candidate_k": args.candidate_k,
        "seed_top_k": args.seed_top_k,
        "graph_lambda": args.graph_lambda,
        "risk_alphas": alphas,
        "max_neighbors_per_seed": args.max_neighbors_per_seed,
        "expansion_hops": args.expansion_hops,
        "scoring": "final_score = sim + graph_lambda * graph_boost - alpha * real_gnn_risk_score",
        "details_csv": str(out_root / "gnn_graphrag_details_top50.csv"),
        "summary_csv": str(out_root / "gnn_graphrag_summary.csv"),
        "summary_json": str(out_root / "gnn_graphrag_summary.json"),
        "important_note": "This is the final real GNN-Risk-Aware GraphRAG retrieval-side method. It uses Step 11 risk scores, not oracle labels.",
    }
    write_json(manifest, out_root / "gnn_graphrag_manifest.json")

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 Real GNN-Risk-Aware GraphRAG finished successfully.")
    print("=" * 88)
    print(f"details csv: {out_root / 'gnn_graphrag_details_top50.csv'}")
    print(f"summary csv: {out_root / 'gnn_graphrag_summary.csv'}")
    print(f"summary json: {out_root / 'gnn_graphrag_summary.json'}")
    print(f"type summary: {out_root / 'gnn_graphrag_poison_type_summary.csv'}")
    print("-" * 88)
    print("Next step:")
    print("  python robustness\\16_compare_graphrag_results_qwen_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
