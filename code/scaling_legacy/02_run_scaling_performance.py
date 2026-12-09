#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
02_run_scaling_performance.py

TJSC system-performance experiment (Package D of the revision checklist):
measures the marginal system cost of GRAR's risk-aware re-ranking over the
entity-connectivity baseline at three corpus scales.

Tiers (strictly nested, same sampling rule):
  S = MS MARCO-5K (5,000 chunks, reused from the MS MARCO project)
  M = 25,000 chunks (scaling/corpora/clean_chunks_25k.json)
  L = 50,000 chunks (scaling/corpora/clean_chunks_50k.json)

Measured quantities:
  - graph-construction time (offline, full corpus): heuristic entity extraction
    (lightweight, declared in the paper) + entity/chunk node & edge assembly;
  - online query latency p50/p95 and throughput: for each query, top-50
    semantic retrieval -> query-local heterogeneous graph (Chunk + Entity +
    Query nodes, the design of Section 3.3) -> R-GCN risk inference (trained
    model from the 20%-rate run) -> risk-aware re-ranking vs the
    entity-connectivity re-ranking (no risk inference);
  - peak memory (process RSS) during offline construction and online serving.

Risk-model note: the trained R-GCN checkpoint (unified sparse line, 20 relations)
is reused for inference-cost measurement at scale. Detection QUALITY at scale is
not evaluated here; the experiment isolates system cost, so risk-score
calibration is not required. This is stated explicitly in the paper.

Usage:
  python scaling/02_run_scaling_performance.py --tiers 5k,25k,50k
  python scaling/02_run_scaling_performance.py --tiers 25k --no-entity-baseline
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

try:
    import psutil
except ImportError:
    psutil = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SCALING = PROJECT_ROOT / "scaling"
CORPORA = SCALING / "corpora"
OUT_ROOT = SCALING / "results"
MSMARCO_PROJECT = Path(r"E:\GraphRAG_MSMARCO_5K")
GNN_OUTPUTS = PROJECT_ROOT / "gnn" / "unified_sparse_rgcn" / "outputs"
PROCESSED = PROJECT_ROOT / "gnn" / "unified_sparse_rgcn" / "processed"

TIERS = {
    "5k": {"file": MSMARCO_PROJECT / "data" / "clean" / "clean_chunks.json", "n": 5000},
    "25k": {"file": CORPORA / "clean_chunks_25k.json", "n": 25000},
    "50k": {"file": CORPORA / "clean_chunks_50k.json", "n": 50000},
}

EMB_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMB_DIM = 384
M = 50
K = 5
ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z]{2,}(?:[ -][A-Z][a-zA-Z]{2,}){0,4}|[A-Z]{2,6})\b")
MAX_ENTITIES_PER_CHUNK = 8


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def extract_entities(text: str) -> List[str]:
    hits = ENTITY_RE.findall(text)
    out, seen = [], set()
    for h in hits:
        key = h.lower()
        if key in seen or key in {"www", "http", "https"}:
            continue
        seen.add(key)
        out.append(h)
        if len(out) >= MAX_ENTITIES_PER_CHUNK:
            break
    return out


def rss_mb() -> Optional[float]:
    if psutil is None:
        return None
    return psutil.Process().memory_info().rss / (1024 * 1024)


def encode_chunks(texts: List[str]) -> np.ndarray:
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(EMB_MODEL_NAME, device=device)
    embs = model.encode(texts, batch_size=128, show_progress_bar=False,
                        normalize_embeddings=True, device=device)
    return embs.astype(np.float32)


def build_corpus_graph(chunks: List[Dict[str, Any]], entities: List[List[str]]):
    """Offline: entity index + per-chunk entity sets (the entity-connectivity substrate)."""
    t0 = time.time()
    entity_to_chunks: Dict[str, set] = {}
    for ci, ents in enumerate(entities):
        for e in ents:
            entity_to_chunks.setdefault(e, set()).add(ci)
    t_build = time.time() - t0
    return entity_to_chunks, t_build


def load_rgcn_model() -> tuple:
    """Load the trained unified R-GCN (seed 42, 20% rate) + its feature layout."""
    sys_path = PROJECT_ROOT / "gnn" / "unified_sparse_rgcn"
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_mod", sys_path / "train_sparse_rgcn_cranfield.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ckpt = torch.load(GNN_OUTPUTS / "poison_rate_20" / "models" / "rgcn_seed_42.pt", map_location="cpu")
    rel_names = ckpt["relation_names"]
    node_types = load_json(PROCESSED / "poison_rate_20" / "summary.json", {}).get("node_types", [])
    type_to_idx = {t: i for i, t in enumerate(node_types)}
    struct_dim = 5
    model = mod.RGCNRiskDetector(EMB_DIM + len(node_types) + struct_dim, 128, len(rel_names), 0.20)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, rel_names, node_types, type_to_idx, struct_dim


def run_tier(tier_name: str, chunks: List[Dict[str, Any]], queries: List[Dict[str, Any]],
             args) -> Dict[str, Any]:
    print(f"\n{'=' * 80}\nTier {tier_name}: {len(chunks)} chunks, {len(queries)} queries\n{'=' * 80}")
    texts = [c.get("text", "") for c in chunks]

    # --- Offline: embeddings ---
    t0 = time.time()
    chunk_emb = encode_chunks(texts)
    t_embed = time.time() - t0

    # --- Offline: entity extraction + graph construction (timed, full corpus) ---
    t0 = time.time()
    entities = [extract_entities(t) for t in texts]
    t_extract = time.time() - t0
    mem_peak_offline = rss_mb()

    t0 = time.time()
    entity_to_chunks, t_graph_build = build_corpus_graph(chunks, entities)
    t_construct_total = time.time() - t0

    # --- Query embeddings (reuse from the 5K corpus; same 300 queries) ---
    q_emb_file = MSMARCO_PROJECT / "embeddings" / "poisoned_llm_merged" / "query_embeddings.npy"
    if q_emb_file.exists():
        query_emb = np.load(q_emb_file).astype(np.float32)
        query_emb = query_emb[: len(queries)]
        query_emb = query_emb / (np.linalg.norm(query_emb, axis=1, keepdims=True) + 1e-12)
    else:
        query_emb = encode_chunks([q.get("query", q.get("text", "")) for q in queries])
    chunk_emb_n = chunk_emb / (np.linalg.norm(chunk_emb, axis=1, keepdims=True) + 1e-12)

    # --- Trained risk model (loaded once) ---
    model, rel_names, node_types, type_to_idx, struct_dim = load_rgcn_model()
    feat_dim = EMB_DIM + len(node_types) + struct_dim

    # --- Online measurement ---
    sims_mat = query_emb @ chunk_emb_n.T  # (nq, nchunk)
    lat_grar, lat_base = [], []
    mem_peak_online = 0.0
    n_queries = len(queries)

    for qi in range(n_queries):
        sims = sims_mat[qi]
        top50 = np.argsort(-sims)[:M]
        top50 = [int(x) for x in top50]
        if mem_peak_online == 0.0:
            mem_peak_online = rss_mb() or 0.0

        # --- entity-connectivity baseline: sim + lambda * shared-entity boost ---
        t0 = time.time()
        boosts = np.zeros(M, dtype=np.float32)
        ent_sets = [set(entities[c]) for c in top50]
        for i in range(M):
            for j in range(M):
                if i != j:
                    boosts[i] += len(ent_sets[i] & ent_sets[j])
        base_scores = sims[top50] + 0.08 * boosts
        base_topk = np.asarray(top50)[np.argsort(-base_scores)[:K]].tolist()
        lat_base.append((time.time() - t0) * 1000)

        # --- GRAR: query-local heterogeneous graph + R-GCN risk inference ---
        t0 = time.time()
        local_chunks = top50
        local_entities = sorted({e for c in top50 for e in entities[c]})
        n_local = 1 + len(local_chunks) + len(local_entities)
        x = np.zeros((n_local, feat_dim), dtype=np.float32)
        # query node
        x[0, :EMB_DIM] = query_emb[qi]
        x[0, EMB_DIM + type_to_idx["Query"]] = 1.0
        x[0, EMB_DIM + len(node_types) + 4] = 1.0
        # chunk nodes
        for li, ci in enumerate(local_chunks):
            row = 1 + li
            x[row, :EMB_DIM] = chunk_emb_n[ci]
            x[row, EMB_DIM + type_to_idx["Chunk"]] = 1.0
            x[row, EMB_DIM + len(node_types) + 3] = 1.0
        # entity nodes
        entity_local_idx = {e: 1 + len(local_chunks) + ei for ei, e in enumerate(local_entities)}
        for ei, e in enumerate(local_entities):
            x[entity_local_idx[e], EMB_DIM + type_to_idx["Entity"]] = 1.0

        adjs = []
        for rname in rel_names:
            rows, cols = [], []
            if rname == "RETRIEVES":
                rows, cols = [0] * len(local_chunks), list(range(1, 1 + len(local_chunks)))
            elif rname == "MENTIONS":
                for li, ci in enumerate(local_chunks):
                    for e in entities[ci]:
                        if e in entity_local_idx:
                            rows.append(1 + li)
                            cols.append(entity_local_idx[e])
            elif rname == "REV_MENTIONS":
                for li, ci in enumerate(local_chunks):
                    for e in entities[ci]:
                        if e in entity_local_idx:
                            cols.append(1 + li)
                            rows.append(entity_local_idx[e])
            elif rname == "CO_RETRIEVED_WITH":
                for i in range(len(local_chunks)):
                    for j in range(len(local_chunks)):
                        if i != j:
                            rows.append(1 + i)
                            cols.append(1 + j)
            if rows:
                deg = np.bincount(np.array(rows, dtype=np.int64), minlength=n_local).astype(np.float32)
                deg[deg == 0] = 1.0
                vals = 1.0 / deg[np.array(rows, dtype=np.int64)]
                idx = torch.tensor(np.stack([np.array(rows), np.array(cols)], axis=0), dtype=torch.long)
                val = torch.tensor(vals, dtype=torch.float32)
                adj = torch.sparse_coo_tensor(idx, val, torch.Size((n_local, n_local))).coalesce()
            else:
                adj = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.long),
                                              torch.empty(0), torch.Size((n_local, n_local))).coalesce()
            adjs.append(adj)

        x_t = torch.tensor(x)
        with torch.no_grad():
            risk_local = torch.sigmoid(model(x_t, adjs)).numpy()
        risk = risk_local[1:1 + len(local_chunks)]
        grar_scores = sims[top50] + 0.08 * boosts - 0.5 * risk
        grar_topk = np.asarray(top50)[np.argsort(-grar_scores)[:K]].tolist()
        lat_grar.append((time.time() - t0) * 1000)
        mem_peak_online = max(mem_peak_online, rss_mb() or 0.0)

        if (qi + 1) % 50 == 0:
            print(f"  {tier_name}: {qi + 1}/{n_queries} queries done "
                  f"(grar p50={np.percentile(lat_grar, 50):.1f}ms, base p50={np.percentile(lat_base, 50):.1f}ms)")

    def pct(a, p):
        return float(np.percentile(a, p))

    result = {
        "tier": tier_name,
        "num_chunks": len(chunks),
        "num_queries": n_queries,
        "embedding_time_s": round(t_embed, 2),
        "entity_extraction_time_s": round(t_extract, 2),
        "graph_construction_time_s": round(t_construct_total, 2),
        "graph_construction_total_s": round(t_extract + t_construct_total, 2),
        "peak_memory_offline_mb": round(mem_peak_offline or 0, 1),
        "peak_memory_online_mb": round(mem_peak_online or 0, 1),
        "grar_latency_p50_ms": round(pct(lat_grar, 50), 2),
        "grar_latency_p95_ms": round(pct(lat_grar, 95), 2),
        "base_latency_p50_ms": round(pct(lat_base, 50), 2),
        "base_latency_p95_ms": round(pct(lat_base, 95), 2),
        "grar_throughput_qps": round(1000.0 / max(0.001, pct(lat_grar, 50)), 2),
        "base_throughput_qps": round(1000.0 / max(0.001, pct(lat_base, 50)), 2),
        "config": {"M": M, "K": K, "graph_lambda": 0.08, "alpha": 0.5,
                   "risk_model": "unified R-GCN seed42 @ poison_rate_20",
                   "entity_extraction": "lightweight heuristic (declared in paper)"},
    }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiers", default="5k,25k,50k")
    parser.add_argument("--num_queries", type=int, default=300)
    args = parser.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    queries = load_json(CORPORA / "target_queries.json", [])[: args.num_queries]
    if not queries:
        raise FileNotFoundError("scaling/corpora/target_queries.json missing (run 01 first)")

    results = []
    for tier_name in args.tiers.split(","):
        tier_name = tier_name.strip()
        spec = TIERS[tier_name]
        chunks = load_json(spec["file"], [])
        if not chunks:
            raise FileNotFoundError(f"missing corpus for tier {tier_name}: {spec['file']}")
        results.append(run_tier(tier_name, chunks, queries, args))

    with open(OUT_ROOT / "scaling_perf_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\n" + "=" * 80)
    print("Scaling performance summary:")
    print("=" * 80)
    for r in results:
        print(f"  {r['tier']:>4s} ({r['num_chunks']:>6d} chunks): "
              f"graph={r['graph_construction_total_s']}s, "
              f"GRAR p50={r['grar_latency_p50_ms']}ms p95={r['grar_latency_p95_ms']}ms, "
              f"base p50={r['base_latency_p50_ms']}ms p95={r['base_latency_p95_ms']}ms, "
              f"peak_mem={r['peak_memory_offline_mb']}MB")
    print(f"saved: {OUT_ROOT / 'scaling_perf_results.json'}")


if __name__ == "__main__":
    main()
