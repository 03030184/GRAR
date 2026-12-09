#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_measure_concurrent_throughput.py

Real concurrent query-throughput measurement (replaces the p50-derived
estimate in 02). Loads each tier once, then serves all 300 queries through a
ThreadPoolExecutor with N=8 concurrent workers and measures wall-clock
queries/s for the entity-connectivity baseline and for GRAR (query-local
R-GCN risk inference), matching the per-query work in 02.

Usage (graphrag env for GPU embeddings):
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scaling/03_measure_concurrent_throughput.py
"""

import importlib.util
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

_SCALING_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "scaling_02", _SCALING_DIR / "02_run_scaling_performance.py")
_s02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_s02)

PROJECT_ROOT = _s02.PROJECT_ROOT
CORPORA = _s02.CORPORA
MSMARCO_PROJECT = _s02.MSMARCO_PROJECT
TIERS = _s02.TIERS
M = _s02.M
K = _s02.K
load_json = _s02.load_json
extract_entities = _s02.extract_entities
encode_chunks = _s02.encode_chunks
load_rgcn_model = _s02.load_rgcn_model

OUT_ROOT = PROJECT_ROOT / "scaling" / "results"
WORKERS = 8


def prepare_tier(tier_name):
    chunks = load_json(TIERS[tier_name]["file"], [])
    texts = [c.get("text", "") for c in chunks]
    chunk_emb = encode_chunks(texts)
    entities = [extract_entities(t) for t in texts]
    q_emb_file = MSMARCO_PROJECT / "embeddings" / "poisoned_llm_merged" / "query_embeddings.npy"
    query_emb = np.load(q_emb_file).astype(np.float32)[:300]
    query_emb = query_emb / (np.linalg.norm(query_emb, axis=1, keepdims=True) + 1e-12)
    chunk_emb_n = chunk_emb / (np.linalg.norm(chunk_emb, axis=1, keepdims=True) + 1e-12)
    model, rel_names, node_types, type_to_idx, struct_dim = load_rgcn_model()
    return chunks, entities, chunk_emb_n, query_emb, model, rel_names, node_types, type_to_idx, struct_dim


def serve_query(args):
    (qi, entities, chunk_emb_n, query_emb, model, rel_names, type_to_idx,
     struct_dim, grar) = args
    sims = query_emb[qi] @ chunk_emb_n.T
    top50 = [int(x) for x in np.argsort(-sims)[:M]]
    ent_sets = [set(entities[c]) for c in top50]
    boosts = np.zeros(M, dtype=np.float32)
    for i in range(M):
        for j in range(M):
            if i != j:
                boosts[i] += len(ent_sets[i] & ent_sets[j])
    if not grar:
        base_scores = sims[top50] + 0.08 * boosts
        np.argsort(-base_scores)[:K]
        return
    # GRAR: query-local graph + R-GCN forward (as in 02)
    local_chunks = top50
    local_entities = sorted({e for c in top50 for e in entities[c]})
    n_local = 1 + len(local_chunks) + len(local_entities)
    feat_dim = 384 + len(type_to_idx) + struct_dim
    x = np.zeros((n_local, feat_dim), dtype=np.float32)
    x[0, :384] = query_emb[qi]
    x[0, 384 + type_to_idx["Query"]] = 1.0
    x[0, 384 + len(type_to_idx) + 4] = 1.0
    for li, ci in enumerate(local_chunks):
        x[1 + li, :384] = chunk_emb_n[ci]
        x[1 + li, 384 + type_to_idx["Chunk"]] = 1.0
        x[1 + li, 384 + len(type_to_idx) + 3] = 1.0
    entity_local_idx = {e: 1 + len(local_chunks) + ei for ei, e in enumerate(local_entities)}
    for e, row in entity_local_idx.items():
        x[row, 384 + type_to_idx["Entity"]] = 1.0
    import torch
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
            adj = torch.sparse_coo_tensor(idx, torch.tensor(vals), torch.Size((n_local, n_local))).coalesce()
        else:
            adj = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.long),
                                          torch.empty(0), torch.Size((n_local, n_local))).coalesce()
        adjs.append(adj)
    x_t = torch.tensor(x)
    with torch.no_grad():
        risk_local = torch.sigmoid(model(x_t, adjs)).numpy()
    risk = risk_local[1:1 + len(local_chunks)]
    grar_scores = sims[top50] + 0.08 * boosts - 0.5 * risk
    np.argsort(-grar_scores)[:K]


def run_tier(tier_name, chunks, entities, chunk_emb_n, query_emb,
             model, rel_names, node_types, type_to_idx, struct_dim):
    nq = len(query_emb)
    common = (entities, chunk_emb_n, query_emb, model, rel_names, type_to_idx, struct_dim)
    out = {"tier": tier_name, "num_chunks": len(chunks), "num_queries": nq, "workers": WORKERS}
    for grar, label in [(False, "entity_conn"), (True, "grar")]:
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(serve_query, [(qi,) + common + (grar,) for qi in range(nq)]))
        wall = time.time() - t0
        out[f"{label}_throughput_qps_measured"] = round(nq / wall, 1)
        out[f"{label}_wall_seconds"] = round(wall, 1)
        print(f"  {tier_name} {label}: {nq}/{wall:.1f}s = {nq/wall:.1f} q/s ({WORKERS} workers)")
    return out


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    results = []
    for tier_name in ["5k", "25k", "50k"]:
        print(f"preparing tier {tier_name} ...")
        prep = prepare_tier(tier_name)
        results.append(run_tier(tier_name, *prep))
    p = OUT_ROOT / "concurrent_throughput_results.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("saved ->", p)


if __name__ == "__main__":
    main()
