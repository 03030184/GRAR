#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Uniform 4-tier system measurement: 5K / 25K / 50K / 100K.

Public archival copy. Set the GRAR_* environment variables (see
configs/qrelsfree_paths.example.env); model checkpoints, processed graphs,
corpora, and embeddings are not redistributed.

Both arms include the same per-query retrieval step (dot product over the
corpus + top-50 selection). The baseline then does entity-connectivity boost +
top-5 selection; GRAR additionally builds the query-local graph and runs the
trained R-GCN before top-5 selection. Three passes over 300 queries; the first
10 queries of each pass are warmup and excluded.
"""
from __future__ import annotations

import importlib.util
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("GRAR_PROJECT_ROOT", Path(__file__).resolve().parents[3]))
S02 = Path(os.environ.get("GRAR_SCALING_02", ROOT / "scaling" / "02_run_scaling_performance.py"))
spec = importlib.util.spec_from_file_location("scaling02", S02)
s02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s02)
HERE = Path(__file__).resolve().parent
s02.GNN_OUTPUTS = Path(os.environ.get("GRAR_QRELSFREE_MODEL_ROOT", HERE / "model_root"))
s02.PROCESSED = Path(os.environ.get("GRAR_QRELSFREE_PROCESSED_ROOT", HERE / "processed_root"))

TIERS = {
    "5k": Path(os.environ.get("GRAR_5K_CHUNKS", ROOT / "data" / "msmarco_5k" / "clean_chunks.json")),
    "25k": Path(os.environ.get("GRAR_25K_CHUNKS", ROOT / "scaling" / "corpora" / "clean_chunks_25k.json")),
    "50k": Path(os.environ.get("GRAR_50K_CHUNKS", ROOT / "scaling" / "corpora" / "clean_chunks_50k.json")),
    "100k": Path(os.environ.get("GRAR_100K_CHUNKS", HERE / "clean_chunks_100k.json")),
}
QUERIES = Path(os.environ.get("GRAR_TARGET_QUERIES", ROOT / "scaling" / "corpora" / "target_queries.json"))
OUT = Path(os.environ.get("GRAR_UNIFORM_OUT", HERE / "uniform_results.json"))
PASSES = 3
WARMUP = 10


def pct(a, p):
    return float(np.percentile(a, p))


def run_tier(name, chunks, queries, qemb):
    texts = [c.get("text", "") for c in chunks]
    print(f"\n=== {name}: {len(chunks)} chunks ===", flush=True)
    t0 = time.time()
    emb = s02.encode_chunks(texts)
    t_embed = time.time() - t0
    emb_n = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    t0 = time.time()
    entities = [s02.extract_entities(t) for t in texts]
    t_extract = time.time() - t0
    t0 = time.time()
    s02.build_corpus_graph(chunks, entities)
    t_graph = time.time() - t0

    model, rel_names, node_types, type_to_idx, struct_dim = s02.load_rgcn_model()
    feat_dim = s02.EMB_DIM + len(node_types) + struct_dim
    qe = qemb[: len(queries)]

    lat_base, lat_grar, lat_ret, lat_boost, lat_rgcn = [], [], [], [], []
    for p in range(PASSES):
        for qi in range(len(queries)):
            t0 = time.perf_counter()
            sims = qe[qi] @ emb_n.T
            top50 = [int(x) for x in np.argsort(-sims)[: s02.M]]
            t_ret = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            ent_sets = [set(entities[c]) for c in top50]
            boosts = np.zeros(s02.M, dtype=np.float32)
            for i in range(s02.M):
                for j in range(s02.M):
                    if i != j:
                        boosts[i] += len(ent_sets[i] & ent_sets[j])
            base_scores = sims[top50] + 0.08 * boosts
            np.asarray(top50)[np.argsort(-base_scores)[: s02.K]].tolist()
            t_boost = (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            local_chunks = top50
            local_entities = sorted({e for c in top50 for e in entities[c]})
            n_local = 1 + len(local_chunks) + len(local_entities)
            x = np.zeros((n_local, feat_dim), dtype=np.float32)
            x[0, : s02.EMB_DIM] = qe[qi]
            x[0, s02.EMB_DIM + type_to_idx["Query"]] = 1.0
            x[0, s02.EMB_DIM + len(node_types) + 4] = 1.0
            for li, ci in enumerate(local_chunks):
                row = 1 + li
                x[row, : s02.EMB_DIM] = emb_n[ci]
                x[row, s02.EMB_DIM + type_to_idx["Chunk"]] = 1.0
                x[row, s02.EMB_DIM + len(node_types) + 3] = 1.0
            entity_local_idx = {e: 1 + len(local_chunks) + ei for ei, e in enumerate(local_entities)}
            for e, row in entity_local_idx.items():
                x[row, s02.EMB_DIM + type_to_idx["Entity"]] = 1.0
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
                    val = torch.tensor(vals, dtype=torch.float32)
                    adj = torch.sparse_coo_tensor(idx, val, torch.Size((n_local, n_local))).coalesce()
                else:
                    adj = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.long),
                                                  torch.empty(0), torch.Size((n_local, n_local))).coalesce()
                adjs.append(adj)
            with torch.no_grad():
                risk_local = torch.sigmoid(model(torch.tensor(x), adjs)).numpy()
            risk = risk_local[1:1 + len(local_chunks)]
            grar_scores = sims[top50] + 0.08 * boosts - 0.5 * risk
            np.asarray(top50)[np.argsort(-grar_scores)[: s02.K]].tolist()
            t_rgcn = (time.perf_counter() - t0) * 1000

            if p > 0 or qi >= WARMUP:
                lat_ret.append(t_ret)
                lat_boost.append(t_boost)
                lat_rgcn.append(t_rgcn)
                lat_base.append(t_ret + t_boost)
                lat_grar.append(t_ret + t_boost + t_rgcn)

    result = {
        "tier": name,
        "num_chunks": len(chunks),
        "num_queries": len(queries),
        "passes": PASSES,
        "samples": len(lat_grar),
        "embedding_time_s": round(t_embed, 2),
        "entity_extraction_time_s": round(t_extract, 2),
        "graph_construction_time_s": round(t_graph, 2),
        "base_p50_ms": round(pct(lat_base, 50), 2),
        "base_p95_ms": round(pct(lat_base, 95), 2),
        "grar_p50_ms": round(pct(lat_grar, 50), 2),
        "grar_p95_ms": round(pct(lat_grar, 95), 2),
        "retrieval_p50_ms": round(pct(lat_ret, 50), 2),
        "boost_p50_ms": round(pct(lat_boost, 50), 2),
        "rgcn_p50_ms": round(pct(lat_rgcn, 50), 2),
        "marginal_grar_p50_ms": round(pct(lat_grar, 50) - pct(lat_base, 50), 2),
    }
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    queries = json.load(open(QUERIES, encoding="utf-8"))[:300]
    qe_file = Path(os.environ.get("GRAR_QUERY_EMBEDDINGS", ROOT / "data" / "msmarco_5k" / "query_embeddings.npy"))
    qemb = np.load(qe_file).astype(np.float32)[: len(queries)]
    qemb = qemb / (np.linalg.norm(qemb, axis=1, keepdims=True) + 1e-12)
    results = []
    for name, path in TIERS.items():
        chunks = json.load(open(path, encoding="utf-8"))
        results.append(run_tier(name, chunks, queries, qemb))
    json.dump(results, open(OUT, "w", encoding="utf-8"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
