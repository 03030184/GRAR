#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""1M full-pipeline system check: offline heuristic graph + retrieval + local R-GCN.

This is a system-scale run, not a defense-quality run: the corpus is clean and the
risk model is the pre-trained Cranfield checkpoint. It measures graph construction,
memory, and online retrieval+risk latency at 1M.
"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
S02 = ROOT / "scaling" / "02_run_scaling_performance.py"
JSONL = HERE / "clean_chunks_1m.jsonl"
OFFSETS = HERE / "offsets_1m.npy"
EMB = HERE / "emb_1m.npy"
QEMB = Path(r"E:/GraphRAG_MSMARCO_5K/embeddings/poisoned_llm_merged/query_embeddings.npy")
OUT = HERE / "full_pipeline_1m_results.json"
N = 1_000_000
BLOCK = 50_000


def rss():
    return psutil.Process().memory_info().rss / (1024 ** 3)


def main():
    spec = importlib.util.spec_from_file_location("s02f", S02)
    s02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s02)
    offs = np.load(OFFSETS)
    emb = np.load(EMB, mmap_mode="r")
    qemb = np.load(QEMB).astype(np.float32)[:300]
    qemb = qemb / (np.linalg.norm(qemb, axis=1, keepdims=True) + 1e-12)

    # Offline: stream the corpus and extract entities without materializing the
    # global index (the 16 GB host cannot hold 1M x up-to-8 entity sets).  Online
    # scoring only ever needs the top-50 local graph, built below on the fly.
    t0 = time.time(); n_entity_texts = 0; total_mentions = 0
    with JSONL.open(encoding="utf-8") as f:
        for line in f:
            ents = s02.extract_entities(json.loads(line)["text"])
            total_mentions += len(ents)
            n_entity_texts += 1
    t_extract = time.time() - t0
    t_read = 0.0; t_index = 0.0
    mem_offline = rss()
    print(f"stream-extract {t_extract:.1f}s over {n_entity_texts} chunks, "
          f"{total_mentions} mentions, rss {mem_offline:.2f} GB", flush=True)

    model, rel_names, node_types, type_to_idx, struct_dim = s02.load_rgcn_model()
    feat_dim = s02.EMB_DIM + len(node_types) + struct_dim
    lat_ret, lat_risk, lat_total = [], [], []
    fh = JSONL.open(encoding="utf-8")
    def read_text(ci: int) -> str:
        fh.seek(int(offs[ci])); return json.loads(fh.readline())["text"]
    for qi in range(len(qemb)):
        t0 = time.perf_counter()
        best_idx, best_scores = [], []
        for start in range(0, N, BLOCK):
            block = np.asarray(emb[start:start + BLOCK], dtype=np.float32)
            s = qemb[qi] @ block.T
            k = min(s02.M, len(s))
            loc = np.argpartition(-s, k - 1)[:k]
            best_idx.extend((start + loc).tolist()); best_scores.extend(s[loc].tolist())
        best_idx = np.array(best_idx); best_scores = np.array(best_scores)
        top50 = best_idx[np.argsort(-best_scores)[: s02.M]].tolist()
        t_ret = (time.perf_counter() - t0) * 1000

        chunk_texts = [read_text(c) for c in top50]  # corpus I/O, excluded from risk time
        t0 = time.perf_counter()
        ents = [s02.extract_entities(t) for t in chunk_texts]
        local_entities = sorted({e for c in ents for e in c})
        n_local = 1 + len(top50) + len(local_entities)
        x = np.zeros((n_local, feat_dim), dtype=np.float32)
        x[0, : s02.EMB_DIM] = qemb[qi]
        x[0, s02.EMB_DIM + type_to_idx["Query"]] = 1.0
        x[0, s02.EMB_DIM + len(node_types) + 4] = 1.0
        for li, ci in enumerate(top50):
            x[1 + li, : s02.EMB_DIM] = emb[ci]
            x[1 + li, s02.EMB_DIM + type_to_idx["Chunk"]] = 1.0
            x[1 + li, s02.EMB_DIM + len(node_types) + 3] = 1.0
        ent_idx = {e: 1 + len(top50) + ei for ei, e in enumerate(local_entities)}
        for e, row in ent_idx.items():
            x[row, s02.EMB_DIM + type_to_idx["Entity"]] = 1.0
        adjs = []
        for rname in rel_names:
            rows, cols = [], []
            if rname == "RETRIEVES":
                rows, cols = [0] * len(top50), list(range(1, 1 + len(top50)))
            elif rname == "MENTIONS":
                for li, es in enumerate(ents):
                    for e in es:
                        if e in ent_idx:
                            rows.append(1 + li); cols.append(ent_idx[e])
            elif rname == "REV_MENTIONS":
                for li, es in enumerate(ents):
                    for e in es:
                        if e in ent_idx:
                            cols.append(1 + li); rows.append(ent_idx[e])
            elif rname == "CO_RETRIEVED_WITH":
                for i in range(len(top50)):
                    for j in range(len(top50)):
                        if i != j:
                            rows.append(1 + i); cols.append(1 + j)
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
        with torch.no_grad():
            model(torch.tensor(x), adjs)
        t_risk = (time.perf_counter() - t0) * 1000
        lat_ret.append(t_ret); lat_risk.append(t_risk); lat_total.append(t_ret + t_risk)
        if (qi + 1) % 50 == 0:
            print(f"{qi+1}/300 ret={np.percentile(lat_ret,50):.1f} risk={np.percentile(lat_risk,50):.1f} "
                  f"total={np.percentile(lat_total,50):.1f} rss={rss():.2f}", flush=True)

    def p(a, q): return round(float(np.percentile(a, q)), 2)
    out = {"tier": "1m-full", "num_chunks": N, "num_queries": len(qemb),
           "entity_stream_extraction_s": round(t_extract, 2),
           "entity_mentions": total_mentions,
           "global_entity_index_materialized": False,
           "note": "Streaming entity extraction over 1M; global index not materialized "
                   "on a 16 GB host. Online path builds the top-50 local graph per query.",
           "peak_memory_offline_gb": round(mem_offline, 2), "peak_memory_online_gb": round(rss(), 2),
           "retrieval_p50_ms": p(lat_ret, 50), "retrieval_p95_ms": p(lat_ret, 95),
           "risk_p50_ms": p(lat_risk, 50), "risk_p95_ms": p(lat_risk, 95),
           "total_p50_ms": p(lat_total, 50), "total_p95_ms": p(lat_total, 95)}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2)); print("wrote", OUT)


if __name__ == "__main__":
    main()
