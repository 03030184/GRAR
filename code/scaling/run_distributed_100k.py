#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Query-parallel 1-process vs 2-process serving at 100K chunks.

Each worker serves a disjoint query shard against the same 100K corpus with the
same retrieval + query-local entity/R-GCN path as the 100K harness. This is a
data-parallel serving comparison, not corpus sharding.
"""
from __future__ import annotations

import importlib.util
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import psutil
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
S02 = ROOT / "scaling" / "02_run_scaling_performance.py"
EMB = HERE / "emb_500k.npy"
JSONL = HERE / "clean_chunks_500k.jsonl"
OFFSETS = HERE / "offsets_500k.npy"
QEMB = Path(r"E:/GraphRAG_MSMARCO_5K/embeddings/poisoned_llm_merged/query_embeddings.npy")
OUT = HERE / "distributed_100k_results.json"
N = 100_000


def read_text(offsets, idx):
    with JSONL.open("rb") as f:
        f.seek(int(offsets[idx]))
        return json.loads(f.readline().decode("utf-8"))["text"]


def worker(qids):
    spec = importlib.util.spec_from_file_location("s02w", S02)
    s02 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s02)
    emb = np.array(np.load(EMB, mmap_mode="r")[:N])
    offs = np.load(OFFSETS)
    qemb = np.load(QEMB).astype(np.float32)[:300]
    qemb = qemb / (np.linalg.norm(qemb, axis=1, keepdims=True) + 1e-12)
    model, rel_names, node_types, type_to_idx, struct_dim = s02.load_rgcn_model()
    feat_dim = s02.EMB_DIM + len(node_types) + struct_dim
    lat = []
    for qi in qids:
        t0 = time.perf_counter()
        s = qemb[qi] @ emb.T
        top50 = [int(x) for x in np.argsort(-s)[: s02.M]]
        t_ret = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        texts = [read_text(offs, i) for i in top50]
        entities = [s02.extract_entities(t) for t in texts]
        local_chunks = top50
        local_entities = sorted({e for c in entities for e in c})
        n_local = 1 + len(local_chunks) + len(local_entities)
        x = np.zeros((n_local, feat_dim), dtype=np.float32)
        x[0, : s02.EMB_DIM] = qemb[qi]
        x[0, s02.EMB_DIM + type_to_idx["Query"]] = 1.0
        x[0, s02.EMB_DIM + len(node_types) + 4] = 1.0
        for li, ci in enumerate(local_chunks):
            x[1 + li, : s02.EMB_DIM] = emb[ci]
            x[1 + li, s02.EMB_DIM + type_to_idx["Chunk"]] = 1.0
            x[1 + li, s02.EMB_DIM + len(node_types) + 3] = 1.0
        ent_idx = {e: 1 + len(local_chunks) + ei for ei, e in enumerate(local_entities)}
        for e, row in ent_idx.items():
            x[row, s02.EMB_DIM + type_to_idx["Entity"]] = 1.0
        adjs = []
        for rname in rel_names:
            rows, cols = [], []
            if rname == "RETRIEVES":
                rows, cols = [0] * len(local_chunks), list(range(1, 1 + len(local_chunks)))
            elif rname == "MENTIONS":
                for li, ents in enumerate(entities):
                    for e in ents:
                        if e in ent_idx:
                            rows.append(1 + li); cols.append(ent_idx[e])
            elif rname == "REV_MENTIONS":
                for li, ents in enumerate(entities):
                    for e in ents:
                        if e in ent_idx:
                            cols.append(1 + li); rows.append(ent_idx[e])
            elif rname == "CO_RETRIEVED_WITH":
                for i in range(len(local_chunks)):
                    for j in range(len(local_chunks)):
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
        lat.append(t_ret + (time.perf_counter() - t0) * 1000)
    rss = psutil.Process().memory_info().rss / (1024 ** 3)
    return {"qids": len(qids), "latencies": lat, "rss_gb": round(rss, 2)}


def summary(res):
    l = np.array([x for r in res for x in r["latencies"]])
    return {"queries": int(len(l)),
            "p50_ms": round(float(np.percentile(l, 50)), 2),
            "p95_ms": round(float(np.percentile(l, 95)), 2),
            "rss_sum_gb": round(float(sum(r["rss_gb"] for r in res)), 2)}


def main():
    qids = list(range(300))
    t0 = time.time(); one = worker(qids); wall_one = time.time() - t0
    s1 = summary([one]); s1["total_wall_s"] = round(wall_one, 2); s1["qps"] = round(300 / wall_one, 1)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = [ex.submit(worker, qids[:150]), ex.submit(worker, qids[150:])]
        two = [f.result() for f in futs]
    wall_two = time.time() - t0
    s2 = summary(two); s2["total_wall_s"] = round(wall_two, 2); s2["qps"] = round(300 / wall_two, 1)

    out = {"corpus_chunks": N, "single_process": s1, "two_process": s2,
           "speedup_wall": round(wall_one / wall_two, 2)}
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2)); print("wrote", OUT)


if __name__ == "__main__":
    main()
