#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""500K scale check: chunked retrieval over 500K passages + local R-GCN risk.

Memory-lean: passages stay in JSONL with a byte-offset index; embeddings are a
disk-backed memmap. Each query scans the corpus in 50K blocks, merges top-50,
then runs the same query-local R-GCN/risk re-ranking as the 100K harness.
"""
from __future__ import annotations

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
S02 = ROOT / "scaling" / "02_run_scaling_performance.py"
spec = importlib.util.spec_from_file_location("scaling02_500k", S02)
s02 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s02)

JSONL = HERE / "clean_chunks_500k.jsonl"
EMB = HERE / "emb_500k.npy"
OFFSETS = HERE / "offsets_500k.npy"
QUERIES = ROOT / "scaling" / "corpora" / "target_queries.json"
OUT = HERE / "scaling_500k_results.json"
N = 500_000
BLOCK = 50_000


def build_offsets():
    offs = []
    with JSONL.open("rb") as f:
        for _ in range(N):
            offs.append(f.tell())
            f.readline()
    np.save(OFFSETS, np.array(offs, dtype=np.int64))
    return np.array(offs, dtype=np.int64)


def encode_corpus():
    from sentence_transformers import SentenceTransformer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    emb = np.lib.format.open_memmap(EMB, mode="w+", dtype=np.float32, shape=(N, 384))
    texts = []
    idx = 0
    with JSONL.open(encoding="utf-8") as f:
        for line in f:
            texts.append(json.loads(line)["text"])
            if len(texts) >= 512:
                arr = model.encode(texts, batch_size=256, show_progress_bar=False,
                                   normalize_embeddings=True, device=device).astype(np.float32)
                emb[idx:idx + len(texts)] = arr
                idx += len(texts); texts = []
                if idx % 50_000 == 0:
                    print("encoded", idx, flush=True)
    if texts:
        arr = model.encode(texts, batch_size=256, show_progress_bar=False,
                           normalize_embeddings=True, device=device).astype(np.float32)
        emb[idx:idx + len(texts)] = arr; idx += len(texts)
    emb.flush()
    print("encoded total", idx, flush=True)
    return model, np.load(EMB, mmap_mode="r")


def read_text(offsets, idx):
    with JSONL.open("rb") as f:
        f.seek(int(offsets[idx]))
        return json.loads(f.readline().decode("utf-8"))["text"]


def main():
    offs = np.load(OFFSETS) if OFFSETS.exists() else build_offsets()
    model, emb = encode_corpus() if not EMB.exists() else (None, np.load(EMB, mmap_mode="r"))
    from sentence_transformers import SentenceTransformer
    if model is None:
        model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                    device="cuda" if torch.cuda.is_available() else "cpu")
    queries = json.load(open(QUERIES, encoding="utf-8"))[:300]
    qemb = model.encode([q["query"] for q in queries], batch_size=128, show_progress_bar=False,
                        normalize_embeddings=True,
                        device="cuda" if torch.cuda.is_available() else "cpu").astype(np.float32)

    model_rgcn, rel_names, node_types, type_to_idx, struct_dim = s02.load_rgcn_model()
    feat_dim = s02.EMB_DIM + len(node_types) + struct_dim
    lat_ret, lat_risk, lat_total = [], [], []
    for qi in range(len(queries)):
        t0 = time.perf_counter()
        best_idx, best_scores = [], []
        for start in range(0, N, BLOCK):
            block = np.asarray(emb[start:start + BLOCK], dtype=np.float32)
            s = qemb[qi] @ block.T
            k = min(s02.M, len(s))
            loc = np.argpartition(-s, k - 1)[:k]
            best_idx.extend((start + loc).tolist())
            best_scores.extend(s[loc].tolist())
        best_idx = np.array(best_idx); best_scores = np.array(best_scores)
        top50 = best_idx[np.argsort(-best_scores)[: s02.M]].tolist()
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
        # The risk-only check uses the same local MENTIONS/RETRIEVES/co-retrieval graph.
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
            risk = torch.sigmoid(model_rgcn(torch.tensor(x), adjs)).numpy()[1:1 + len(local_chunks)]
        t_risk = (time.perf_counter() - t0) * 1000
        lat_ret.append(t_ret); lat_risk.append(t_risk); lat_total.append(t_ret + t_risk)
        if (qi + 1) % 50 == 0:
            print(f"{qi+1}/300 ret_p50={np.percentile(lat_ret,50):.1f} "
                  f"risk_p50={np.percentile(lat_risk,50):.1f} "
                  f"total_p50={np.percentile(lat_total,50):.1f}", flush=True)

    def pct(a, p): return float(np.percentile(a, p))
    res = {"tier": "500k", "num_chunks": N, "num_queries": len(queries),
           "retrieval_p50_ms": round(pct(lat_ret, 50), 2), "retrieval_p95_ms": round(pct(lat_ret, 95), 2),
           "risk_p50_ms": round(pct(lat_risk, 50), 2), "risk_p95_ms": round(pct(lat_risk, 95), 2),
           "total_p50_ms": round(pct(lat_total, 50), 2), "total_p95_ms": round(pct(lat_total, 95), 2)}
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=2)
    print(json.dumps(res, indent=2)); print("wrote", OUT)


if __name__ == "__main__":
    main()
