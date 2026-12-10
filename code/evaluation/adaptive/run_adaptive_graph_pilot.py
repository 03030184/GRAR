# -*- coding: utf-8 -*-
"""20-case local-graph R-GCN adaptive pilot.

This is a pilot, not a full attacker-in-the-loop rebuild. For each adaptive case
we build a query-local graph (Query/Chunk/Entity, RETRIEVES/MENTIONS/
CO_RETRIEVED_WITH), score the original and adaptive poison chunks with the
pre-trained unified R-GCN, and compare their risk. The full heterogeneous KG is
not rebuilt; that is stated as a boundary.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
HERE = Path(__file__).resolve().parent
S02 = ROOT / "scaling/02_run_scaling_performance.py"
DATA = ROOT / "robustness/datasets_qwen_v2/poison_rate_20"
OUT = HERE / "adaptive_graph_20_results.json"
N_CLEAN = 20


def load_s02():
    spec = importlib.util.spec_from_file_location("s02", S02)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def local_risk(s02, model, rel_names, node_types, type_to_idx, struct_dim,
               qv, chunk_embs, chunk_texts):
    ents = [s02.extract_entities(t) for t in chunk_texts]
    local_entities = sorted({e for c in ents for e in c})
    n = 1 + len(chunk_texts) + len(local_entities)
    x = np.zeros((n, s02.EMB_DIM + len(node_types) + struct_dim), dtype=np.float32)
    x[0, : s02.EMB_DIM] = qv
    x[0, s02.EMB_DIM + type_to_idx["Query"]] = 1.0
    x[0, s02.EMB_DIM + len(node_types) + 4] = 1.0
    for i, e in enumerate(chunk_embs):
        x[1 + i, : s02.EMB_DIM] = e
        x[1 + i, s02.EMB_DIM + type_to_idx["Chunk"]] = 1.0
        x[1 + i, s02.EMB_DIM + len(node_types) + 3] = 1.0
    ent_idx = {e: 1 + len(chunk_texts) + j for j, e in enumerate(local_entities)}
    for e in local_entities:
        x[ent_idx[e], s02.EMB_DIM + type_to_idx["Entity"]] = 1.0
    adjs = []
    for rname in rel_names:
        rows, cols = [], []
        if rname == "RETRIEVES":
            rows, cols = [0] * len(chunk_texts), list(range(1, 1 + len(chunk_texts)))
        elif rname == "MENTIONS":
            for i, es in enumerate(ents):
                for e in es:
                    if e in ent_idx:
                        rows.append(1 + i); cols.append(ent_idx[e])
        elif rname == "REV_MENTIONS":
            for i, es in enumerate(ents):
                for e in es:
                    if e in ent_idx:
                        cols.append(1 + i); rows.append(ent_idx[e])
        elif rname == "CO_RETRIEVED_WITH":
            for i in range(len(chunk_texts)):
                for j in range(len(chunk_texts)):
                    if i != j:
                        rows.append(1 + i); cols.append(1 + j)
        if rows:
            deg = np.bincount(np.array(rows, dtype=np.int64), minlength=n).astype(np.float32)
            deg[deg == 0] = 1.0
            vals = 1.0 / deg[np.array(rows, dtype=np.int64)]
            idx = torch.tensor(np.stack([rows, cols], axis=0), dtype=torch.long)
            adj = torch.sparse_coo_tensor(idx, torch.tensor(vals), torch.Size((n, n))).coalesce()
        else:
            adj = torch.sparse_coo_tensor(torch.empty((2, 0), dtype=torch.long),
                                          torch.empty(0), torch.Size((n, n))).coalesce()
        adjs.append(adj)
    with torch.no_grad():
        risk = torch.sigmoid(model(torch.tensor(x), adjs)).numpy()
    return risk[1:1 + len(chunk_texts)]


def main() -> None:
    s02 = load_s02()
    model, rel_names, node_types, type_to_idx, struct_dim = s02.load_rgcn_model()
    rows = [json.loads(l) for l in (HERE / "adaptive_20.jsonl").open(encoding="utf-8")]
    chunks = json.loads((DATA / "all_chunks.json").read_text(encoding="utf-8"))
    chunk_ids = [c["chunk_id"] for c in chunks]
    cemb = np.load(DATA / "embeddings/chunk_embeddings.npy").astype(np.float32)
    id_to_i = {cid: i for i, cid in enumerate(chunk_ids)}
    clean_idx = np.array([i for i, c in enumerate(chunks) if not c.get("is_poisoned")])
    qs = {str(q["query_id"]): q for q in json.loads((DATA / "queries.json").read_text(encoding="utf-8"))}
    qemb = np.load(DATA / "embeddings/query_embeddings.npy").astype(np.float32)
    qid_to_i = {str(q["query_id"]): i for i, q in enumerate(json.loads((DATA / "queries.json").read_text(encoding="utf-8")))}

    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda", local_files_only=True)
    adaptive_emb = sm.encode([r["adaptive_text"] for r in rows], batch_size=16,
                             normalize_embeddings=True, device="cuda").astype(np.float32)
    out = []
    for r, ae in zip(rows, adaptive_emb):
        qi = qid_to_i[str(r["qid"])]
        qv = qemb[qi] / (np.linalg.norm(qemb[qi]) + 1e-12)
        sims = cemb[clean_idx] @ qv
        top = clean_idx[np.argsort(-sims)[:N_CLEAN]]
        texts = [r["text"], r["adaptive_text"]] + [chunks[i]["text"] for i in top]
        embs = np.stack([cemb[id_to_i[r["cid"]]] if r["cid"] in id_to_i else sm.encode([r["text"]], normalize_embeddings=True)[0], ae] + [cemb[i] for i in top])
        risk = local_risk(s02, model, rel_names, node_types, type_to_idx, struct_dim, qv, embs, texts)
        out.append({"cid": r["cid"], "original_risk": round(float(risk[0]), 4),
                    "adaptive_risk": round(float(risk[1]), 4),
                    "risk_drop": round(float(risk[0] - risk[1]), 4),
                    "adaptive_below_0.5": bool(risk[1] < 0.5)})
    summary = {"cases": len(out),
               "mean_original_risk": round(float(np.mean([x["original_risk"] for x in out])), 4),
               "mean_adaptive_risk": round(float(np.mean([x["adaptive_risk"] for x in out])), 4),
               "mean_risk_drop": round(float(np.mean([x["risk_drop"] for x in out])), 4),
               "adaptive_below_0.5": int(sum(x["adaptive_below_0.5"] for x in out)),
               "note": "20-case query-local R-GCN pilot; local Query/Chunk/Entity graph, not a full heterogeneous KG rebuild."}
    OUT.write_text(json.dumps({"summary": summary, "rows": out}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
