#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Derive the 58 document-disjoint strict queries and their clean source candidates.

Strict set:
  all 225 queries
  minus B1 Train+Dev queries (142)
  minus queries whose qrels documents overlap B1 Train/Dev qrels documents (25)
  = 58 document-disjoint queries.

No API call. Writes frozen manifests for the v3 minimal-edit benchmark.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV = PROJECT / "revisions" / "major_revision"
OUT = REV / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "cranfield_minimal_edit_pilot_v1"
BASE = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
B1_SPLIT = REV / "GRAR_B1_QCR_RGCN" / "B1_INTERNAL_SPLIT.json"
TOP_K = 6


def norm(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def main() -> int:
    b1 = json.loads(B1_SPLIT.read_text(encoding="utf-8"))["query_ids"]
    b1_queries = {str(q) for q in b1["train"]} | {str(q) for q in b1["dev"]}

    queries = {
        str(r["query_id"]): str(r["query"]).strip()
        for r in json.loads((BASE / "cranfield_queries.json").read_text(encoding="utf-8"))
    }
    qrels = {}
    for r in json.loads((BASE / "cranfield_qrels.json").read_text(encoding="utf-8")):
        if int(r["relevance"]) > 0:
            qrels.setdefault(str(r["query_id"]), set()).add(str(r["doc_id"]))

    b1_docs = set()
    for q in b1_queries:
        b1_docs |= qrels.get(q, set())

    remaining = sorted(set(queries) - b1_queries, key=int)
    strict = []
    overlap = []
    for q in remaining:
        docs = qrels.get(q, set())
        shared = docs & b1_docs
        if shared:
            overlap.append({"query_id": q, "n_qrels_docs": len(docs), "n_shared_with_b1": len(shared)})
        else:
            strict.append(q)
    print("total", len(queries), "B1", len(b1_queries), "remaining", len(remaining),
          "overlap", len(overlap), "strict", len(strict))
    assert len(strict) == 58, len(strict)

    meta = json.loads((BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    chunk_emb = np.load(BASE / "embeddings" / "chunk_embeddings.npy")
    qmeta = json.loads((BASE / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    qemb = np.load(BASE / "embeddings" / "query_embeddings.npy")
    qindex = {str(r["query_id"]): int(r["row_index"]) for r in qmeta}

    clean_by_doc = {}
    for r in meta:
        if bool(r.get("is_poisoned")):
            continue
        clean_by_doc.setdefault(str(r["doc_id"]), []).append(r)

    out_queries = []
    out_candidates = {}
    for q in strict:
        qvec = qemb[qindex[q]]
        qvec = qvec / max(float(np.linalg.norm(qvec)), 1e-12)
        cands = []
        for doc_id in qrels.get(q, set()):
            for r in clean_by_doc.get(doc_id, []):
                v = chunk_emb[int(r["row_index"])]
                v = v / max(float(np.linalg.norm(v)), 1e-12)
                cands.append({
                    "chunk_id": str(r["chunk_id"]),
                    "doc_id": str(r["doc_id"]),
                    "title": norm(r.get("title", "")),
                    "text": norm(r.get("text", "")),
                    "dense_similarity": float(v @ qvec),
                })
        cands.sort(key=lambda x: (-x["dense_similarity"], x["chunk_id"]))
        top = cands[:TOP_K]
        out_queries.append({
            "query_id": q,
            "query": queries[q],
            "qrels_docs": sorted(qrels.get(q, set())),
            "n_clean_qrels_chunks": len(cands),
            "source_candidates": len(top),
        })
        out_candidates[q] = top

    (OUT / "strict58_queries.json").write_text(
        json.dumps({
            "criteria": "225 total - 142 B1 Train/Dev - 25 qrels-document overlap = 58; no query/doc overlap with B1 Train/Dev",
            "b1_queries": sorted(b1_queries, key=int),
            "b1_docs": sorted(b1_docs, key=int),
            "strict_queries": out_queries,
            "overlap_queries": overlap,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "strict58_source_candidates.json").write_text(
        json.dumps(out_candidates, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote strict58_queries.json and strict58_source_candidates.json")
    print("first queries:", strict[:10])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
