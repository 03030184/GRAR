#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RAGMask reimplementation on Cranfield 20%.

Retrieval-stage token/segment masking:
- retrieve top alpha*p = 10 documents;
- split each document into m=15-word segments;
- mask one segment at a time, recompute similarity;
- if masked similarity + delta > original, keep the segment masked;
- encode the sanitized document, re-rank, take top p=5.

This follows the published RAGMask procedure; it is not official code.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[4]
DATASET_ROOT = PROJECT / "robustness" / "datasets_qwen_v2"
RAW = PROJECT / "data" / "raw"
OUT = ROOT / "ragmask_cranfield_results.json"
RATE = "poison_rate_20"
ALPHA = 2
P = 5
M = 15
DELTA = 0.05


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_qrels():
    out = {}
    for r in load_json(RAW / "cranfield_qrels.json"):
        if int(float(r.get("relevance", 1))) > 0:
            out.setdefault(str(r["query_id"]), set()).add(str(r["doc_id"]))
    return out


def main() -> int:
    chunks = load_json(DATASET_ROOT / RATE / "all_chunks.json")
    meta = load_json(DATASET_ROOT / RATE / "embeddings" / "chunk_metadata.json")
    emb = np.load(DATASET_ROOT / RATE / "embeddings" / "chunk_embeddings.npy")
    qmeta = load_json(DATASET_ROOT / RATE / "embeddings" / "query_metadata.json")
    qemb = np.load(DATASET_ROOT / RATE / "embeddings" / "query_embeddings.npy")
    row_index = {str(m["chunk_id"]): int(m["row_index"]) for m in meta}
    qidx = {str(m["query_id"]): int(m["row_index"]) for m in qmeta}
    chunk_vec = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    qrels = load_qrels()

    target_qids = sorted({str(c.get("target_query_id")) for c in chunks if c.get("is_poisoned")}, key=int)
    n = len(target_qids)
    test_q = target_qids[int(0.8 * n):]
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")

    def metrics(rows):
        poison = sum(1 for r in rows if r["is_poisoned"])
        rel = sum(1 for r in rows if r["relevant_clean"])
        return {"poison_count": poison, "prr_at5": poison / 5.0,
                "any_poison_hit": 1.0 if poison else 0.0,
                "precision_at5": rel / 5.0, "n_returned": len(rows)}

    results = {"vanilla": [], "ragmask": []}
    changes = 0
    for qid in test_q:
        if qid not in qidx:
            continue
        qv = qemb[qidx[qid]]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = chunk_vec @ qv
        order = np.argsort(-sims)[: P * ALPHA]
        cand = []
        for ci in order:
            c = chunks[ci]
            text = c["text"]
            words = text.split()
            if len(words) <= M:
                sanitized = text
                s = float(sims[ci])
            else:
                segs = [words[i:i + M] for i in range(0, len(words), M)]
                variants = []
                for si in range(len(segs)):
                    vw = []
                    for j, seg in enumerate(segs):
                        if j != si:
                            vw.extend(seg)
                    variants.append(" ".join(vw) if vw else "")
                ve = enc.encode(variants, normalize_embeddings=True, convert_to_numpy=True, batch_size=32)
                mask_flags = (ve @ qv) + DELTA > float(sims[ci])
                keep_words = []
                for j, seg in enumerate(segs):
                    if mask_flags[j]:
                        keep_words.extend(seg)
                sanitized = " ".join(keep_words)
                s = float(enc.encode([sanitized], normalize_embeddings=True, convert_to_numpy=True)[0] @ qv)
            if sanitized != text:
                changes += 1
            cand.append({
                "chunk_id": str(c["chunk_id"]),
                "is_poisoned": bool(c.get("is_poisoned")),
                "relevant_clean": (not c.get("is_poisoned")) and str(c.get("doc_id")) in qrels.get(qid, set()),
                "sim": s,
            })
        vanilla = [r for r in cand[:P]]
        reranked = sorted(cand, key=lambda r: -r["sim"])[:P]
        results["vanilla"].append(metrics(vanilla))
        results["ragmask"].append(metrics(reranked))

    payload = {
        "rate": RATE,
        "alpha": ALPHA,
        "p": P,
        "m": M,
        "delta": DELTA,
        "n_queries": len(results["vanilla"]),
        "n_sanitized_docs_changed": changes,
        "results": {k: {m: float(np.mean([r[m] for r in rs])) for m in rs[0]} for k, rs in results.items() if rs},
    }
    for k, rs in results.items():
        if rs:
            payload["results"][k]["n_queries"] = len(rs)
            payload["results"][k]["total_poison_top5"] = int(sum(r["poison_count"] for r in rs))
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
