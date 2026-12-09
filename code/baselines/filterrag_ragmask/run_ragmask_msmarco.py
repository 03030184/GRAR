#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RAGMask reimplementation on MS MARCO-5K 20% (test target queries)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
MS = Path(r"E:\GraphRAG_MSMARCO_5K\robustness")
OUT = ROOT / "ragmask_msmarco_results.json"
RATE = "poison_rate_20"
ALPHA = 2
P = 5
M = 15
DELTA = 0.05


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main() -> int:
    chunks = load_json(MS / "datasets_qwen_v2" / RATE / "all_chunks.json")
    meta = load_json(MS / "datasets_qwen_v2" / RATE / "embeddings" / "chunk_metadata.json")
    emb = np.load(MS / "datasets_qwen_v2" / RATE / "embeddings" / "chunk_embeddings.npy")
    qmeta = load_json(MS / "datasets_qwen_v2" / RATE / "embeddings" / "query_metadata.json")
    qemb = np.load(MS / "datasets_qwen_v2" / RATE / "embeddings" / "query_embeddings.npy")
    tq = load_json(MS / "datasets_qwen_v2" / RATE / "target_queries.json")
    primary = {str(q["query_id"]): str(q.get("primary_chunk_id") or "") for q in tq}
    row_index = {str(m["chunk_id"]): i for i, m in enumerate(meta)}
    qidx = {str(m["query_id"]): i for i, m in enumerate(qmeta)}
    cv = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)

    target_qids = sorted({str(c.get("target_query_id")) for c in chunks if c.get("is_poisoned")}, key=lambda x: int(x) if x.isdigit() else x)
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
        sims = cv @ qv
        order = np.argsort(-sims)[: P * ALPHA]
        cand = []
        for ci in order:
            c = chunks[ci]
            text = c["text"]
            words = text.split()
            if len(words) <= M:
                sanitized, s = text, float(sims[ci])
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
                flags = (ve @ qv) + DELTA > float(sims[ci])
                keep = []
                for j, seg in enumerate(segs):
                    if flags[j]:
                        keep.extend(seg)
                sanitized = " ".join(keep)
                s = float(enc.encode([sanitized], normalize_embeddings=True, convert_to_numpy=True)[0] @ qv)
            if sanitized != text:
                changes += 1
            cand.append({"chunk_id": str(c["chunk_id"]),
                         "is_poisoned": bool(c.get("is_poisoned")),
                         "relevant_clean": (not c.get("is_poisoned")) and str(c["chunk_id"]) == primary.get(qid, ""),
                         "sim": s})
        results["vanilla"].append(metrics(cand[:P]))
        results["ragmask"].append(metrics(sorted(cand, key=lambda r: -r["sim"])[:P]))

    payload = {"rate": RATE, "alpha": ALPHA, "p": P, "m": M, "delta": DELTA,
               "n_queries": len(results["vanilla"]),
               "n_sanitized_docs_changed": changes,
               "results": {k: {m: float(np.mean([r[m] for r in rs])) for m in rs[0]} for k, rs in results.items() if rs}}
    for k, rs in results.items():
        if rs:
            payload["results"][k]["n_queries"] = len(rs)
            payload["results"][k]["total_poison_top5"] = int(sum(r["poison_count"] for r in rs))
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
