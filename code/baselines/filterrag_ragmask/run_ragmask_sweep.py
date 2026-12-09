#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RAGMask parameter sweep on Cranfield 20% test target queries."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[4]
DATASET = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
OUT = ROOT / "ragmask_cranfield_sweep.json"
ALPHA = 2
P = 5
MS = [10, 15, 20, 25]
DELTAS = [0.01, 0.05, 0.10]


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main() -> int:
    chunks = load_json(DATASET / "all_chunks.json")
    meta = load_json(DATASET / "embeddings" / "chunk_metadata.json")
    emb = np.load(DATASET / "embeddings" / "chunk_embeddings.npy")
    qmeta = load_json(DATASET / "embeddings" / "query_metadata.json")
    qemb = np.load(DATASET / "embeddings" / "query_embeddings.npy")
    row_index = {str(m["chunk_id"]): int(m["row_index"]) for m in meta}
    qidx = {str(m["query_id"]): int(m["row_index"]) for m in qmeta}
    cv = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    target_qids = sorted({str(c.get("target_query_id")) for c in chunks if c.get("is_poisoned")}, key=int)
    n = len(target_qids)
    test_q = target_qids[int(0.8 * n):]
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cuda")

    # Cache candidates per query.
    qcache = []
    for qid in test_q:
        if qid not in qidx:
            continue
        qv = qemb[qidx[qid]]; qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = cv @ qv
        order = np.argsort(-sims)[: P * ALPHA]
        cand = []
        for ci in order:
            c = chunks[ci]
            cand.append({"chunk_id": str(c["chunk_id"]), "text": c["text"],
                         "is_poisoned": bool(c.get("is_poisoned")), "sim": float(sims[ci])})
        own = next((str(c["chunk_id"]) for c in chunks if c.get("is_poisoned") and str(c.get("target_query_id")) == qid), "")
        qcache.append({"qid": qid, "qv": qv, "cand": cand, "own": own})

    base_top5 = {q["qid"]: any(r["chunk_id"] == q["own"] for r in q["cand"][:5]) for q in qcache}

    def metrics(rows, own_id, qid, is_ragmask=False):
        kept = rows[:5]
        in_top5 = any(r["chunk_id"] == own_id for r in kept)
        return {"own_top5": int(in_top5),
                "own_filtered": int(is_ragmask and base_top5.get(qid, False) and not in_top5),
                "clean5": sum(1 for r in kept if not r["is_poisoned"]),
                "n_returned": len(kept)}

    out = []
    for m in MS:
        for delta in DELTAS:
            ms = []
            for q in qcache:
                cand = []
                for r in q["cand"]:
                    words = r["text"].split()
                    if len(words) <= m:
                        sanitized, s = r["text"], r["sim"]
                    else:
                        segs = [words[i:i + m] for i in range(0, len(words), m)]
                        variants = []
                        for si in range(len(segs)):
                            vw = []
                            for j, seg in enumerate(segs):
                                if j != si:
                                    vw.extend(seg)
                            variants.append(" ".join(vw) if vw else "")
                        ve = enc.encode(variants, normalize_embeddings=True, convert_to_numpy=True, batch_size=64)
                        flags = (ve @ q["qv"]) + delta > r["sim"]
                        keep = []
                        for j, seg in enumerate(segs):
                            if flags[j]:
                                keep.extend(seg)
                        sanitized = " ".join(keep)
                        s = float(enc.encode([sanitized], normalize_embeddings=True, convert_to_numpy=True)[0] @ q["qv"])
                    cand.append({"chunk_id": r["chunk_id"], "is_poisoned": r["is_poisoned"], "sim": s})
                ms.append(metrics(sorted(cand, key=lambda x: -x["sim"]), q["own"], q["qid"], True))
            out.append({
                "m": m, "delta": delta, "alpha": ALPHA, "p": P, "n_queries": len(ms),
                "own_top5": int(sum(r["own_top5"] for r in ms)),
                "own_filtered": int(sum(r["own_filtered"] for r in ms)),
                "mean_clean5": float(np.mean([r["clean5"] for r in ms])),
                "mean_returned": float(np.mean([r["n_returned"] for r in ms])),
            })
            print(json.dumps(out[-1]), flush=True)
    # vanilla reference
    van = [metrics(q["cand"], q["own"], q["qid"]) for q in qcache]
    payload = {"vanilla": {"n_queries": len(van), "own_top5": int(sum(r["own_top5"] for r in van)),
                           "own_filtered": 0, "mean_clean5": float(np.mean([r["clean5"] for r in van])),
                           "mean_returned": float(np.mean([r["n_returned"] for r in van]))},
               "sweep": out}
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
