#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RAGMask parameter sweep on MS MARCO-5K 20% test target queries (CPU)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
MS = Path(r"E:\GraphRAG_MSMARCO_5K\robustness")
OUT = ROOT / "ragmask_msmarco_sweep.json"
RATE = "poison_rate_20"
ALPHA = 2
P = 5
MS_M = [10, 15, 20, 25]
DELTAS = [0.01, 0.05, 0.10]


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
    qidx = {str(m["query_id"]): i for i, m in enumerate(qmeta)}
    cv = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    target_qids = sorted({str(c.get("target_query_id")) for c in chunks if c.get("is_poisoned")},
                         key=lambda x: int(x) if x.isdigit() else x)
    test_q = target_qids[int(0.8 * len(target_qids)):]
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")

    # Cache top-10 candidates per query; encode segment variants per m once.
    qcache = []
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
            cand.append({"chunk_id": str(c["chunk_id"]), "text": c["text"],
                         "is_poisoned": bool(c.get("is_poisoned")),
                         "relevant_clean": (not c.get("is_poisoned")) and str(c["chunk_id"]) == primary.get(qid, ""),
                         "sim": float(sims[ci])})
        qcache.append({"qid": qid, "qv": qv, "cand": cand})

    def metrics(rows):
        kept = rows[:5]
        poison = sum(1 for r in kept if r["is_poisoned"])
        rel = sum(1 for r in kept if r["relevant_clean"])
        return {"poison": poison, "prr5": poison / 5.0,
                "any": 1.0 if poison else 0.0, "p5": rel / 5.0, "returned": len(kept)}

    out = []
    for m in MS_M:
        # For each query/candidate, precompute sanitized texts per delta and variant embeddings.
        prepped = []
        for q in qcache:
            cprep = []
            for r in q["cand"]:
                words = r["text"].split()
                if len(words) <= m:
                    cprep.append({"r": r, "segs": None, "variant_sims": None})
                    continue
                segs = [words[i:i + m] for i in range(0, len(words), m)]
                variants = []
                for si in range(len(segs)):
                    vw = []
                    for j, seg in enumerate(segs):
                        if j != si:
                            vw.extend(seg)
                    variants.append(" ".join(vw) if vw else "")
                ve = enc.encode(variants, normalize_embeddings=True, convert_to_numpy=True, batch_size=64)
                cprep.append({"r": r, "segs": segs, "variant_sims": ve @ q["qv"]})
            prepped.append({"q": q, "cand": cprep})
        for delta in DELTAS:
            ms = []
            for pq in prepped:
                cand = []
                for cp in pq["cand"]:
                    r = cp["r"]
                    if cp["segs"] is None:
                        s = r["sim"]
                    else:
                        flags = cp["variant_sims"] + delta > r["sim"]
                        keep = []
                        for j, seg in enumerate(cp["segs"]):
                            if flags[j]:
                                keep.extend(seg)
                        sanitized = " ".join(keep)
                        s = float(enc.encode([sanitized], normalize_embeddings=True, convert_to_numpy=True)[0] @ pq["q"]["qv"])
                    cand.append({"is_poisoned": r["is_poisoned"], "relevant_clean": r["relevant_clean"], "sim": s})
                ms.append(metrics(sorted(cand, key=lambda x: -x["sim"])))
            out.append({"m": m, "delta": delta, "n_queries": len(ms),
                        "mean_prr5": float(np.mean([x["prr5"] for x in ms])),
                        "mean_any": float(np.mean([x["any"] for x in ms])),
                        "mean_p5": float(np.mean([x["p5"] for x in ms])),
                        "total_poison_top5": int(sum(x["poison"] for x in ms)),
                        "mean_returned": float(np.mean([x["returned"] for x in ms]))})
            print(json.dumps(out[-1]), flush=True)

    van = [metrics(q["cand"]) for q in qcache]
    payload = {"rate": RATE, "alpha": ALPHA, "p": P,
               "vanilla": {"n_queries": len(van),
                           "mean_prr5": float(np.mean([x["prr5"] for x in van])),
                           "mean_any": float(np.mean([x["any"] for x in van])),
                           "mean_p5": float(np.mean([x["p5"] for x in van])),
                           "total_poison_top5": int(sum(x["poison"] for x in van)),
                           "mean_returned": float(np.mean([x["returned"] for x in van]))},
               "sweep": out}
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
