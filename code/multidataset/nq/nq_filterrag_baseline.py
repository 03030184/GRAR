# -*- coding: utf-8 -*-
"""FilterRAG exact frequency-density baseline on NQ (query-only, no LLM answer)."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RATES = ["01", "05", "10", "20", "30"]
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def toks(s):
    return [w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP and len(w) > 2]


def fd(query, doc):
    qa = set(toks(query))
    dt = toks(doc)
    if not qa or not dt:
        return 0.0
    cnt = Counter(dt)
    return sum(cnt[w] for w in qa & set(dt)) / len(set(dt))


def main():
    lines = ["# NQ FilterRAG Exact Baseline", "", "| Rate | epsilon | poison hit@5 | P@5 clean | kept |", "|---|---:|---:|---:|---:|"]
    out = {}
    for rate in RATES:
        ds = f"nq_pilot_{rate}"
        base = HERE / "datasets" / ds / "embeddings"
        emb = np.load(base / "chunk_embeddings.npy").astype(np.float32)
        qemb = np.load(base / "query_embeddings.npy").astype(np.float32)
        meta = json.loads((base / "chunk_metadata.json").read_text(encoding="utf-8"))
        qmeta = json.loads((base / "query_metadata.json").read_text(encoding="utf-8"))
        qrels = json.loads((HERE / "datasets" / ds / "qrels.json").read_text(encoding="utf-8"))
        cv = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        qv = qemb / np.maximum(np.linalg.norm(qemb, axis=1, keepdims=True), 1e-12)
        out[ds] = {}
        for eps in (0.2, 0.3, 0.5):
            hits, p5, kept_n = [], [], []
            for qi, qm in enumerate(qmeta):
                qid = qm["query_id"]; sims = cv @ qv[qi]
                cand = np.argsort(-sims)[:15]
                kept = [ci for ci in cand if fd(qm["query"], meta[int(ci)]["text"]) < eps]
                top = kept[:5]
                rel = set(qrels.get(qid, []))
                hits.append(any(meta[int(ci)]["is_poisoned"] for ci in top))
                p5.append(sum(meta[int(ci)]["chunk_id"] in rel for ci in top) / 5.0)
                kept_n.append(len(kept))
            out[ds][str(eps)] = {"poison_hit5": float(np.mean(hits)), "p5": float(np.mean(p5)), "kept": float(np.mean(kept_n))}
            lines.append(f"| {rate}% | {eps} | {np.mean(hits):.3f} | {np.mean(p5):.3f} | {np.mean(kept_n):.1f} |")
    (HERE / "NQ_FILTERRAG_BASELINE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "NQ_FILTERRAG_BASELINE.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote NQ_FILTERRAG_BASELINE.md")


if __name__ == "__main__":
    main()
