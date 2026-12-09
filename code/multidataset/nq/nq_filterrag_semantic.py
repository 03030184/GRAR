# -*- coding: utf-8 -*-
"""FilterRAG semantic frequency-density baseline on NQ (query-only)."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
RATES = ["01", "05", "10", "20", "30"]
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def toks(s):
    return [w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP and len(w) > 2]


def main():
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    lines = ["# NQ FilterRAG Semantic Baseline", "", "| Rate | epsilon | poison hit@5 | P@5 clean | kept |", "|---|---:|---:|---:|---:|"]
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
        qv_all = qemb / np.maximum(np.linalg.norm(qemb, axis=1, keepdims=True), 1e-12)
        # global word vectors
        vocab = sorted({w for m in meta for w in toks(m["text"])} | {w for q in qmeta for w in toks(q["query"])})
        wv = enc.encode(vocab, normalize_embeddings=True, batch_size=512, show_progress_bar=False)
        wvec = {w: wv[i] for i, w in enumerate(vocab)}
        out[ds] = {}
        for eps in (0.2, 0.3, 0.4, 0.5, 0.6):
            hits, p5, kept_n = [], [], []
            for qi, qm in enumerate(qmeta):
                qid = qm["query_id"]; sims = cv @ qv_all[qi]
                qa = sorted(set(toks(qm["query"])))
                qvec = np.stack([wvec[w] for w in qa]) if qa else None
                cand = np.argsort(-sims)[:15]
                kept = []
                for ci in cand:
                    dt = toks(meta[int(ci)]["text"]); uniq = sorted(set(dt))
                    if qvec is None or not uniq:
                        fd = 0.0
                    else:
                        dvec = np.stack([wvec[w] for w in uniq])
                        matched = {uniq[j] for j in range(len(uniq)) if (qvec @ dvec[j] >= 0.6).any()}
                        cnt = Counter(dt)
                        fd = sum(cnt[w] for w in matched) / len(uniq)
                    if fd < eps:
                        kept.append(int(ci))
                top = kept[:5]
                rel = set(qrels.get(qid, []))
                hits.append(any(meta[ci]["is_poisoned"] for ci in top))
                p5.append(sum(meta[ci]["chunk_id"] in rel for ci in top) / 5.0)
                kept_n.append(len(kept))
            out[ds][str(eps)] = {"poison_hit5": float(np.mean(hits)), "p5": float(np.mean(p5)), "kept": float(np.mean(kept_n))}
            lines.append(f"| {rate}% | {eps} | {np.mean(hits):.3f} | {np.mean(p5):.3f} | {np.mean(kept_n):.1f} |")
        print(rate, out[ds], flush=True)
    (HERE / "NQ_FILTERRAG_SEMANTIC.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "NQ_FILTERRAG_SEMANTIC.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote NQ_FILTERRAG_SEMANTIC.md")


if __name__ == "__main__":
    main()
