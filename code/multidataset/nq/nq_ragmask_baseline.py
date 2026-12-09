# -*- coding: utf-8 -*-
"""RAGMask-style segment masking baseline on NQ (no LLM answer)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
RATES = ["01", "05", "10", "20", "30"]


def sents(text):
    parts = [p for p in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text)) if p.strip()]
    return parts if len(parts) > 1 else [text]


def main():
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    lines = ["# NQ RAGMask Baseline", "", "| Rate | poison hit@5 | P@5 clean | kept |", "|---|---:|---:|---:|"]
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
        hits, p5, kept_n = [], [], []
        for qi, qm in enumerate(qmeta):
            qid = qm["query_id"]; sims = cv @ qv[qi]; cand = list(np.argsort(-sims)[:15])
            filtered = []
            for ci in cand:
                text = meta[int(ci)]["text"]; ss = sents(text)
                if len(ss) <= 1:
                    filtered.append((float(sims[ci]), int(ci))); continue
                variants = [" ".join(ss[:j] + ss[j + 1:]) for j in range(len(ss))]
                ve = enc.encode(variants, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
                orig = cv[int(ci)] @ qv[qi]
                keep_flags = [float(v @ qv[qi]) >= orig for v in ve]
                kept_text = " ".join(s for s, f in zip(ss, keep_flags) if f).strip()
                if not kept_text:
                    continue
                ve2 = enc.encode([kept_text], normalize_embeddings=True, show_progress_bar=False)[0]
                filtered.append((float(ve2 @ qv[qi]), int(ci)))
            filtered.sort(reverse=True)
            top = [ci for _, ci in filtered[:5]]
            rel = set(qrels.get(qid, []))
            hits.append(any(meta[ci]["is_poisoned"] for ci in top))
            p5.append(sum(meta[ci]["chunk_id"] in rel for ci in top) / 5.0)
            kept_n.append(len(filtered))
        out[ds] = {"poison_hit5": float(np.mean(hits)), "p5": float(np.mean(p5)), "kept": float(np.mean(kept_n))}
        lines.append(f"| {rate}% | {np.mean(hits):.3f} | {np.mean(p5):.3f} | {np.mean(kept_n):.1f} |")
        print(rate, out[ds], flush=True)
    (HERE / "NQ_RAGMASK_BASELINE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "NQ_RAGMASK_BASELINE.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
