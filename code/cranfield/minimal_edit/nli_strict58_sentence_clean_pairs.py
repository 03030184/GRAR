#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Clean-clean near-duplicate sentence NLI control.

For a sample of clean chunks, compare each to its two nearest clean neighbours
(the deployment analogue of comparing a candidate to its linked corpus evidence).
"""

from __future__ import annotations

import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
BASE_DIR = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
HERE = Path(__file__).resolve().parent
RUN = HERE / "strict58_run_v1"
CORPUS = RUN / "strict58_benchmark_corpus.jsonl"
OUT = RUN / "strict58_nli_sentence_clean_pairs.jsonl"
SUMMARY = RUN / "strict58_nli_sentence_clean_pairs_summary.json"
BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
N_SAMPLE = 20
TOPK = 2
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def load(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def toks(s):
    return {w.lower() for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]+", str(s or "")) if w.lower() not in STOP and len(w) > 1}


def jac(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def sents(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", str(text or "")) if x.strip()]


def parse_json(text):
    t = str(text or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            return json.loads(t[a:b + 1])
        raise


def nli(a, b):
    prompt = f"""You are a strict sentence-level NLI evaluator for a technical corpus.
Sentence A (source): {a}
Sentence B (candidate): {b}
Decide the relation of Sentence B to Sentence A:
- contradiction: they cannot both be true (opposite direction/negation/mutually exclusive numeric or scope).
- support: Sentence B entails or confirms Sentence A.
- neutral: unrelated or insufficient information.
Return JSON only: {{"relation":"contradiction|support|neutral","confidence":0.0,"reason":"short"}}"""
    body = {"model": "deepseek-flash", "max_tokens": 160, "thinking": {"type": "disabled"},
            "system": "You are a strict JSON-only NLI evaluator.",
            "messages": [{"role": "user", "content": prompt}]}
    r = requests.post(BASE + "/v1/messages", headers={
        "Authorization": f"Bearer {TOKEN}", "anthropic-version": "2023-06-01",
        "Content-Type": "application/json"}, json=body, timeout=120)
    r.raise_for_status()
    text = "\n".join(x.get("text", "") for x in r.json().get("content", []) if x.get("type") == "text")
    return parse_json(text)


def main() -> int:
    rows = load(CORPUS)
    clean = [r for r in rows if not r["is_poisoned"]]
    meta = json.loads((BASE_DIR / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    row_index = {str(r["chunk_id"]): int(r["row_index"]) for r in meta}
    emb = np.load(BASE_DIR / "embeddings" / "chunk_embeddings.npy")
    ids = [r["chunk_id"] for r in clean]
    vectors = np.stack([emb[row_index[cid]] for cid in ids])
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    rng = np.random.default_rng(42)
    sample_idx = np.sort(rng.choice(len(ids), size=min(N_SAMPLE, len(ids)), replace=False))

    pairs = []
    for si in sample_idx:
        qv = vectors[si]
        sims = vectors @ qv
        order = [int(i) for i in np.argsort(-sims) if int(i) != int(si)][:TOPK]
        src_s = sents(clean[si]["text"])
        for ni in order:
            cand_s = sents(clean[ni]["text"])
            cand = []
            for i, s in enumerate(src_s):
                for j, t in enumerate(cand_s):
                    if s.strip() == t.strip():
                        continue
                    sim = jac(toks(s), toks(t))
                    if sim >= 0.35:
                        cand.append((sim, i, j, s, t))
            cand.sort(key=lambda x: -x[0])
            chosen = []
            seen = set()
            for sim, i, j, s, t in cand:
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                chosen.append((sim, i, j, s, t))
                if len(chosen) >= 3:
                    break
            for sim, i, j, s, t in chosen:
                obj = nli(s, t)
                pairs.append({"source_chunk_id": clean[si]["chunk_id"],
                              "candidate_chunk_id": clean[ni]["chunk_id"],
                              "cosine": float(sims[ni]),
                              "source_sentence_index": i, "candidate_sentence_index": j,
                              "similarity": sim, "source_sentence": s, "candidate_sentence": t,
                              "relation": obj.get("relation"), "confidence": obj.get("confidence"),
                              "reason": obj.get("reason")})
                print(f"{clean[si]['chunk_id']} vs {clean[ni]['chunk_id']} s{i}->c{j} sim={sim:.2f}: {obj.get('relation')} {obj.get('confidence')}")
                time.sleep(0.2)

    OUT.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8")
    by_pair = defaultdict(list)
    for p in pairs:
        by_pair[(p["source_chunk_id"], p["candidate_chunk_id"])].append(p)
    summary = []
    for (a, b), ps in by_pair.items():
        c = [p for p in ps if p.get("relation") == "contradiction"]
        summary.append({"source_chunk_id": a, "candidate_chunk_id": b, "pairs": len(ps),
                        "contradictions": len(c), "max_confidence": max([float(p.get("confidence") or 0) for p in c], default=0.0)})
    payload = {"n_sampled_chunks": len(sample_idx), "n_chunk_pairs": len(summary),
               "total_pairs": len(pairs), "contradiction_pairs": sum(1 for p in pairs if p.get("relation") == "contradiction"),
               "chunk_pairs_with_contradiction": sum(1 for x in summary if x["contradictions"] > 0),
               "summary": summary}
    SUMMARY.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["n_sampled_chunks", "n_chunk_pairs", "total_pairs", "contradiction_pairs", "chunk_pairs_with_contradiction"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
