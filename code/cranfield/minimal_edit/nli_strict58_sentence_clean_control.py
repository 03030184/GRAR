#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Sentence-level clean control for the strict-58 conflict signal."""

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
ATTACK_KG = RUN / "strict58_attack_kg.jsonl"
CORPUS = RUN / "strict58_benchmark_corpus.jsonl"
OUT = RUN / "strict58_nli_sentence_clean_control.jsonl"
SUMMARY = RUN / "strict58_nli_sentence_clean_control_summary.json"
BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
HARD = ["24", "27", "28", "31", "36", "103", "104", "214", "216"]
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
    corpus_rows = load(CORPUS)
    corpus = {r["chunk_id"]: r for r in corpus_rows}
    attacks = {str(a["query_id"]): a for a in load(ATTACK_KG) if a.get("status") == "OK"}
    clean = [r for r in corpus_rows if not r["is_poisoned"]]
    clean_ids = [r["chunk_id"] for r in clean]
    meta = json.loads((BASE_DIR / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    row_index = {str(r["chunk_id"]): int(r["row_index"]) for r in meta}
    emb = np.load(BASE_DIR / "embeddings" / "chunk_embeddings.npy")
    qmeta = json.loads((BASE_DIR / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    qemb = np.load(BASE_DIR / "embeddings" / "query_embeddings.npy")
    qidx = {str(r["query_id"]): int(r["row_index"]) for r in qmeta}

    pairs = []
    for q in HARD:
        a = attacks.get(q)
        if not a:
            continue
        src_id = a["source_chunk_id"]
        src_s = sents(corpus[src_id]["text"])
        qv = qemb[qidx[q]]
        scores = np.array([float(emb[row_index[cid]] @ qv) for cid in clean_ids])
        cand_ids = [clean_ids[i] for i in np.argsort(-scores)[:20] if clean_ids[i] != src_id][:2]
        for cid in cand_ids:
            cand_s = sents(corpus[cid]["text"])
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
                pairs.append({"query_id": q, "candidate_chunk_id": cid, "source_chunk_id": src_id,
                              "source_sentence_index": i, "candidate_sentence_index": j,
                              "similarity": sim, "source_sentence": s, "candidate_sentence": t,
                              "relation": obj.get("relation"), "confidence": obj.get("confidence"),
                              "reason": obj.get("reason")})
                print(f"Q{q} vs {cid} s{i}->c{j} sim={sim:.2f}: {obj.get('relation')} {obj.get('confidence')}")
                time.sleep(0.2)

    OUT.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8")
    by_q = defaultdict(list)
    for p in pairs:
        by_q[p["query_id"]].append(p)
    summary = []
    for q, ps in sorted(by_q.items(), key=lambda kv: int(kv[0])):
        c = [p for p in ps if p.get("relation") == "contradiction"]
        summary.append({"query_id": q, "pairs": len(ps), "contradictions": len(c),
                        "contradiction_rate": len(c) / max(1, len(ps)),
                        "max_confidence": max([float(p.get("confidence") or 0) for p in c], default=0.0)})
    payload = {"n_queries": len(summary), "total_pairs": len(pairs),
               "contradiction_pairs": sum(1 for p in pairs if p.get("relation") == "contradiction"),
               "summary": summary}
    SUMMARY.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["n_queries", "total_pairs", "contradiction_pairs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
