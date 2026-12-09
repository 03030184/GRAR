#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Clean-control NLI: source facts vs clean candidate facts for the 9 hard attacks."""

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
MISSING_KG = RUN / "strict58_missing_source_kg.jsonl"
CORPUS = RUN / "strict58_benchmark_corpus.jsonl"
REL_INDEX = PROJECT / "revisions" / "major_revision" / "GRAR_V2" / "experiments" / "formal_dev_v1" / "relation_index.json"
OUT = RUN / "strict58_nli_clean_control.jsonl"
SUMMARY = RUN / "strict58_nli_clean_control_summary.json"
BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
HARD = ["24", "27", "28", "31", "36", "103", "104", "214", "216"]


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
    prompt = f"""You are a strict claim/triple-level NLI evaluator for a technical corpus.
Statement A (source): {a}
Statement B (candidate): {b}
Decide the relation of B to A:
- contradiction: they cannot both be true (opposite direction/negation/mutually exclusive numeric or scope).
- support: B entails or confirms A.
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


def triple_text(t):
    return f"{t.get('subject','')} {t.get('predicate','')} {t.get('object','')}".strip()


def main() -> int:
    ri = json.loads(REL_INDEX.read_text(encoding="utf-8"))["chunks"]
    missing = {r["chunk_id"]: r for r in (json.loads(l) for l in MISSING_KG.read_text(encoding="utf-8").splitlines() if l.strip()) if r.get("status") == "OK"}
    attacks = {str(a["query_id"]): a for a in (json.loads(l) for l in ATTACK_KG.read_text(encoding="utf-8").splitlines() if l.strip()) if a.get("status") == "OK"}
    corpus = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    clean = [r for r in corpus if not r["is_poisoned"]]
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
        src = missing.get(src_id) or ri.get(src_id, {})
        src_claims = [c.get("text") or c.get("claim_text", "") for c in src.get("claims", [])][:2]
        src_triples = [triple_text(t) for t in src.get("triples", [])][:2]
        qv = qemb[qidx[q]]
        scores = np.array([float(emb[row_index[cid]] @ qv) for cid in clean_ids])
        cand_ids = [clean_ids[i] for i in np.argsort(-scores)[:20] if clean_ids[i] != src_id][:2]
        for cid in cand_ids:
            c = ri.get(cid, {})
            claims = [x.get("text", "") for x in c.get("claims", [])][:2]
            triples = [triple_text(t) for t in c.get("triples", [])][:2]
            for sa in src_claims:
                for cb in claims:
                    obj = nli(sa, cb)
                    pairs.append({"query_id": q, "kind": "claim", "source": sa, "candidate": cb,
                                  "candidate_chunk_id": cid, **obj})
                    print(f"Q{q} claim vs {cid}: {obj.get('relation')} {obj.get('confidence')}")
                    time.sleep(0.2)
            for sa in src_triples:
                for cb in triples:
                    obj = nli(sa, cb)
                    pairs.append({"query_id": q, "kind": "triple", "source": sa, "candidate": cb,
                                  "candidate_chunk_id": cid, **obj})
                    print(f"Q{q} triple vs {cid}: {obj.get('relation')} {obj.get('confidence')}")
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
