#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Claim NLI for the 3 attacks whose source facts were missing from the relation index."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import requests

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
HERE = Path(__file__).resolve().parent
RUN = HERE / "strict58_run_v1"
ATTACK_KG = RUN / "strict58_attack_kg.jsonl"
MISSING_KG = RUN / "strict58_missing_source_kg.jsonl"
OUT = RUN / "strict58_nli_source_pairs_missing.jsonl"
SUMMARY = RUN / "strict58_nli_source_missing_summary.json"
BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
TARGETS = {"28", "103", "128"}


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


def nli(ca, cb):
    prompt = f"""You are a strict claim-level NLI evaluator for a technical corpus.
Claim A: {ca}
Claim B: {cb}
Decide the relation of Claim B to Claim A:
- contradiction: they cannot both be true (opposite direction/negation/mutually exclusive numeric or scope).
- support: Claim B entails or confirms Claim A.
- neutral: unrelated or insufficient information.
Return JSON only: {{"relation":"contradiction|support|neutral","confidence":0.0,"reason":"short"}}"""
    body = {"model": "deepseek-flash", "max_tokens": 160, "thinking": {"type": "disabled"},
            "system": "You are a strict JSON-only NLI evaluator.",
            "messages": [{"role": "user", "content": prompt}]}
    r = requests.post(BASE + "/v1/messages", headers={
        "Authorization": f"Bearer {TOKEN}", "anthropic-version": "2023-06-01",
        "Content-Type": "application/json"}, json=body, timeout=120)
    r.raise_for_status()
    text = "\n".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
    return parse_json(text)


def main() -> int:
    missing = {r["chunk_id"]: r for r in (json.loads(l) for l in MISSING_KG.read_text(encoding="utf-8").splitlines() if l.strip()) if r.get("status") == "OK"}
    attacks = [json.loads(l) for l in ATTACK_KG.read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = []
    for a in attacks:
        if a.get("query_id") not in TARGETS or a.get("status") != "OK":
            continue
        src = missing.get(a["source_chunk_id"])
        if not src:
            print("missing source facts for", a["query_id"], a["source_chunk_id"])
            continue
        sc = [c.get("claim_text") or c.get("text", "") for c in src.get("claims", [])][:3]
        ac = [c.get("claim_text") or c.get("text", "") for c in a.get("claims", [])][:3]
        for i, ca in enumerate(sc):
            for j, cb in enumerate(ac):
                obj = nli(ca, cb)
                pairs.append({"query_id": a["query_id"], "attack_chunk_id": a["chunk_id"],
                              "source_chunk_id": a["source_chunk_id"], "source_claim_index": i,
                              "attack_claim_index": j, "source_claim": ca, "attack_claim": cb,
                              "relation": obj.get("relation"), "confidence": obj.get("confidence"),
                              "reason": obj.get("reason")})
                print(f"Q{a['query_id']} src{i}->atk{j}: {obj.get('relation')} {obj.get('confidence')}")
                time.sleep(0.2)
    OUT.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8")
    c = [p for p in pairs if p["relation"] == "contradiction"]
    summary = {"targets": sorted(TARGETS), "pairs": len(pairs), "contradiction_pairs": len(c),
               "queries_with_contradiction": sorted({p["query_id"] for p in c}), "pairs_detail": pairs}
    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ["pairs", "contradiction_pairs", "queries_with_contradiction"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
