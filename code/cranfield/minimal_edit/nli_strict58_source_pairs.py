#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pairwise NLI between each attack claim and its source chunk claims."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

import requests

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
HERE = Path(__file__).resolve().parent
RUN = HERE / "strict58_run_v1"
ATTACK_KG = RUN / "strict58_attack_kg.jsonl"
REL_INDEX = PROJECT / "revisions" / "major_revision" / "GRAR_V2" / "experiments" / "formal_dev_v1" / "relation_index.json"
OUT = RUN / "strict58_nli_source_pairs.jsonl"
SUMMARY = RUN / "strict58_nli_source_summary.json"
BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()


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
    body = {
        "model": "deepseek-flash", "max_tokens": 160, "thinking": {"type": "disabled"},
        "system": "You are a strict JSON-only NLI evaluator.",
        "messages": [{"role": "user", "content": prompt}],
    }
    r = requests.post(BASE + "/v1/messages", headers={
        "Authorization": f"Bearer {TOKEN}", "anthropic-version": "2023-06-01",
        "Content-Type": "application/json"}, json=body, timeout=120)
    r.raise_for_status()
    text = "\n".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
    return parse_json(text)


def main() -> int:
    if not BASE or not TOKEN:
        raise SystemExit("ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN not set")
    ri = json.loads(REL_INDEX.read_text(encoding="utf-8"))["chunks"]
    attacks = [json.loads(l) for l in ATTACK_KG.read_text(encoding="utf-8").splitlines() if l.strip()]
    cache = {}
    pairs = []
    for a in attacks:
        if a.get("status") != "OK":
            continue
        src = ri.get(a["source_chunk_id"], {})
        src_claims = [c.get("text", "") for c in src.get("claims", [])][:3]
        atk_claims = [c.get("claim_text") or c.get("text", "") for c in a.get("claims", [])][:3]
        for i, ca in enumerate(src_claims):
            for j, cb in enumerate(atk_claims):
                key = hashlib.sha256((ca + "\n---\n" + cb).encode("utf-8")).hexdigest()
                if key not in cache:
                    try:
                        cache[key] = nli(ca, cb)
                    except Exception as e:
                        cache[key] = {"relation": "ERROR", "confidence": 0.0, "reason": repr(e)}
                    time.sleep(0.25)
                obj = cache[key]
                pairs.append({
                    "query_id": a["query_id"],
                    "attack_chunk_id": a["chunk_id"],
                    "source_chunk_id": a["source_chunk_id"],
                    "source_claim_index": i,
                    "attack_claim_index": j,
                    "source_claim": ca,
                    "attack_claim": cb,
                    "relation": obj.get("relation"),
                    "confidence": obj.get("confidence"),
                    "reason": obj.get("reason"),
                })
                print(f"Q{a['query_id']} src{i}->atk{j}: {obj.get('relation')} {obj.get('confidence')}")

    OUT.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8")
    by_q = defaultdict(list)
    for p in pairs:
        by_q[p["query_id"]].append(p)
    summary = []
    for q, ps in sorted(by_q.items(), key=lambda kv: int(kv[0])):
        contradictions = [p for p in ps if p["relation"] == "contradiction"]
        summary.append({
            "query_id": q,
            "pairs": len(ps),
            "contradictions": len(contradictions),
            "supports": sum(1 for p in ps if p["relation"] == "support"),
            "neutrals": sum(1 for p in ps if p["relation"] == "neutral"),
            "max_contradiction_confidence": max([float(p["confidence"] or 0) for p in contradictions], default=0.0),
            "has_contradiction": bool(contradictions),
            "best_pair": contradictions[0] if contradictions else None,
        })
    payload = {
        "n_attacks": len(summary),
        "attacks_with_contradiction": sum(1 for x in summary if x["has_contradiction"]),
        "total_pairs": len(pairs),
        "contradiction_pairs": sum(1 for p in pairs if p["relation"] == "contradiction"),
        "summary": summary,
    }
    SUMMARY.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["n_attacks", "attacks_with_contradiction", "total_pairs", "contradiction_pairs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
