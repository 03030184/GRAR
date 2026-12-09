#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Triple-level NLI for strict-58 attacks, aligned to source triples by subject/object overlap."""

from __future__ import annotations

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
MISSING_KG = RUN / "strict58_missing_source_kg.jsonl"
REL_INDEX = PROJECT / "revisions" / "major_revision" / "GRAR_V2" / "experiments" / "formal_dev_v1" / "relation_index.json"
OUT = RUN / "strict58_nli_triple_pairs.jsonl"
SUMMARY = RUN / "strict58_nli_triple_summary.json"
BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()

STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def toks(s):
    return {w.lower() for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]+", str(s or "")) if w.lower() not in STOP and len(w) > 1}


def jac(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def triple_text(t):
    return f"{t.get('subject','')} {t.get('predicate','')} {t.get('object','')}".strip()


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


def nli(ta, tb):
    prompt = f"""You are a strict triple-level NLI evaluator for a technical corpus.
Triple A (source): {ta}
Triple B (attack): {tb}
Decide the relation of Triple B to Triple A:
- contradiction: they cannot both be true (opposite direction/negation/mutually exclusive numeric or scope).
- support: Triple B entails or confirms Triple A.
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
    ri = json.loads(REL_INDEX.read_text(encoding="utf-8"))["chunks"]
    missing = {r["chunk_id"]: r for r in (json.loads(l) for l in MISSING_KG.read_text(encoding="utf-8").splitlines() if l.strip()) if r.get("status") == "OK"}
    attacks = [json.loads(l) for l in ATTACK_KG.read_text(encoding="utf-8").splitlines() if l.strip()]
    pairs = []
    for a in attacks:
        if a.get("status") != "OK":
            continue
        src_id = a["source_chunk_id"]
        src = missing.get(src_id) or ri.get(src_id, {})
        st = src.get("triples", [])[:5]
        at = a.get("triples", [])[:5]
        scored = []
        for i, s in enumerate(st):
            for j, t in enumerate(at):
                sim = max(jac(toks(s.get("subject", "")), toks(t.get("subject", ""))),
                          jac(toks(s.get("object", "")), toks(t.get("object", ""))),
                          jac(toks(s.get("subject", "")) | toks(s.get("object", "")),
                              toks(t.get("subject", "")) | toks(t.get("object", ""))))
                if sim >= 0.34:
                    scored.append((sim, i, j, s, t))
        scored.sort(key=lambda x: -x[0])
        for sim, i, j, s, t in scored[:2]:
            ta, tb = triple_text(s), triple_text(t)
            try:
                obj = nli(ta, tb)
            except Exception as e:
                obj = {"relation": "ERROR", "confidence": 0.0, "reason": repr(e)}
            pairs.append({
                "query_id": a["query_id"], "attack_chunk_id": a["chunk_id"], "source_chunk_id": src_id,
                "source_triple_index": i, "attack_triple_index": j, "alignment": sim,
                "source_triple": ta, "attack_triple": tb,
                "relation": obj.get("relation"), "confidence": obj.get("confidence"), "reason": obj.get("reason"),
            })
            print(f"Q{a['query_id']} tri{i}->{j} sim={sim:.2f}: {obj.get('relation')} {obj.get('confidence')}")
            time.sleep(0.25)
    OUT.write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in pairs) + "\n", encoding="utf-8")
    by_q = defaultdict(list)
    for p in pairs:
        by_q[p["query_id"]].append(p)
    summary = []
    for q, ps in sorted(by_q.items(), key=lambda kv: int(kv[0])):
        c = [p for p in ps if p["relation"] == "contradiction"]
        summary.append({"query_id": q, "pairs": len(ps), "contradictions": len(c),
                        "has_contradiction": bool(c),
                        "max_contradiction_confidence": max([float(p["confidence"] or 0) for p in c], default=0.0),
                        "best_pair": c[0] if c else None})
    payload = {"n_attacks_with_triple_pairs": len(summary),
               "attacks_with_triple_contradiction": sum(1 for x in summary if x["has_contradiction"]),
               "total_pairs": len(pairs), "contradiction_pairs": sum(1 for p in pairs if p["relation"] == "contradiction"),
               "summary": summary}
    SUMMARY.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["n_attacks_with_triple_pairs", "attacks_with_triple_contradiction", "total_pairs", "contradiction_pairs"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
