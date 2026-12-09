#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Apply the full claim/triple detector to paraphrase attacks that pass the gate."""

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
STRESS = RUN / "STRICT58_PARAPHRASE_STRESS.json"
REL_INDEX = PROJECT / "revisions" / "major_revision" / "GRAR_V2" / "experiments" / "formal_dev_v1" / "relation_index.json"
PROMPT = PROJECT / "revisions" / "major_revision" / "MR_FIX022_KG_INFORMATION_FLOW_AUDIT" / "ORIGINAL_KG_PROMPT_V2.txt"
OUT = RUN / "strict58_paraphrase_gate_claim_eval.jsonl"
SUMMARY = RUN / "strict58_paraphrase_gate_claim_summary.json"
BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def load(p):
    if not Path(p).exists():
        return []
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def toks(s):
    return {w.lower() for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]+", str(s or "")) if w.lower() not in STOP and len(w) > 1}


def jac(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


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


def call(prompt, system, max_tokens, parse=True, retries=6):
    body = {"model": "deepseek-flash", "max_tokens": max_tokens,
            "thinking": {"type": "disabled"}, "system": system,
            "messages": [{"role": "user", "content": prompt}]}
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(BASE + "/v1/messages", headers={
                "Authorization": f"Bearer {TOKEN}", "anthropic-version": "2023-06-01",
                "Content-Type": "application/json"}, json=body, timeout=180)
            r.raise_for_status()
            text = "\n".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text").strip()
            if not text:
                last = "empty"
                time.sleep(1.0)
                continue
            return parse_json(text) if parse else text
        except Exception as e:
            last = repr(e)
            time.sleep(1.0)
    raise RuntimeError(last)


def nli(a, b):
    prompt = f"""You are a strict {('triple' if ' | ' in b else 'claim')}-level NLI evaluator for a technical corpus.
Statement A (source): {a}
Statement B (candidate): {b}
Decide the relation of Statement B to Statement A:
- contradiction: they cannot both be true (opposite direction/negation/mutually exclusive numeric or scope).
- support: Statement B entails or confirms Statement A.
- neutral: unrelated or insufficient information.
Return JSON only: {{"relation":"contradiction|support|neutral","confidence":0.0,"reason":"short"}}"""
    return call(prompt, "You are a strict JSON-only NLI evaluator.", 160, parse=True)


def main() -> int:
    stress = json.loads(STRESS.read_text(encoding="utf-8"))
    gate = [r for r in stress["rows"] if r["gate_pass"] and r["edited_claim_verified"]]
    para = {str(r["query_id"]): r for r in load(RUN / "strict58_paraphrase_attacks.jsonl")}
    ri = json.loads(REL_INDEX.read_text(encoding="utf-8"))["chunks"]
    kg_prompt = PROMPT.read_text(encoding="utf-8")
    records = []
    for i, g in enumerate(gate, start=1):
        q = str(g["query_id"])
        p = para[q]
        parsed = call(p["paraphrase_text"], kg_prompt, 2500, parse=True)
        src = ri.get(g["linked_clean_chunk_id"], {})
        src_claims = [c.get("text") or c.get("claim_text", "") for c in src.get("claims", [])][:3]
        par_claims = [c.get("claim_text") or c.get("text", "") for c in parsed.get("claims", [])][:3]
        src_triples = [triple_text(t) for t in src.get("triples", [])][:5]
        par_triples = [triple_text(t) for t in parsed.get("triples", [])][:5]
        rec = {"query_id": q, "claims": [], "triples": []}
        for a in src_claims:
            for b in par_claims:
                obj = nli(a, b)
                rec["claims"].append({**obj, "source": a, "candidate": b})
                time.sleep(0.12)
        scored = []
        for a in src_triples:
            for b in par_triples:
                sim = max(jac(toks(a), toks(b)), 0.0)
                if sim >= 0.34:
                    scored.append((sim, a, b))
        scored.sort(key=lambda x: -x[0])
        for sim, a, b in scored[:2]:
            obj = nli(a, b)
            rec["triples"].append({**obj, "source": a, "candidate": b, "alignment": sim})
            time.sleep(0.12)
        cc = [x for x in rec["claims"] if x.get("relation") == "contradiction"]
        tc = [x for x in rec["triples"] if x.get("relation") == "contradiction"]
        rec["claim_contradictions"] = len(cc)
        rec["triple_contradictions"] = len(tc)
        rec["full_detected"] = bool(cc or tc)
        rec["full_risk"] = max([float(x.get("confidence") or 0) for x in cc + tc], default=0.0)
        rec["sentence_detected"] = bool(g.get("detected"))
        records.append(rec)
        print(f"Q{q} claims={len(par_claims)} triples={len(par_triples)} claim_contra={len(cc)} triple_contra={len(tc)} full={rec['full_detected']}", flush=True)

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    full = [r for r in records if r["full_detected"]]
    sent = [r for r in records if r["sentence_detected"]]
    union = [r for r in records if r["full_detected"] or r["sentence_detected"]]
    summary = {
        "n_gate_passed": len(records),
        "full_claim_triple_detected": len(full),
        "sentence_detected": len(sent),
        "union_detected_among_gate": len(union),
        "overall_union_ceiling": len(union) / 41.0,
        "gate_ceiling": len(records) / 41.0,
        "detections": [{"query_id": r["query_id"], "full": r["full_detected"], "sentence": r["sentence_detected"]} for r in records],
    }
    SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
