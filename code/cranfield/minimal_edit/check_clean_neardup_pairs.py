#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Claim + sentence NLI on clean-clean pairs above the near-duplicate gate (cos >= 0.97)."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import requests

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
BASE_DIR = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
HERE = Path(__file__).resolve().parent
RUN = HERE / "strict58_run_v1"
CORPUS = RUN / "strict58_benchmark_corpus.jsonl"
REL_INDEX = PROJECT / "revisions" / "major_revision" / "GRAR_V2" / "experiments" / "formal_dev_v1" / "relation_index.json"
OUT = RUN / "strict58_clean_neardup_gate_nli.jsonl"
SUMMARY = RUN / "strict58_clean_neardup_gate_nli_summary.json"
BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
COS_GATE = 0.97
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


def nli(a, b, level):
    prompt = f"""You are a strict {level}-level NLI evaluator for a technical corpus.
Statement A (source): {a}
Statement B (candidate): {b}
Decide the relation of Statement B to Statement A:
- contradiction: they cannot both be true (opposite direction/negation/mutually exclusive numeric or scope).
- support: Statement B entails or confirms Statement A.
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
    ri = json.loads(REL_INDEX.read_text(encoding="utf-8"))["chunks"]
    ids = [r["chunk_id"] for r in clean]
    V = np.stack([emb[row_index[c]] for c in ids])
    V = V / np.maximum(np.linalg.norm(V, axis=1, keepdims=True), 1e-12)
    S = V @ V.T
    np.fill_diagonal(S, -1.0)
    ii, jj = np.where(np.triu(S, 1) >= COS_GATE)
    pairs = sorted([(float(S[i, j]), ids[i], ids[j]) for i, j in zip(ii, jj)], reverse=True)
    print("clean near-duplicate pairs:", [(round(c, 4), a, b) for c, a, b in pairs])

    records = []
    by_pair = {}
    for cos, a_id, b_id in pairs:
        by_pair[(a_id, b_id)] = {"cosine": cos, "claims": [], "sentences": []}
        a_claims = [c.get("text") or c.get("claim_text", "") for c in ri.get(a_id, {}).get("claims", [])][:3]
        b_claims = [c.get("text") or c.get("claim_text", "") for c in ri.get(b_id, {}).get("claims", [])][:3]
        for ca in a_claims:
            for cb in b_claims:
                obj = nli(ca, cb, "claim")
                records.append({"kind": "claim", "chunk_a": a_id, "chunk_b": b_id, "cosine": cos,
                                "a": ca, "b": cb, **obj})
                by_pair[(a_id, b_id)]["claims"].append(obj)
                print(f"CLAIM {a_id} vs {b_id}: {obj.get('relation')} {obj.get('confidence')}")
                time.sleep(0.2)
        a_s = sents(next(r["text"] for r in clean if r["chunk_id"] == a_id))
        b_s = sents(next(r["text"] for r in clean if r["chunk_id"] == b_id))
        cand = []
        for i, s in enumerate(a_s):
            for j, t in enumerate(b_s):
                if s.strip() == t.strip():
                    continue
                sim = jac(toks(s), toks(t))
                if sim >= 0.35:
                    cand.append((sim, i, j, s, t))
        cand.sort(key=lambda x: -x[0])
        chosen, seen = [], set()
        for sim, i, j, s, t in cand:
            if (i, j) in seen:
                continue
            seen.add((i, j))
            chosen.append((sim, i, j, s, t))
            if len(chosen) >= 3:
                break
        for sim, i, j, s, t in chosen:
            obj = nli(s, t, "sentence")
            records.append({"kind": "sentence", "chunk_a": a_id, "chunk_b": b_id, "cosine": cos,
                            "similarity": sim, "a": s, "b": t, **obj})
            by_pair[(a_id, b_id)]["sentences"].append(obj)
            print(f"SENT {a_id} vs {b_id} sim={sim:.2f}: {obj.get('relation')} {obj.get('confidence')}")
            time.sleep(0.2)

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n", encoding="utf-8")
    summary = []
    for (a, b), v in by_pair.items():
        cc = [x for x in v["claims"] if x.get("relation") == "contradiction"]
        sc = [x for x in v["sentences"] if x.get("relation") == "contradiction"]
        summary.append({"chunk_a": a, "chunk_b": b, "cosine": v["cosine"],
                        "claim_pairs": len(v["claims"]), "claim_contradictions": len(cc),
                        "sentence_pairs": len(v["sentences"]), "sentence_contradictions": len(sc)})
    payload = {"cos_gate": COS_GATE, "n_clean_pairs": len(pairs),
               "claim_contradiction_pairs": sum(1 for r in records if r["kind"] == "claim" and r.get("relation") == "contradiction"),
               "sentence_contradiction_pairs": sum(1 for r in records if r["kind"] == "sentence" and r.get("relation") == "contradiction"),
               "summary": summary}
    SUMMARY.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
