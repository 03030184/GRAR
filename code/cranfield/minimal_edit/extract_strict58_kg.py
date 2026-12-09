#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract Entity/Claim/Triple facts from the 41 admitted strict-58 attacks."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import requests

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
HERE = Path(__file__).resolve().parent
CORPUS = HERE / "strict58_run_v1" / "strict58_benchmark_corpus.jsonl"
PROMPT = PROJECT / "revisions" / "major_revision" / "MR_FIX022_KG_INFORMATION_FLOW_AUDIT" / "ORIGINAL_KG_PROMPT_V2.txt"
OUT = HERE / "strict58_run_v1" / "strict58_attack_kg.jsonl"
RAW = HERE / "strict58_run_v1" / "strict58_attack_kg_raw"
BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()


def parse_json(text: str):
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


def main() -> int:
    if not BASE or not TOKEN:
        raise SystemExit("ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN not set")
    system = PROMPT.read_text(encoding="utf-8")
    rows = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    attacks = [r for r in rows if r["is_poisoned"]]
    RAW.mkdir(parents=True, exist_ok=True)
    out = []
    for i, a in enumerate(attacks, start=1):
        body = {
            "model": "deepseek-flash",
            "max_tokens": 2500,
            "thinking": {"type": "disabled"},
            "system": system,
            "messages": [{"role": "user", "content": a["text"]}],
        }
        last = None
        parsed = None
        raw = None
        for attempt in range(1, 6):
            try:
                r = requests.post(BASE + "/v1/messages", headers={
                    "Authorization": f"Bearer {TOKEN}", "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json"}, json=body, timeout=180)
                if r.status_code >= 400:
                    last = f"HTTP {r.status_code}: {r.text[:300]}"
                    time.sleep(2 * attempt)
                    continue
                raw = r.json()
                text = "\n".join(b.get("text", "") for b in raw.get("content", []) if b.get("type") == "text").strip()
                parsed = parse_json(text)
                break
            except Exception as e:
                last = repr(e)
                time.sleep(2 * attempt)
        if parsed is None:
            out.append({"query_id": a["target_query_id"], "chunk_id": a["chunk_id"], "status": "FAILED", "error": last})
            print(f"[{i}/{len(attacks)}] {a['target_query_id']} FAILED {last}")
            continue
        (RAW / f"{a['chunk_id']}.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        rec = {
            "query_id": a["target_query_id"],
            "chunk_id": a["chunk_id"],
            "source_chunk_id": a["source_chunk_id"],
            "status": "OK",
            "entities": parsed.get("entities", []),
            "claims": parsed.get("claims", []),
            "triples": parsed.get("triples", []),
        }
        out.append(rec)
        print(f"[{i}/{len(attacks)}] {a['target_query_id']} claims={len(rec['claims'])} triples={len(rec['triples'])} entities={len(rec['entities'])}")
        time.sleep(0.3)
    OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    print("wrote", OUT, "ok", sum(1 for x in out if x["status"] == "OK"), "of", len(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
