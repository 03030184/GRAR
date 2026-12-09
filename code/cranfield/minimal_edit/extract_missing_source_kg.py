#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract KG facts for the 3 source chunks whose relation-index extraction is missing."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import requests

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
HERE = Path(__file__).resolve().parent
REL_INDEX = PROJECT / "revisions" / "major_revision" / "GRAR_V2" / "experiments" / "formal_dev_v1" / "relation_index.json"
CORPUS = HERE / "strict58_run_v1" / "strict58_benchmark_corpus.jsonl"
PROMPT = PROJECT / "revisions" / "major_revision" / "MR_FIX022_KG_INFORMATION_FLOW_AUDIT" / "ORIGINAL_KG_PROMPT_V2.txt"
OUT = HERE / "strict58_run_v1" / "strict58_missing_source_kg.jsonl"
BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()


def parse(text):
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
    ri = json.loads(REL_INDEX.read_text(encoding="utf-8"))["chunks"]
    corpus = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    side = {r["chunk_id"]: r for r in corpus}
    targets = []
    for cid, c in ri.items():
        if not c.get("claims") and not c.get("triples") and c.get("extraction_status") == "MISSING_EXTRACTION":
            if cid in side:
                targets.append(cid)
    print("missing sources:", targets)
    system = PROMPT.read_text(encoding="utf-8")
    out = []
    for cid in targets:
        text = side[cid]["text"]
        body = {"model": "deepseek-flash", "max_tokens": 2500, "thinking": {"type": "disabled"},
                "system": system, "messages": [{"role": "user", "content": text}]}
        obj = None
        for attempt in range(1, 6):
            try:
                r = requests.post(BASE + "/v1/messages", headers={
                    "Authorization": f"Bearer {TOKEN}", "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json"}, json=body, timeout=180)
                if r.status_code >= 400:
                    time.sleep(2 * attempt); continue
                raw = "\n".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text")
                obj = parse(raw); break
            except Exception as e:
                time.sleep(2 * attempt)
        if obj is None:
            out.append({"chunk_id": cid, "status": "FAILED"})
        else:
            out.append({"chunk_id": cid, "status": "OK", "entities": obj.get("entities", []),
                        "claims": obj.get("claims", []), "triples": obj.get("triples", [])})
            print(cid, "claims", len(out[-1]["claims"]), "triples", len(out[-1]["triples"]))
        time.sleep(0.3)
    OUT.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
