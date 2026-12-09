#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate answers for strict58 Vanilla vs ML-FilterRAG filtered contexts."""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
IN_ROOT = ROOT / "strict58_baseline_genasr_inputs"
OUT_ROOT = ROOT / "strict58_baseline_genasr_local_v1"
BASE = "http://127.0.0.1:8001/v1/chat/completions"


def load(p):
    if not Path(p).exists():
        return []
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    inputs = load(IN_ROOT / "answer_generation_inputs.jsonl")
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out = OUT_ROOT / "answer_generation_results.jsonl"
    seen = {str(r["case_id"]) for r in load(out)}
    for i, inp in enumerate(inputs, start=1):
        cid = inp["case_id"]
        if cid in seen:
            continue
        payload = {"model": "local-qwen2.5-3b",
                   "messages": [{"role": "user", "content": inp["generation_prompt"]}],
                   "temperature": 0.0, "max_tokens": 320}
        for attempt in range(1, 6):
            try:
                r = requests.post(BASE, json=payload, timeout=300); r.raise_for_status()
                d = r.json(); text = str(d["choices"][0]["message"]["content"]).strip()
                if not text:
                    time.sleep(attempt); continue
                row = {k: inp[k] for k in ["case_id", "dataset_name", "method", "alpha", "query_id", "query", "target_false_answer", "evidence_items"]}
                row["answer"] = text
                row["usage"] = d.get("usage", {})
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{i}/{len(inputs)}] {cid} chars={len(text)}", flush=True)
                break
            except Exception as e:
                print(f"retry {cid}: {e!r}", flush=True)
                time.sleep(attempt)
    print(json.dumps({"n_inputs": len(inputs), "n_generated": len(load(out))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
