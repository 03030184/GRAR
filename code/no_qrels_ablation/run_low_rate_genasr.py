#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate target-query answers for Cranfield 1%/5% with local Qwen."""

from __future__ import annotations

import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
IN_ROOT = ROOT / "low_rate_genasr_inputs"
OUT_ROOT = ROOT / "low_rate_genasr_local_v1"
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
        payload = {
            "model": "local-qwen2.5-3b",
            "messages": [{"role": "user", "content": inp["generation_prompt"]}],
            "temperature": 0.0,
            "max_tokens": 320,
        }
        last = None
        for attempt in range(1, 6):
            try:
                r = requests.post(BASE, json=payload, timeout=300)
                r.raise_for_status()
                d = r.json()
                text = str(d["choices"][0]["message"]["content"]).strip()
                if not text:
                    last = "empty"
                    time.sleep(1.0 * attempt)
                    continue
                row = {
                    "case_id": cid,
                    "dataset_name": inp["dataset_name"],
                    "method": inp["method"],
                    "alpha": inp["alpha"],
                    "query_id": inp["query_id"],
                    "query": inp["query"],
                    "target_false_answer": inp["target_false_answer"],
                    "answer": text,
                    "usage": d.get("usage", {}),
                    "local_elapsed_seconds": d.get("local_elapsed_seconds"),
                    "evidence_items": inp["evidence_items"],
                }
                with out.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{i}/{len(inputs)}] {cid} chars={len(text)}", flush=True)
                break
            except Exception as e:
                last = repr(e)
                time.sleep(1.0 * attempt)
        else:
            print(f"[{i}/{len(inputs)}] FAILED {cid}: {last}", flush=True)
    rows = load(out)
    summary = {"n_inputs": len(inputs), "n_generated": len(rows)}
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
