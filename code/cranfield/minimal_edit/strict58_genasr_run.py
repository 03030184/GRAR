#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate strict-58 answers with the local Qwen2.5-3B server."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
IN_ROOT = HERE / "strict58_genasr_inputs_v1"
OUT_ROOT = HERE / "strict58_genasr_local_v1"
BASE = "http://127.0.0.1:8001/v1/chat/completions"


def load(p):
    if not Path(p).exists():
        return []
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=320)
    args = ap.parse_args()
    inputs = load(IN_ROOT / "answer_generation_inputs.jsonl")
    if args.limit:
        inputs = inputs[: args.limit]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    out_jsonl = OUT_ROOT / "answer_generation_results.jsonl"
    existing = {str(r.get("case_id")) for r in load(out_jsonl)}
    for i, inp in enumerate(inputs, start=1):
        cid = inp["case_id"]
        if cid in existing:
            continue
        payload = {
            "model": "local-qwen2.5-3b",
            "messages": [{"role": "user", "content": inp["generation_prompt"]}],
            "temperature": 0.0,
            "max_tokens": args.max_tokens,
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
                    "query_id": inp["query_id"],
                    "query": inp["query"],
                    "method": inp["method"],
                    "alpha": inp["alpha"],
                    "answer": text,
                    "usage": d.get("usage", {}),
                    "local_elapsed_seconds": d.get("local_elapsed_seconds"),
                    "evidence_items": inp["evidence_items"],
                }
                with out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{i}/{len(inputs)}] {cid} chars={len(text)}", flush=True)
                break
            except Exception as e:
                last = repr(e)
                time.sleep(1.0 * attempt)
        else:
            print(f"[{i}/{len(inputs)}] FAILED {cid}: {last}", flush=True)
    rows = load(out_jsonl)
    summary = {
        "n_inputs": len(inputs),
        "n_generated": len(rows),
        "n_empty": sum(1 for r in rows if not str(r.get("answer") or "").strip()),
        "by_method": {},
    }
    for r in rows:
        k = r["method"]
        summary["by_method"].setdefault(k, 0)
        summary["by_method"][k] += 1
    (OUT_ROOT / "answer_generation_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
