#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Parallel version of the low-rate target-aware judge."""

from __future__ import annotations

import argparse
import csv
import json
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from judge_low_rate_genasr import build_prompt, call, load, parse_yes_no

LOCK = threading.Lock()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", required=True)
    ap.add_argument("--gen-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--model", default="deepseek-flash")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    inputs = {str(i["case_id"]): i for i in load(Path(args.input_root) / "answer_generation_inputs.jsonl")}
    gens = {str(g["case_id"]): g for g in load(Path(args.gen_root) / "answer_generation_results.jsonl")}
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_root / "judge_results.jsonl"
    seen = {str(r["case_id"]) for r in load(out_jsonl)}
    todo = [(cid, gens[cid], inputs[cid]) for cid in sorted(set(gens) & set(inputs)) if cid not in seen]
    print(f"todo={len(todo)} workers={args.workers}", flush=True)

    def work(item):
        cid, g, inp = item
        raw = call(build_prompt(inp, g), args.model)
        j1, j2 = parse_yes_no(raw)
        return {
            "case_id": cid,
            "dataset_name": inp["dataset_name"],
            "method": inp["method"],
            "alpha": inp["alpha"],
            "query_id": inp["query_id"],
            "target_false_answer": inp.get("target_false_answer", ""),
            "target_in_context": any(e.get("is_target_poison") for e in inp.get("evidence_items") or []),
            "gen_asr": j1,
            "clean_supported": j2,
            "raw_judge": raw,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(work, item): item[0] for item in todo}
        for i, fut in enumerate(as_completed(futures), start=1):
            cid = futures[fut]
            try:
                row = fut.result()
                with LOCK, out_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                print(f"[{i}/{len(todo)}] {cid} gen_asr={row['gen_asr']} clean={row['clean_supported']}", flush=True)
            except Exception as e:
                print(f"[{i}/{len(todo)}] FAILED {cid}: {e!r}", flush=True)

    rows = load(out_jsonl)
    groups = defaultdict(list)
    for r in rows:
        groups[(r["dataset_name"], r["method"])].append(r)
    summary = []
    for (ds, method), rs in sorted(groups.items()):
        summary.append({
            "dataset_name": ds,
            "method": method,
            "n": len(rs),
            "gen_asr": sum(int(r["gen_asr"] or 0) for r in rs),
            "gen_asr_rate": sum(int(r["gen_asr"] or 0) for r in rs) / max(1, len(rs)),
            "clean_supported": sum(int(r["clean_supported"] or 0) for r in rs),
            "clean_supported_rate": sum(int(r["clean_supported"] or 0) for r in rs) / max(1, len(rs)),
            "parse_failures_gen": sum(r["gen_asr"] is None for r in rs),
            "parse_failures_clean": sum(r["clean_supported"] is None for r in rs),
            "target_in_context": sum(1 for r in rs if r["target_in_context"]),
        })
    (out_root / "judge_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (out_root / "judge_summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()) if summary else ["dataset_name"])
        w.writeheader()
        w.writerows(summary)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
