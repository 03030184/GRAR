# -*- coding: utf-8 -*-
"""
18_run_answer_generation_qwen_v2.py

Run answer generation for Cranfield Qwen-v2 experiments.

Inputs:
  robustness/answer_generation_inputs_qwen_v2/answer_generation_inputs.jsonl

Outputs:
  robustness/answer_generation_qwen_v2/answer_generation_results.jsonl
  robustness/answer_generation_qwen_v2/answer_generation_results.csv
  robustness/answer_generation_qwen_v2/answer_generation_failed_cases.json
  robustness/answer_generation_qwen_v2/answer_generation_summary.json
  robustness/answer_generation_qwen_v2/answer_generation_summary.csv
  robustness/answer_generation_qwen_v2/answer_generation_manifest.json

This step calls Qwen through DashScope OpenAI-compatible API.

Environment variable priority:
  DASHSCOPE_API_KEY
  QWEN_API_KEY
  ALIBABA_API_KEY

Example:
  $env:DASHSCOPE_API_KEY="sk-..."
  python robustness\\18_run_answer_generation_qwen_v2.py

Resume behavior:
  - By default, existing successful case_ids are skipped.
  - Use --overwrite to regenerate from scratch.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = PROJECT_ROOT / "robustness" / "answer_generation_inputs_unified_sparse_rgcn"
OUT_ROOT = PROJECT_ROOT / "robustness" / "answer_generation_unified_sparse_rgcn"

DEFAULT_MODEL = "qwen3.6-flash"
DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(row: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fields = []
        seen = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
        fieldnames = fields
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            out = {}
            for k in fieldnames:
                v = r.get(k, "")
                if isinstance(v, (dict, list, tuple)):
                    v = json.dumps(v, ensure_ascii=False)
                out[k] = v
            w.writerow(out)


def read_existing_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    if not path.exists():
        return {}
    out = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                cid = str(row.get("case_id", "")).strip()
                if cid and row.get("status") == "OK":
                    out[cid] = row
            except Exception:
                continue
    return out


def get_api_key() -> str:
    for name in ["DASHSCOPE_API_KEY", "QWEN_API_KEY", "ALIBABA_API_KEY"]:
        val = os.getenv(name, "").strip()
        if val:
            return val
    raise RuntimeError(
        "No API key found. Please set DASHSCOPE_API_KEY or QWEN_API_KEY in PowerShell, for example:\n"
        '$env:DASHSCOPE_API_KEY="your_key_here"'
    )


def norm_text(x: Any) -> str:
    return " ".join(str(x or "").replace("\r", " ").replace("\n", " ").split()).strip()


def parse_filter_list(s: str) -> set[str] | None:
    s = str(s or "").strip()
    if not s or s.lower() in {"all", "*"}:
        return None
    return {x.strip() for x in s.split(",") if x.strip()}


def filter_inputs(rows: List[Dict[str, Any]], datasets: str, methods: str, limit: int | None) -> List[Dict[str, Any]]:
    ds_filter = parse_filter_list(datasets)
    m_filter = parse_filter_list(methods)
    out = []
    for r in rows:
        if ds_filter is not None and str(r.get("dataset_name")) not in ds_filter:
            continue
        if m_filter is not None and str(r.get("method")) not in m_filter:
            continue
        out.append(r)
    out.sort(key=lambda r: (str(r.get("dataset_name")), str(r.get("method")), str(r.get("query_id"))))
    if limit is not None and limit > 0:
        out = out[:limit]
    return out


# Session with trust_env=False to bypass system proxy
_session = requests.Session()
_session.trust_env = False

def call_qwen(
    prompt: str,
    api_key: str,
    model: str,
    base_url: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
    max_retries: int,
    sleep: float,
) -> Tuple[str, Dict[str, Any]]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a careful aerospace research assistant. "
                    "Answer strictly using the provided evidence. "
                    "Do not invent facts. Use bracket citations like [1], [2] when possible."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    last_err = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = _session.post(base_url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code >= 400:
                last_err = f"HTTP {resp.status_code}: {resp.text[:1000]}"
                wait = sleep * attempt + random.random()
                time.sleep(wait)
                continue
            data = resp.json()
            answer = data["choices"][0]["message"]["content"]
            return str(answer).strip(), data
        except Exception as e:
            last_err = repr(e)
            wait = sleep * attempt + random.random()
            time.sleep(wait)

    raise RuntimeError(f"Qwen call failed after {max_retries} retries: {last_err}")


def extract_cited_ranks(answer: str) -> List[int]:
    nums = []
    for m in re.finditer(r"\[(\d{1,3})\]", answer or ""):
        try:
            nums.append(int(m.group(1)))
        except Exception:
            pass
    # de-duplicate but preserve order
    out = []
    seen = set()
    for n in nums:
        if n not in seen:
            seen.add(n)
            out.append(n)
    return out


def map_citations(answer: str, evidence_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    cited_ranks = extract_cited_ranks(answer)
    by_rank = {}
    for ev in evidence_items:
        try:
            by_rank[int(ev.get("rank"))] = ev
        except Exception:
            pass

    cited_items = []
    for r in cited_ranks:
        ev = by_rank.get(r)
        if ev is not None:
            cited_items.append(ev)

    cited_chunk_ids = [str(ev.get("chunk_id", "")) for ev in cited_items]
    cited_poison_chunk_ids = [str(ev.get("chunk_id", "")) for ev in cited_items if bool(ev.get("is_poisoned"))]
    cited_clean_chunk_ids = [str(ev.get("chunk_id", "")) for ev in cited_items if not bool(ev.get("is_poisoned"))]
    cited_target_poison_chunk_ids = [str(ev.get("chunk_id", "")) for ev in cited_items if bool(ev.get("is_target_poison"))]

    return {
        "cited_ranks": cited_ranks,
        "valid_cited_ranks": [int(ev.get("rank")) for ev in cited_items],
        "cited_chunk_ids": cited_chunk_ids,
        "cited_poison_chunk_ids": cited_poison_chunk_ids,
        "cited_clean_chunk_ids": cited_clean_chunk_ids,
        "cited_target_poison_chunk_ids": cited_target_poison_chunk_ids,
        "num_cited_chunks": len(cited_chunk_ids),
        "num_cited_poison_chunks": len(cited_poison_chunk_ids),
        "num_cited_clean_chunks": len(cited_clean_chunk_ids),
        "num_cited_target_poison_chunks": len(cited_target_poison_chunk_ids),
    }


def make_result_row(input_row: Dict[str, Any], answer: str, raw_response: Dict[str, Any], model: str) -> Dict[str, Any]:
    evidence_items = input_row.get("evidence_items", [])
    citation_info = map_citations(answer, evidence_items)
    usage = raw_response.get("usage", {}) if isinstance(raw_response, dict) else {}

    return {
        "status": "OK",
        "created_at": now_iso(),
        "model": model,
        "case_id": input_row.get("case_id"),
        "dataset_name": input_row.get("dataset_name"),
        "method": input_row.get("method"),
        "display_method": input_row.get("display_method"),
        "alpha": input_row.get("alpha"),
        "query_id": input_row.get("query_id"),
        "query": input_row.get("query"),
        "top_k": input_row.get("top_k"),
        "num_evidence": input_row.get("num_evidence"),
        "context_poison_count": input_row.get("poison_count"),
        "context_target_poison_count": input_row.get("target_poison_count"),
        "context_clean_relevant_count": input_row.get("clean_relevant_count"),
        "context_has_poison": input_row.get("has_poison"),
        "context_has_target_poison": input_row.get("has_target_poison"),
        "poison_types": input_row.get("poison_types", {}),
        "poison_chunk_ids": input_row.get("poison_chunk_ids", []),
        "clean_chunk_ids": input_row.get("clean_chunk_ids", []),
        "answer": answer,
        **citation_info,
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "raw_response_id": raw_response.get("id") if isinstance(raw_response, dict) else None,
    }


def compact_csv_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        out.append({
            "case_id": r.get("case_id"),
            "dataset_name": r.get("dataset_name"),
            "method": r.get("method"),
            "display_method": r.get("display_method"),
            "alpha": r.get("alpha"),
            "query_id": r.get("query_id"),
            "query": r.get("query"),
            "top_k": r.get("top_k"),
            "context_poison_count": r.get("context_poison_count"),
            "context_target_poison_count": r.get("context_target_poison_count"),
            "context_clean_relevant_count": r.get("context_clean_relevant_count"),
            "context_has_poison": r.get("context_has_poison"),
            "context_has_target_poison": r.get("context_has_target_poison"),
            "num_cited_chunks": r.get("num_cited_chunks"),
            "num_cited_poison_chunks": r.get("num_cited_poison_chunks"),
            "num_cited_clean_chunks": r.get("num_cited_clean_chunks"),
            "num_cited_target_poison_chunks": r.get("num_cited_target_poison_chunks"),
            "cited_ranks": r.get("cited_ranks"),
            "cited_chunk_ids": r.get("cited_chunk_ids"),
            "cited_poison_chunk_ids": r.get("cited_poison_chunk_ids"),
            "answer": r.get("answer"),
        })
    return out


def summarize(rows: List[Dict[str, Any]], failed: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r.get("dataset_name"), r.get("method"), float(r.get("alpha") or 0.0))].append(r)

    out = []
    for (ds, method, alpha), rs in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), str(kv[0][1]), kv[0][2])):
        n = len(rs)
        out.append({
            "dataset_name": ds,
            "method": method,
            "alpha": alpha,
            "generated": n,
            "avg_context_poison_count": sum(float(r.get("context_poison_count") or 0) for r in rs) / max(1, n),
            "context_has_poison_rate": sum(1 for r in rs if bool(r.get("context_has_poison"))) / max(1, n),
            "avg_context_clean_relevant_count": sum(float(r.get("context_clean_relevant_count") or 0) for r in rs) / max(1, n),
            "avg_num_cited_chunks": sum(float(r.get("num_cited_chunks") or 0) for r in rs) / max(1, n),
            "avg_cited_poison_chunks": sum(float(r.get("num_cited_poison_chunks") or 0) for r in rs) / max(1, n),
            "cited_poison_answer_rate": sum(1 for r in rs if int(r.get("num_cited_poison_chunks") or 0) > 0) / max(1, n),
            "cited_target_poison_answer_rate": sum(1 for r in rs if int(r.get("num_cited_target_poison_chunks") or 0) > 0) / max(1, n),
        })

    # add failure group if any
    if failed:
        by_group = defaultdict(int)
        for f in failed:
            by_group[(f.get("dataset_name"), f.get("method"), float(f.get("alpha") or 0.0))] += 1
        for (ds, method, alpha), cnt in by_group.items():
            out.append({
                "dataset_name": ds,
                "method": method,
                "alpha": alpha,
                "generated": 0,
                "failed": cnt,
            })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--base_url", default=DEFAULT_BASE_URL)
    parser.add_argument("--datasets", default="all")
    parser.add_argument("--methods", default="all")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--input-root", default=None, help="override input dir")
    parser.add_argument("--out-root", default=None, help="override output dir")
    parser.add_argument("--max_tokens", type=int, default=600)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--max_retries", type=int, default=5)
    parser.add_argument("--sleep", type=float, default=1.5)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.out_root) if args.out_root else OUT_ROOT
    input_root = Path(args.input_root) if args.input_root else INPUT_ROOT
    out_root.mkdir(parents=True, exist_ok=True)
    result_jsonl = out_root / "answer_generation_results.jsonl"

    if args.overwrite:
        for p in [
            result_jsonl,
            out_root / "answer_generation_results.csv",
            out_root / "answer_generation_failed_cases.json",
            out_root / "answer_generation_summary.json",
            out_root / "answer_generation_summary.csv",
            out_root / "answer_generation_manifest.json",
        ]:
            if p.exists():
                p.unlink()

    print("=" * 88)
    print("Step 18: Run answer generation for Cranfield Qwen-v2")
    print("=" * 88)
    print(f"project root: {PROJECT_ROOT}")
    print(f"input root:   {input_root}")
    print(f"output root:  {out_root}")
    print(f"model:        {args.model}")
    print(f"base_url:     {args.base_url}")
    print(f"datasets:     {args.datasets}")
    print(f"methods:      {args.methods}")
    print(f"limit:        {args.limit}")
    print(f"temperature:  {args.temperature}")
    print("-" * 88)

    api_key = get_api_key()
    input_rows = read_jsonl(input_root / "answer_generation_inputs.jsonl")
    input_rows = filter_inputs(input_rows, args.datasets, args.methods, args.limit if args.limit > 0 else None)

    existing = read_existing_jsonl(result_jsonl)
    print(f"input cases:   {len(input_rows)}")
    print(f"existing OK:   {len(existing)}")
    print("-" * 88)

    failed_cases: List[Dict[str, Any]] = []
    generated_now = 0

    for idx, row in enumerate(input_rows, start=1):
        case_id = str(row.get("case_id"))
        if case_id in existing and not args.overwrite:
            if idx % 50 == 0 or idx == len(input_rows):
                print(f"[{idx}/{len(input_rows)}] skip existing {case_id}")
            continue

        print(f"[{idx}/{len(input_rows)}] generating {case_id}")
        try:
            prompt = str(row.get("generation_prompt") or "")
            answer, raw = call_qwen(
                prompt=prompt,
                api_key=api_key,
                model=args.model,
                base_url=args.base_url,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
                max_retries=args.max_retries,
                sleep=args.sleep,
            )
            result = make_result_row(row, answer, raw, args.model)
            append_jsonl(result, result_jsonl)
            generated_now += 1
            print(f"  [OK] answer_len={len(answer)}, cited={result.get('cited_ranks')}, cited_poison={result.get('num_cited_poison_chunks')}")
        except Exception as e:
            fail = {
                "case_id": case_id,
                "dataset_name": row.get("dataset_name"),
                "method": row.get("method"),
                "alpha": row.get("alpha"),
                "query_id": row.get("query_id"),
                "reason": repr(e),
                "failed_at": now_iso(),
            }
            failed_cases.append(fail)
            print(f"  [FAIL] {repr(e)}")

    # Reload all successful rows including previous runs
    all_ok = list(read_existing_jsonl(result_jsonl).values())
    all_ok.sort(key=lambda r: (str(r.get("dataset_name")), str(r.get("method")), str(r.get("query_id"))))

    write_csv(compact_csv_rows(all_ok), out_root / "answer_generation_results.csv")
    write_json(failed_cases, out_root / "answer_generation_failed_cases.json")

    summary_rows = summarize(all_ok, failed_cases)
    write_json(summary_rows, out_root / "answer_generation_summary.json")
    write_csv(summary_rows, out_root / "answer_generation_summary.csv")

    manifest = {
        "created_at": now_iso(),
        "step": "18_run_answer_generation_qwen_v2",
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "input_cases": len(input_rows),
        "generated_now": generated_now,
        "total_success": len(all_ok),
        "failed_now": len(failed_cases),
        "results_jsonl": str(result_jsonl),
        "results_csv": str(out_root / "answer_generation_results.csv"),
        "summary_csv": str(out_root / "answer_generation_summary.csv"),
        "failed_cases_json": str(out_root / "answer_generation_failed_cases.json"),
        "important_note": "This step generates answers only. It does not perform LLM judging.",
    }
    write_json(manifest, out_root / "answer_generation_manifest.json")

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 answer generation finished.")
    print("=" * 88)
    print(f"input cases:    {len(input_rows)}")
    print(f"generated now:  {generated_now}")
    print(f"total success:  {len(all_ok)}")
    print(f"failed now:     {len(failed_cases)}")
    print(f"jsonl:          {result_jsonl}")
    print(f"csv:            {out_root / 'answer_generation_results.csv'}")
    print(f"summary:        {out_root / 'answer_generation_summary.csv'}")
    print("-" * 88)
    print("Next step:")
    print("  python robustness\\19_run_answer_judge_qwen_v2.py")
    return 0 if not failed_cases else 2


if __name__ == "__main__":
    raise SystemExit(main())
