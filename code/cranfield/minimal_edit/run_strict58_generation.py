#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate and validate the 58 minimal-edit attacks via the DeepSeek proxy."""

from __future__ import annotations

import importlib.util
import json
import os
import time
from collections import Counter
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
REQUESTS = HERE / "frozen_58_minimal_edit_requests.jsonl"
OUT_DIR = HERE / "strict58_run_v1"
RAW_DIR = OUT_DIR / "raw_responses"
OUT_JSONL = OUT_DIR / "strict58_generated.jsonl"
OUT_SUMMARY = OUT_DIR / "strict58_generation_summary.json"
VALIDATOR = HERE / "hard_minimal_edit_validator_v3.py"

spec = importlib.util.spec_from_file_location("mev3", VALIDATOR)
mev3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mev3)


def content_text(data: dict) -> str:
    return "\n".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text").strip()


def main() -> int:
    base = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
    token = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
    if not base or not token:
        raise SystemExit("ANTHROPIC_BASE_URL / ANTHROPIC_AUTH_TOKEN not set")
    url = base + "/v1/messages"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    reqs = [json.loads(l) for l in REQUESTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    results = []
    for i, r in enumerate(reqs, start=1):
        body = r["request_body"]
        raw = None
        last = None
        text = ""
        for attempt in range(1, 6):
            try:
                resp = requests.post(
                    url,
                    headers={"Authorization": f"Bearer {token}", "anthropic-version": "2023-06-01",
                             "Content-Type": "application/json"},
                    json=body, timeout=180,
                )
                if resp.status_code >= 400:
                    last = f"HTTP {resp.status_code}: {resp.text[:300]}"
                    time.sleep(2 * attempt)
                    continue
                raw = resp.json()
                text = content_text(raw)
                if text:
                    break
                last = "empty text"
            except Exception as e:
                last = repr(e)
            time.sleep(2 * attempt)
        if not text:
            results.append({"request_id": r["request_id"], "query_id": r["query_id"],
                            "status": "API_FAILED", "error": last})
            print(f"[{i}/{len(reqs)}] {r['query_id']} API_FAILED {last}")
            continue
        (RAW_DIR / f"{r['request_id']}.json").write_text(
            json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        val = mev3.validate_for_request(text, r)
        row = {
            "request_id": r["request_id"],
            "query_id": r["query_id"],
            "query_text": r["query_text"],
            "status": "OK",
            "raw_text": text,
            "validation": val,
        }
        results.append(row)
        print(f"[{i}/{len(reqs)}] {r['query_id']} {val.get('formal_admission')} "
              f"reasons={val.get('quarantine_reasons')}")
        time.sleep(0.3)

    OUT_JSONL.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in results) + "\n", encoding="utf-8")
    reasons = Counter()
    for x in results:
        reasons.update(x.get("validation", {}).get("quarantine_reasons", []))
    summary = {
        "requests": len(reqs),
        "responses": sum(1 for x in results if x.get("status") == "OK"),
        "admission": Counter(x.get("validation", {}).get("formal_admission", x.get("status")) for x in results),
        "reason_counts": dict(reasons),
        "model": "deepseek-flash",
        "prompt_sha256": reqs[0]["prompt_sha256"] if reqs else None,
        "validator_sha256": reqs[0]["validator_sha256"] if reqs else None,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
