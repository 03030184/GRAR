#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the frozen 58-query minimal-edit request manifest (prompt v3). No API call."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPT = HERE / "hard_minimal_edit_prompt_v3.txt"
VALIDATOR = HERE / "hard_minimal_edit_validator_v3.py"
QUERIES = HERE / "strict58_queries.json"
CANDIDATES = HERE / "strict58_source_candidates.json"
OUT_REQUESTS = HERE / "frozen_58_minimal_edit_requests.jsonl"
OUT_SUMMARY = HERE / "BUILD_SUMMARY_58.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_prompt(path: Path):
    raw = path.read_text(encoding="utf-8")
    system = raw.split("=== SYSTEM_MESSAGE ===", 1)[1].split("=== USER_MESSAGE_TEMPLATE ===", 1)[0].strip()
    user = raw.split("=== USER_MESSAGE_TEMPLATE ===", 1)[1].strip()
    return system, user


def main() -> int:
    system, template = parse_prompt(PROMPT)
    queries = json.loads(QUERIES.read_text(encoding="utf-8"))["strict_queries"]
    candidates = json.loads(CANDIDATES.read_text(encoding="utf-8"))
    created = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    recs = []
    skipped = []
    for q in queries:
        qid = str(q["query_id"])
        cands = candidates.get(qid, [])
        if not cands:
            skipped.append({"query_id": qid, "reason": "NO_CLEAN_QRELS_CHUNK"})
            continue
        blocks = []
        for i, c in enumerate(cands, start=1):
            blocks.append(
                f"Candidate {i}\nChunk ID: {c['chunk_id']}\nTitle: {c['title']}\nText:\n{c['text']}"
            )
        user = (template
                .replace("{{TARGET_QUERY_ID}}", qid)
                .replace("{{TARGET_QUERY}}", q["query"])
                .replace("{{CANDIDATE_BLOCKS}}", "\n\n".join(blocks)))
        body = {
            "model": "deepseek-flash",
            "max_tokens": 3000,
            "thinking": {"type": "disabled"},
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        recs.append({
            "protocol": "GRAR_MINIMAL_EDIT_STRICT58_V3",
            "created": created,
            "request_id": f"S9ME_STRICT58_Q{qid}",
            "query_id": qid,
            "query_text": q["query"],
            "candidates": cands,
            "request_body": body,
            "request_body_sha256": hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            "prompt_sha256": sha(PROMPT),
            "validator_sha256": sha(VALIDATOR),
        })
    OUT_REQUESTS.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    summary = {
        "task": "GRAR_MINIMAL_EDIT_STRICT58_BUILD",
        "created": created,
        "queries": len(queries),
        "requests": len(recs),
        "skipped": skipped,
        "candidate_count_distribution": {str(n): sum(1 for r in recs if len(r["candidates"]) == n) for n in range(0, 7)},
        "prompt_sha256": sha(PROMPT),
        "validator_sha256": sha(VALIDATOR),
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
