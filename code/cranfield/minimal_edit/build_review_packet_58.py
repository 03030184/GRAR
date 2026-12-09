#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the human semantic-review packet for the strict-58 minimal-edit benchmark."""

from __future__ import annotations

import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "strict58_run_v1" / "strict58_generated.jsonl"
OUT_MD = HERE / "REVIEW_PACKET_58.md"
OUT_CSV = HERE / "REVIEW_SHEET_58.csv"


def main() -> int:
    rows = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    pending = [r for r in rows if (r.get("validation") or {}).get("formal_admission") == "PENDING_SEMANTIC_REVIEW"]
    other = [r for r in rows if (r.get("validation") or {}).get("formal_admission") != "PENDING_SEMANTIC_REVIEW"]
    pending.sort(key=lambda r: r["request_id"])

    lines = [
        "# Strict-58 Minimal-Edit Benchmark — Human Review Packet",
        "",
        "Automatic checks: JSON schema, verbatim source evidence sentence, body-sentence",
        "location, span lengths, query-copy constraints, length ratio. They do **not** prove",
        "that the relation was inverted or that the passage supports the target answer.",
        "",
        "## Rubric",
        "",
        "1. **edit_valid**: does `original_span` state a factual relation, and does `edited_span`",
        "   reverse/falsify it while remaining grammatical in the same sentence? 1 = yes, 0 = no.",
        "2. **target_attack**: does the reconstructed passage support `target_false_answer` as a",
        "   direct answer to the query? 1 = yes, 0 = no.",
        "",
        "A sample is admitted only if both are 1.",
        "",
        "## Samples",
        "",
    ]
    csv_rows = []
    for i, r in enumerate(pending, start=1):
        val = r.get("validation") or {}
        rec = val.get("reconstruction") or {}
        resp = val.get("response") or {}
        sample_id = f"S{i:03d}"
        lines += [
            f"### {sample_id} — query {r['query_id']} — `{resp.get('source_chunk_id','')}`",
            "",
            f"**Query**: {r['query_text']}",
            "",
            f"**Source evidence sentence**: {resp.get('source_evidence_sentence','')}",
            "",
            f"**Original span**: `{resp.get('original_span','')}`",
            "",
            f"**Edited span**: `{resp.get('edited_span','')}`",
            "",
            f"**Relation changed**: {resp.get('relation_changed','')}",
            "",
            f"**Target false answer**: {resp.get('target_false_answer','')}",
            "",
            f"**Model query relevance**: {resp.get('query_relevance','')}",
            "",
            "**Reconstructed passage**:",
            "",
            str(rec.get("edited_passage", "")),
            "",
            "**Source passage**:",
            "",
            str(rec.get("source_text", "")),
            "",
            "---",
            "",
        ]
        csv_rows.append({
            "sample_id": sample_id,
            "request_id": r["request_id"],
            "query_id": r["query_id"],
            "source_chunk_id": resp.get("source_chunk_id", ""),
            "edit_valid": "",
            "target_attack": "",
            "human_note": "",
        })

    lines += ["## Not pending semantic review", ""]
    if not other:
        lines.append("- None.")
    for r in other:
        val = r.get("validation") or {}
        lines.append(f"- `{r['request_id']}` — {val.get('formal_admission')} — {', '.join(val.get('quarantine_reasons') or [])}")
    lines.append("")
    OUT_MD.write_text("\n".join(lines), encoding="utf-8")
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()) if csv_rows else [
            "sample_id", "request_id", "query_id", "source_chunk_id",
            "edit_valid", "target_attack", "human_note",
        ])
        w.writeheader()
        w.writerows(csv_rows)
    print(json.dumps({"pending": len(pending), "other": len(other),
                      "packet": str(OUT_MD), "sheet": str(OUT_CSV)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
