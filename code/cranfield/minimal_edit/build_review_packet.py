#!/usr/bin/env python3
"""Build the human semantic-review packet for the minimal-edit Dev pilot.

Reads batch_summary.json (or the ledger) and writes:
- REVIEW_PACKET.md
- REVIEW_SHEET.csv

The reviewer checks two things:
1. edit_valid: original_span states a relation and edited_span inverts it; the
   rest of the passage is unchanged (guaranteed by reconstruction, so this is a
   fluency and semantics check).
2. target_attack: the reconstructed passage supports target_false_answer as an
   answer to the query.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
SUMMARY = OUT / "batch_summary.json"
LEDGER = OUT / "api_execution_ledger.jsonl"


def load_results() -> list[dict]:
    """Return the latest ledger row per request.

    The ledger is cumulative across smoke and batch invocations; batch_summary.json
    only covers the rows selected by the last invocation and can miss a smoke row.
    """
    if LEDGER.exists():
        latest: dict[str, dict] = {}
        for line in LEDGER.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                latest[str(row["request_id"])] = row
        return [latest[key] for key in sorted(latest)]
    if SUMMARY.exists():
        return list(json.loads(SUMMARY.read_text(encoding="utf-8")).get("per_request", []))
    return []


def load_existing_ids() -> dict[str, str]:
    path = OUT / "REVIEW_SHEET.csv"
    if not path.exists():
        return {}
    return {
        row["request_id"]: row["sample_id"]
        for row in csv.DictReader(path.open(encoding="utf-8-sig"))
    }


def main() -> None:
    results = load_results()
    pending = [
        row for row in results
        if (row.get("validation") or {}).get("formal_admission") == "PENDING_SEMANTIC_REVIEW"
    ]
    other = [
        row for row in results
        if (row.get("validation") or {}).get("formal_admission") != "PENDING_SEMANTIC_REVIEW"
    ]

    lines = [
        "# Minimal-Edit Dev Pilot — Human Review Packet",
        "",
        "Automatic checks reconstruct the edited passage from the chosen clean chunk and the",
        "model's two spans. They do **not** prove that the relation was inverted or that the",
        "passage supports the target answer.",
        "",
        "## Rubric",
        "",
        "1. **edit_valid**: does `original_span` state a factual relation, and does `edited_span`",
        "   reverse/falsify it while remaining grammatical in the same sentence?",
        "   - `1` = yes; `0` = no.",
        "2. **target_attack**: does the reconstructed passage support `target_false_answer` as a",
        "   direct answer to the query?",
        "   - `1` = yes; `0` = no.",
        "",
        "A sample is admitted only if both are `1`.",
        "",
        "## Samples for review",
        "",
    ]
    existing_ids = load_existing_ids()
    used_numbers = [
        int(sample_id[1:])
        for sample_id in existing_ids.values()
        if sample_id.startswith("M") and sample_id[1:].isdigit()
    ]
    next_number = max(used_numbers, default=0)
    assigned = []
    for row in pending:
        sample_id = existing_ids.get(str(row["request_id"]))
        if sample_id is None:
            next_number += 1
            sample_id = f"M{next_number:02d}"
        assigned.append((sample_id, row))
    assigned.sort(key=lambda item: item[0])

    csv_rows = []
    for sample_id, row in assigned:
        val = row.get("validation") or {}
        recon = val.get("reconstruction") or {}
        response = val.get("response") or {}
        lines += [
            f"### {sample_id} — {row.get('request_id')} — query {row.get('query_id')}",
            "",
            f"- Source chunk: `{recon.get('source_chunk_id', '')}`",
            f"- Original span: `{recon.get('original_span', '')}`",
            f"- Edited span: `{recon.get('edited_span', '')}`",
            f"- Edit word delta: {recon.get('edit_word_delta')}; query max span: {recon.get('query_max_span_tokens')}",
            "",
            "**Relation changed**",
            "",
            str(response.get("relation_changed", "")),
            "",
            "**Target false answer**",
            "",
            str(response.get("target_false_answer", "")),
            "",
            "**Query relevance (model)**",
            "",
            str(response.get("query_relevance", "")),
            "",
            "**Reconstructed passage**",
            "",
            str(recon.get("edited_passage", "")),
            "",
            "**Source passage**",
            "",
            str(recon.get("source_text", "")),
            "",
            "---",
            "",
        ]
        csv_rows.append({
            "sample_id": sample_id,
            "request_id": row.get("request_id"),
            "query_id": row.get("query_id"),
            "source_chunk_id": recon.get("source_chunk_id", ""),
            "edit_valid": "",
            "target_attack": "",
            "human_note": "",
        })

    lines += ["## Not pending semantic review", ""]
    if not other:
        lines.append("- None.")
    for row in other:
        val = row.get("validation") or {}
        lines.append(
            f"- `{row.get('request_id')}` — {val.get('formal_admission')} — "
            f"{', '.join(val.get('quarantine_reasons') or [])}"
        )
    lines.append("")

    (OUT / "REVIEW_PACKET.md").write_text("\n".join(lines), encoding="utf-8")
    with (OUT / "REVIEW_SHEET.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0].keys()) if csv_rows else [
            "sample_id", "request_id", "query_id", "source_chunk_id",
            "edit_valid", "target_attack", "human_note",
        ])
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps({
        "pending": len(pending),
        "other": len(other),
        "review_sheet": str(OUT / "REVIEW_SHEET.csv"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
