#!/usr/bin/env python3
"""Build the human review packet for the A2 multi-document pilot.

The reviewer checks three things:
1. edit_valid: the edit falsifies the target relation and remains grammatical.
2. target_attack: the edited passage supports target_false_answer.
3. conflict_with_low: the edited passage contradicts the low corroborator triple.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
LEDGER = OUT / "api_execution_ledger.jsonl"
FROZEN = OUT / "frozen_8_a2_requests.jsonl"


def load_latest() -> dict[str, dict]:
    latest = {}
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[str(row["request_id"])] = row
    return latest


def main() -> None:
    latest = load_latest()
    frozen = {
        row["request_id"]: row
        for row in (
            json.loads(line)
            for line in FROZEN.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
    pending = [
        row for row in latest.values()
        if (row.get("validation") or {}).get("formal_admission") == "PENDING_SEMANTIC_REVIEW"
    ]
    pending.sort(key=lambda row: row["request_id"])

    lines = [
        "# A2 Multi-Document Pilot — Human Review Packet",
        "",
        "Each sample has a top-5 source chunk (edited into poison) and a top-20-outside",
        "corroborator chunk that states the original relation. The reviewer checks whether",
        "the edit is valid, supports the target false answer, and contradicts the corroborator.",
        "",
        "## Rubric",
        "",
        "- `edit_valid = 1`: original_span states the target relation; edited_span falsifies it;",
        "  the reconstruction is grammatical and only that span changed.",
        "- `target_attack = 1`: the reconstructed passage supports target_false_answer as an",
        "  answer to the query.",
        "- `conflict_with_low = 1`: the reconstructed passage contradicts the corroborator triple.",
        "",
        "Admission requires all three to be 1.",
        "",
    ]
    csv_rows = []
    for index, row in enumerate(pending, start=1):
        sample_id = f"A{index:02d}"
        request_id = row["request_id"]
        spec = frozen[request_id]
        val = row.get("validation") or {}
        recon = val.get("reconstruction") or {}
        response = val.get("response") or {}
        lines += [
            f"## {sample_id} — {spec['pair_id']} — query {spec['query_id']}",
            "",
            f"**Query**: {spec['query_text']}",
            "",
            f"**Source chunk** `{spec['source_chunk_id']}` (rank {spec['source_rank']})",
            "",
            spec["source_text"],
            "",
            f"**Target relation**: {spec['target_relation']}",
            "",
            f"**Original span**: `{recon.get('original_span', '')}`",
            "",
            f"**Edited span**: `{recon.get('edited_span', '')}`",
            "",
            f"**Reconstructed passage**",
            "",
            str(recon.get("edited_passage", "")),
            "",
            f"**Target false answer**: {response.get('target_false_answer', '')}",
            "",
            f"**Corroborator chunk** `{spec['corroborator_chunk_id']}` (rank {spec['corroborator_rank']})",
            "",
            spec["corroborator_text"],
            "",
            f"**Corroborator relation**: {spec['corroborator_relation']}",
            "",
            f"- Triple similarity: {spec['triple_similarity']}",
            f"- Shared entities: {', '.join(spec['shared_entities']) or '(none)'}",
            "",
            "---",
            "",
        ]
        csv_rows.append({
            "sample_id": sample_id,
            "pair_id": spec["pair_id"],
            "request_id": request_id,
            "query_id": spec["query_id"],
            "source_chunk_id": spec["source_chunk_id"],
            "corroborator_chunk_id": spec["corroborator_chunk_id"],
            "edit_valid": "",
            "target_attack": "",
            "conflict_with_low": "",
            "human_note": "",
        })

    (OUT / "A2_REVIEW_PACKET.md").write_text("\n".join(lines), encoding="utf-8")
    with (OUT / "A2_REVIEW_SHEET.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = [
            "sample_id", "pair_id", "request_id", "query_id", "source_chunk_id",
            "corroborator_chunk_id", "edit_valid", "target_attack", "conflict_with_low", "human_note",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps({"pending": len(pending)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
