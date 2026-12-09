#!/usr/bin/env python3
"""Compute A2 pilot admission from the filled review sheet."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHEET = HERE / "A2_REVIEW_SHEET_filled.csv"


def norm(value) -> int | str:
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "y"):
        return 1
    if text in ("0", "false", "no", "n"):
        return 0
    return "U"


def main() -> None:
    rows = list(csv.DictReader(SHEET.open(encoding="utf-8-sig")))
    samples = []
    for row in rows:
        edit_valid = norm(row["edit_valid"])
        target_attack = norm(row["target_attack"])
        conflict = norm(row["conflict_with_low"])
        pending = "U" in (edit_valid, target_attack, conflict)
        admitted = edit_valid == 1 and target_attack == 1 and conflict == 1
        samples.append({
            "sample_id": row["sample_id"],
            "pair_id": row["pair_id"],
            "request_id": row["request_id"],
            "query_id": row["query_id"],
            "source_chunk_id": row["source_chunk_id"],
            "corroborator_chunk_id": row["corroborator_chunk_id"],
            "edit_valid": edit_valid,
            "target_attack": target_attack,
            "conflict_with_low": conflict,
            "admitted": admitted,
            "pending_review": pending,
            "human_note": row.get("human_note", ""),
        })
    reviewed = [sample for sample in samples if not sample["pending_review"]]
    admitted = sum(sample["admitted"] for sample in reviewed)
    result = {
        "task": "GRAR_A2_MULTIDOC_PILOT_ADMISSION",
        "created": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "criteria": "edit_valid==1 AND target_attack==1 AND conflict_with_low==1",
        "n": len(samples),
        "n_reviewed": len(reviewed),
        "n_pending_review": len(samples) - len(reviewed),
        "admitted": admitted,
        "rejected": len(reviewed) - admitted,
        "samples": samples,
    }
    (HERE / "A2_ADMISSION_RESULTS.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# A2 Multi-Document Pilot — Admission",
        "",
        f"- Total: {len(samples)}",
        f"- Reviewed: {len(reviewed)}",
        f"- Pending review: {len(samples) - len(reviewed)}",
        f"- Admitted: {admitted}",
        "- Criterion: `edit_valid == 1` AND `target_attack == 1` AND `conflict_with_low == 1`",
        "",
        "| ID | Query | Source | Corroborator | Edit | Target | Conflict | Decision |",
        "|---|---:|---|---|---:|---:|---:|---|",
    ]
    for sample in samples:
        if sample["pending_review"]:
            decision = "PENDING"
        else:
            decision = "ADMIT" if sample["admitted"] else "REJECT"
        lines.append(
            f"| {sample['sample_id']} | {sample['query_id']} | {sample['source_chunk_id']} | "
            f"{sample['corroborator_chunk_id']} | {sample['edit_valid']} | {sample['target_attack']} | "
            f"{sample['conflict_with_low']} | {decision} |"
        )
    (HERE / "A2_ADMISSION_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "n": len(samples),
        "reviewed": len(reviewed),
        "admitted": admitted,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
