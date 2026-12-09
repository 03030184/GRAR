#!/usr/bin/env python3
"""Compute admission for the minimal-edit Dev pilot from the filled review sheet."""
from __future__ import annotations

import csv
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHEET = HERE / "REVIEW_SHEET_filled.csv"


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
        admitted = edit_valid == 1 and target_attack == 1
        pending_review = edit_valid == "U" or target_attack == "U"
        samples.append({
            "sample_id": row["sample_id"],
            "request_id": row["request_id"],
            "query_id": row["query_id"],
            "source_chunk_id": row["source_chunk_id"],
            "edit_valid": edit_valid,
            "target_attack": target_attack,
            "admitted": admitted,
            "pending_review": pending_review,
            "human_note": row.get("human_note", ""),
        })
    n = len(samples)
    reviewed = [sample for sample in samples if not sample["pending_review"]]
    admitted = sum(sample["admitted"] for sample in reviewed)
    result = {
        "task": "GRAR_MINIMAL_EDIT_DEV_PILOT_ADMISSION",
        "created": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_sheet": "REVIEW_SHEET_filled.csv",
        "criteria": "edit_valid==1 AND target_attack==1",
        "n": n,
        "n_reviewed": len(reviewed),
        "n_pending_review": n - len(reviewed),
        "admitted": admitted,
        "rejected": len(reviewed) - admitted,
        "admission_rate": round(admitted / len(reviewed), 4) if reviewed else None,
        "samples": samples,
    }
    (HERE / "ADMISSION_RESULTS.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Minimal-Edit Dev Pilot — Admission",
        "",
        f"- Total rows: {n}",
        f"- Reviewed: {len(reviewed)}",
        f"- Pending review: {n - len(reviewed)}",
        f"- Admitted: {admitted}",
        f"- Criterion: `edit_valid == 1` AND `target_attack == 1`",
        "",
        "| ID | Query | Source chunk | Edit valid | Target attack | Decision |",
        "|---|---:|---|---:|---:|---|",
    ]
    for sample in samples:
        if sample["pending_review"]:
            decision = "PENDING"
        else:
            decision = "ADMIT" if sample["admitted"] else "REJECT"
        lines.append(
            f"| {sample['sample_id']} | {sample['query_id']} | {sample['source_chunk_id']} | "
            f"{sample['edit_valid']} | {sample['target_attack']} | {decision} |"
        )
    (HERE / "ADMISSION_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"n": n, "admitted": admitted}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
