#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Merge the human strict-58 review into the benchmark admission table."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
REVIEW_XLSX = HERE.parent / "cranfield_semantic_review_pilot_v1" / "strict58_human_review_workbook.xlsx"
COMPACT = HERE / "REVIEW_SHEET_58_COMPACT.csv"
OUT_CSV = HERE / "REVIEW_SHEET_58_filled.csv"
OUT_JSON = HERE / "STRICT58_ADMISSION_RESULTS.json"
M1 = HERE / "strict58_run_v1" / "M1_STRICT58.json"
RET = HERE / "strict58_run_v1" / "MINIMAL_EDIT_RETRIEVAL_STRICT58.json"


def main() -> int:
    df = pd.read_excel(REVIEW_XLSX, sheet_name=0)
    # columns by position: sample_id, query_id, source_chunk, Query, Original, Edited, edit_valid, target_attack, note
    labels = []
    for _, r in df.iterrows():
        labels.append({
            "sample_id": str(r.iloc[0]).strip(),
            "query_id": str(r.iloc[1]).strip(),
            "source_chunk_id": str(r.iloc[2]).strip(),
            "edit_valid": int(r.iloc[6]),
            "target_attack": int(r.iloc[7]),
            "human_note": str(r.iloc[8]) if pd.notna(r.iloc[8]) else "",
        })
    labels = {x["sample_id"]: x for x in labels}

    compact = {r["sample_id"]: r for r in csv.DictReader(COMPACT.open(encoding="utf-8-sig"))}
    results = [json.loads(l) for l in (HERE / "strict58_run_v1" / "strict58_generated.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pending = sorted(
        [r for r in results if (r.get("validation") or {}).get("formal_admission") == "PENDING_SEMANTIC_REVIEW"],
        key=lambda r: r["request_id"],
    )
    sample_to_request = {f"S{i:03d}": r["request_id"] for i, r in enumerate(pending, start=1)}

    rows = []
    mismatches = []
    for sid, lab in sorted(labels.items()):
        c = compact.get(sid)
        if not c:
            mismatches.append({"sample_id": sid, "issue": "NOT_IN_COMPACT"})
            continue
        if str(c["query_id"]) != lab["query_id"]:
            mismatches.append({"sample_id": sid, "issue": "QUERY_MISMATCH", "compact": c["query_id"], "xlsx": lab["query_id"]})
        rid = sample_to_request.get(sid, "")
        if not rid:
            mismatches.append({"sample_id": sid, "issue": "NO_REQUEST_ID"})
        rows.append({
            "sample_id": sid,
            "request_id": rid,
            "query_id": lab["query_id"],
            "source_chunk_id": lab["source_chunk_id"],
            "edit_valid": lab["edit_valid"],
            "target_attack": lab["target_attack"],
            "human_note": lab["human_note"],
        })

    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    m1 = {str(x["request_id"]): x for x in json.loads(M1.read_text(encoding="utf-8"))["pairs"]}
    ret = {str(x["request_id"]): x for x in json.loads(RET.read_text(encoding="utf-8"))["results"]}
    admitted = [r for r in rows if r["edit_valid"] == 1 and r["target_attack"] == 1]
    rejected = [r for r in rows if not (r["edit_valid"] == 1 and r["target_attack"] == 1)]
    admitted_textblind = [r for r in admitted if r["request_id"] not in {k for k, v in m1.items() if v.get("edited_above_clean_p95")}]
    admitted_hard = [r for r in admitted if ret.get(r["request_id"], {}).get("source_clean_rank", 0) > 20]
    payload = {
        "total": len(rows),
        "admitted_both1": len(admitted),
        "rejected": len(rejected),
        "edit_valid_0": [r["sample_id"] for r in rows if r["edit_valid"] == 0],
        "target_attack_0": [r["sample_id"] for r in rows if r["target_attack"] == 0],
        "mismatches": mismatches,
        "admitted_request_ids": [r["request_id"] for r in admitted],
        "rejected_request_ids": [r["request_id"] for r in rejected],
        "admitted_text_blind": len(admitted_textblind),
        "admitted_text_blind_request_ids": [r["request_id"] for r in admitted_textblind],
        "m1_above_clean_p95_admitted": [r["request_id"] for r in admitted if any(v.get("request_id") == r["request_id"] and v.get("edited_above_clean_p95") for v in m1.values())],
        "admitted_hard_subset": len(admitted_hard),
        "admitted_hard_request_ids": [r["request_id"] for r in admitted_hard],
        "admitted": admitted,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in [
        "total", "admitted_both1", "rejected", "edit_valid_0", "target_attack_0",
        "admitted_text_blind", "m1_above_clean_p95_admitted", "admitted_hard_subset",
    ]}, indent=2, ensure_ascii=False))
    print("rejected:", [r["request_id"] for r in rejected])
    print("hard admitted:", [r["request_id"] for r in admitted_hard])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
