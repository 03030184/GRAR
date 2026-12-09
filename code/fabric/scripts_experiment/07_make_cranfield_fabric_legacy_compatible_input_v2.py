# -*- coding: utf-8 -*-
"""
07_make_cranfield_fabric_legacy_compatible_input_v2.py

Purpose:
    Generate legacy-compatible Fabric input for evidenceaudit_cranfield.

Fix:
    Add required field:
        value_hash

Required by old chaincode QueryRecord schema:
    audit_version
    run_id
    batch_hash
    num_records
    value_hash
"""

import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone


PROJECT_ROOT = Path(".").resolve()
IN_PATH = PROJECT_ROOT / "fabric_cranfield" / "chaincode_input_v4" / "cranfield_small_batches_for_fabric.jsonl"
OUT_PATH = PROJECT_ROOT / "fabric_cranfield" / "chaincode_input_v4" / "cranfield_small_batches_for_fabric_legacy_compatible_v2.jsonl"
SUMMARY_PATH = PROJECT_ROOT / "fabric_cranfield" / "chaincode_input_v4" / "cranfield_legacy_compatible_v2_summary.json"


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def stable_json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_obj(obj):
    return sha256_text(stable_json(obj))


def main():
    rows = []
    with IN_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    out_rows = []

    for row in rows:
        cp = row["chain_payload"]

        legacy_value = {
            # Required old schema fields
            "audit_version": cp.get("schema_version", "cranfield_fabric_batch_commitment_v1"),
            "run_id": cp.get("dataset_id", "cranfield_qwen_v2"),
            "batch_hash": cp.get("batch_commitment", row.get("batch_commitment", "")),
            "num_records": cp.get("record_count", row.get("record_count", 0)),

            # Audit metadata
            "dataset_id": cp.get("dataset_id", "cranfield_qwen_v2"),
            "record_type": cp.get("record_type", row.get("record_type", "")),
            "batch_id": cp.get("batch_id", row.get("batch_id", "")),
            "record_count": cp.get("record_count", row.get("record_count", 0)),
            "first_record_id": cp.get("first_record_id", ""),
            "last_record_id": cp.get("last_record_id", ""),
            "record_ids_hash": cp.get("record_ids_hash", ""),
            "record_hashes_hash": cp.get("record_hashes_hash", ""),
            "merkle_root": cp.get("merkle_root", row.get("merkle_root", "")),
            "batch_commitment": cp.get("batch_commitment", row.get("batch_commitment", "")),
            "source_file": cp.get("source_file", ""),
            "schema_version": cp.get("schema_version", "cranfield_fabric_batch_commitment_v1"),
            "created_at": cp.get("created_at", now_utc()),
        }

        # Add required value_hash.
        # It is computed before inserting value_hash itself.
        legacy_value["value_hash"] = sha256_obj(legacy_value)

        value_json = json.dumps(
            legacy_value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":")
        )

        new_row = dict(row)
        new_row["legacy_chain_payload"] = legacy_value
        new_row["fabric_invoke"] = {
            "function": row["register_function"],
            "args": [
                row["batch_id"],
                value_json,
            ],
        }

        out_rows.append(new_row)

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary = {
        "created_at": now_utc(),
        "input": str(IN_PATH),
        "output": str(OUT_PATH),
        "num_batches": len(out_rows),
        "required_schema_fields": [
            "audit_version",
            "run_id",
            "batch_hash",
            "num_records",
            "value_hash"
        ],
        "note": "Legacy-compatible v2 payload generated with value_hash."
    }

    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 88)
    print("Legacy-compatible v2 Cranfield Fabric input generated")
    print("=" * 88)
    print("input :", IN_PATH)
    print("output:", OUT_PATH)
    print("batches:", len(out_rows))
    print("summary:", SUMMARY_PATH)
    print("Done.")


if __name__ == "__main__":
    main()
