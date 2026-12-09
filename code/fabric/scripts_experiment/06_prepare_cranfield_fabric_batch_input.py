# -*- coding: utf-8 -*-
"""
06_prepare_cranfield_fabric_batch_input.py

Purpose:
    Prepare batch-level commitment input for Hyperledger Fabric upload.

Input:
    fabric_cranfield/audit_records_paper_scope_v4/
        evidence_records.jsonl
        risk_records.jsonl
        retrieval_records.jsonl
        answer_citation_records.jsonl
        manifest.json

Output:
    fabric_cranfield/chaincode_input_v4/
        cranfield_audit_batches.jsonl
        cranfield_small_batches_for_fabric.jsonl
        cranfield_batch_upload_plan.json
        cranfield_batch_prepare_summary.json

Design:
    - This script does NOT invoke Fabric.
    - It only prepares batch-level commitment records.
    - Raw evidence text is not written into Fabric batch input.
    - The batch payload stores hashes, counts, IDs, and commitment roots.

Recommended Fabric chaincode name later:
    evidenceaudit_cranfield

Expected chaincode functions:
    RegisterEvidenceBatch
    RegisterRiskBatch
    RegisterRetrievalBatch
    RegisterAnswerCitationBatch
    RegisterAuditManifest
"""

import json
import math
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple


DATASET_ID = "cranfield_qwen_v2"
CHAINCODE_NAME = "evidenceaudit_cranfield"
CHANNEL_NAME = "mychannel"
SCHEMA_VERSION = "cranfield_fabric_batch_commitment_v1"


# Batch sizes aligned with previous MS MARCO-5K paper-scope audit style.
# Evidence/Risk are larger batch sizes because they are compact chunk/risk records.
# Retrieval/AnswerCitation are smaller because each row contains Top-K or answer metadata.
BATCH_SIZE_CONFIG = {
    "EvidenceRegistry": 500,
    "RiskRegistry": 500,
    "RetrievalLog": 100,
    "AnswerCitationLog": 100,
    "Manifest": 1,
}


REGISTER_FUNCTIONS = {
    "EvidenceRegistry": "RegisterEvidenceBatch",
    "RiskRegistry": "RegisterRiskBatch",
    "RetrievalLog": "RegisterRetrievalBatch",
    "AnswerCitationLog": "RegisterAnswerCitationBatch",
    "Manifest": "RegisterAuditManifest",
}


INPUT_FILES = {
    "EvidenceRegistry": "evidence_records.jsonl",
    "RiskRegistry": "risk_records.jsonl",
    "RetrievalLog": "retrieval_records.jsonl",
    "AnswerCitationLog": "answer_citation_records.jsonl",
    "Manifest": "manifest.json",
}


BATCH_PREFIX = {
    "EvidenceRegistry": "evidence_batch",
    "RiskRegistry": "risk_batch",
    "RetrievalLog": "retrieval_batch",
    "AnswerCitationLog": "answer_citation_batch",
    "Manifest": "manifest_batch",
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_text(stable_json(obj))


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if not path.exists():
        raise FileNotFoundError(f"Missing JSONL file: {path}")
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception as e:
                raise ValueError(f"Failed to parse {path} line={line_no}: {e}")
    return rows


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSON file: {path}")
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Expected dict JSON: {path}")
    return obj


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def chunk_list(items: List[Any], batch_size: int) -> List[List[Any]]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    return [items[i:i + batch_size] for i in range(0, len(items), batch_size)]


def merkle_root_from_hashes(hashes: List[str]) -> str:
    """
    Simple deterministic Merkle root.
    If odd number of leaves, duplicate the last leaf.
    """
    if not hashes:
        return sha256_text("EMPTY_MERKLE_ROOT")

    level = list(hashes)
    while len(level) > 1:
        if len(level) % 2 == 1:
            level.append(level[-1])
        next_level = []
        for i in range(0, len(level), 2):
            combined = level[i] + level[i + 1]
            next_level.append(sha256_text(combined))
        level = next_level
    return level[0]


def compact_record_for_commitment(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Keep enough information for deterministic commitment while avoiding raw long fields.
    Current v4 records already avoid raw evidence text in RetrievalLog.
    This function further normalizes commitment input.
    """
    record_type = record.get("record_type", "")
    record_id = record.get("record_id", "")

    compact = {
        "record_type": record_type,
        "record_id": record_id,
        "dataset_id": record.get("dataset_id", DATASET_ID),
    }

    # Type-specific compact fields.
    if record_type == "EvidenceRegistry":
        compact.update({
            "chunk_id": record.get("chunk_id", ""),
            "doc_id": record.get("doc_id", ""),
            "provider_pseudonym": record.get("provider_pseudonym", ""),
            "evidence_hash": record.get("evidence_hash", ""),
            "content_hash": record.get("content_hash", ""),
        })

    elif record_type == "RiskRegistry":
        compact.update({
            "split": record.get("split", ""),
            "chunk_id": record.get("chunk_id", ""),
            "alpha": record.get("alpha", ""),
            "risk_mean": record.get("risk_mean", ""),
            "risk_min": record.get("risk_min", ""),
            "risk_max": record.get("risk_max", ""),
            "observation_count": record.get("observation_count", ""),
            "model_version": record.get("model_version", ""),
            "risk_payload_hash": record.get("risk_payload_hash", ""),
        })

    elif record_type == "RetrievalLog":
        compact.update({
            "case_id": record.get("case_id", ""),
            "split": record.get("split", ""),
            "method": record.get("method", ""),
            "query_id": record.get("query_id", ""),
            "alpha": record.get("alpha", ""),
            "top_k": record.get("top_k", ""),
            "top_k_results": record.get("top_k_results", []),
            "retrieval_payload_hash": record.get("retrieval_payload_hash", ""),
        })

    elif record_type == "AnswerCitationLog":
        compact.update({
            "split": record.get("split", ""),
            "method": record.get("method", ""),
            "query_id": record.get("query_id", ""),
            "alpha": record.get("alpha", ""),
            "answer_hash": record.get("answer_hash", ""),
            "cited_chunks": record.get("cited_chunks", []),
            "correctness": record.get("correctness", ""),
            "support_label": record.get("support_label", ""),
            "gen_asr": record.get("gen_asr", ""),
            "poison_claim": record.get("poison_claim", ""),
            "cited_poison": record.get("cited_poison", ""),
            "answer_citation_payload_hash": record.get("answer_citation_payload_hash", ""),
        })

    else:
        # Manifest or unknown records.
        compact.update(record)

    compact["compact_hash"] = sha256_obj(compact)
    return compact


def build_batch(record_type: str,
                batch_index: int,
                records: List[Dict[str, Any]],
                source_file: str) -> Dict[str, Any]:

    prefix = BATCH_PREFIX[record_type]
    batch_id = f"{prefix}_{batch_index:04d}"

    compact_records = [compact_record_for_commitment(r) for r in records]
    record_hashes = [r["compact_hash"] for r in compact_records]
    record_ids = [r.get("record_id", "") for r in compact_records]

    merkle_root = merkle_root_from_hashes(record_hashes)

    batch_payload = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "record_type": record_type,
        "batch_id": batch_id,
        "batch_index": batch_index,
        "record_count": len(compact_records),
        "record_ids": record_ids,
        "record_hashes": record_hashes,
        "merkle_root": merkle_root,
        "source_file": source_file,
    }

    batch_commitment = sha256_obj(batch_payload)

    batch_record = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "chaincode_name": CHAINCODE_NAME,
        "channel_name": CHANNEL_NAME,
        "record_type": record_type,
        "register_function": REGISTER_FUNCTIONS[record_type],
        "batch_id": batch_id,
        "batch_key": f"batch::{batch_id}",
        "batch_index": batch_index,
        "record_count": len(compact_records),
        "first_record_id": record_ids[0] if record_ids else "",
        "last_record_id": record_ids[-1] if record_ids else "",
        "record_hashes_hash": sha256_obj(record_hashes),
        "record_ids_hash": sha256_obj(record_ids),
        "merkle_root": merkle_root,
        "batch_commitment": batch_commitment,
        "source_file": source_file,
        "created_at": now_utc(),
    }

    # This is the metadata payload to pass to chaincode.
    # Upload scripts can send it as one JSON string argument after batch_id.
    chain_payload = {
        "batch_id": batch_id,
        "dataset_id": DATASET_ID,
        "record_type": record_type,
        "record_count": len(compact_records),
        "first_record_id": batch_record["first_record_id"],
        "last_record_id": batch_record["last_record_id"],
        "record_ids_hash": batch_record["record_ids_hash"],
        "record_hashes_hash": batch_record["record_hashes_hash"],
        "merkle_root": merkle_root,
        "batch_commitment": batch_commitment,
        "source_file": source_file,
        "schema_version": SCHEMA_VERSION,
        "created_at": batch_record["created_at"],
    }

    batch_record["chain_payload"] = chain_payload
    batch_record["chain_payload_hash"] = sha256_obj(chain_payload)

    # Generic invoke object. If chaincode signature differs, only upload script needs adjustment.
    batch_record["fabric_invoke"] = {
        "function": REGISTER_FUNCTIONS[record_type],
        "args": [
            batch_id,
            json.dumps(chain_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        ],
    }

    return batch_record


def load_records_by_type(input_dir: Path) -> Dict[str, List[Dict[str, Any]]]:
    records_by_type = {}

    for record_type, filename in INPUT_FILES.items():
        path = input_dir / filename

        if record_type == "Manifest":
            manifest = read_json(path)
            manifest_record = {
                "record_type": "Manifest",
                "record_id": f"manifest::{DATASET_ID}",
                "dataset_id": DATASET_ID,
                "manifest_hash": sha256_obj(manifest),
                "manifest": manifest,
                "source_file": str(path),
            }
            records_by_type[record_type] = [manifest_record]
        else:
            rows = read_jsonl(path)
            # Ensure record_type is set.
            for row in rows:
                row["record_type"] = record_type
            records_by_type[record_type] = rows

    return records_by_type


def main():
    root = Path(".").resolve()
    input_dir = root / "fabric_cranfield" / "audit_records_paper_scope_v4"
    out_dir = root / "fabric_cranfield" / "chaincode_input_v4"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Prepare Cranfield Fabric batch-level commitment input")
    print("=" * 88)
    print(f"root     : {root}")
    print(f"input_dir: {input_dir}")
    print(f"out_dir  : {out_dir}")
    print("-" * 88)

    records_by_type = load_records_by_type(input_dir)

    all_batches = []
    type_stats = {}

    for record_type in [
        "EvidenceRegistry",
        "RiskRegistry",
        "RetrievalLog",
        "AnswerCitationLog",
        "Manifest",
    ]:
        records = records_by_type[record_type]
        batch_size = BATCH_SIZE_CONFIG[record_type]
        groups = chunk_list(records, batch_size)

        type_batches = []

        for idx, group in enumerate(groups, start=1):
            batch = build_batch(
                record_type=record_type,
                batch_index=idx,
                records=group,
                source_file=str((input_dir / INPUT_FILES[record_type]).relative_to(root)),
            )
            type_batches.append(batch)
            all_batches.append(batch)

        type_stats[record_type] = {
            "underlying_records": len(records),
            "batch_size": batch_size,
            "num_batches": len(type_batches),
            "first_batch_id": type_batches[0]["batch_id"] if type_batches else "",
            "last_batch_id": type_batches[-1]["batch_id"] if type_batches else "",
        }

    batches_path = out_dir / "cranfield_audit_batches.jsonl"
    small_batches_path = out_dir / "cranfield_small_batches_for_fabric.jsonl"
    upload_plan_path = out_dir / "cranfield_batch_upload_plan.json"
    summary_path = out_dir / "cranfield_batch_prepare_summary.json"

    write_jsonl(batches_path, all_batches)

    # Small batches file contains only what upload scripts need.
    small_rows = []
    for idx, batch in enumerate(all_batches, start=1):
        small_rows.append({
            "seq": idx,
            "record_type": batch["record_type"],
            "register_function": batch["register_function"],
            "batch_id": batch["batch_id"],
            "record_count": batch["record_count"],
            "batch_commitment": batch["batch_commitment"],
            "merkle_root": batch["merkle_root"],
            "chain_payload": batch["chain_payload"],
            "fabric_invoke": batch["fabric_invoke"],
        })

    write_jsonl(small_batches_path, small_rows)

    upload_plan = {
        "dataset_id": DATASET_ID,
        "chaincode_name": CHAINCODE_NAME,
        "channel_name": CHANNEL_NAME,
        "created_at": now_utc(),
        "schema_version": SCHEMA_VERSION,
        "input_audit_dir": str(input_dir.relative_to(root)),
        "batch_files": {
            "full_batches_jsonl": str(batches_path.relative_to(root)),
            "small_batches_for_fabric_jsonl": str(small_batches_path.relative_to(root)),
        },
        "register_functions": REGISTER_FUNCTIONS,
        "batch_size_config": BATCH_SIZE_CONFIG,
        "type_stats": type_stats,
        "total_batches": len(all_batches),
        "total_underlying_records": sum(v["underlying_records"] for v in type_stats.values()),
        "upload_order": [
            "EvidenceRegistry",
            "RiskRegistry",
            "RetrievalLog",
            "AnswerCitationLog",
            "Manifest",
        ],
        "important_note": (
            "This file prepares batch-level commitments only. "
            "Fabric upload should invoke each register_function with batch_id and chain_payload JSON. "
            "If the chaincode signature differs, adapt the upload script but keep the same batch commitments."
        ),
    }

    with upload_plan_path.open("w", encoding="utf-8") as f:
        json.dump(upload_plan, f, ensure_ascii=False, indent=2)

    summary = {
        "dataset_id": DATASET_ID,
        "created_at": now_utc(),
        "schema_version": SCHEMA_VERSION,
        "chaincode_name": CHAINCODE_NAME,
        "channel_name": CHANNEL_NAME,
        "type_stats": type_stats,
        "total_batches": len(all_batches),
        "total_underlying_records": upload_plan["total_underlying_records"],
        "outputs": {
            "full_batches_jsonl": str(batches_path.relative_to(root)),
            "small_batches_for_fabric_jsonl": str(small_batches_path.relative_to(root)),
            "upload_plan_json": str(upload_plan_path.relative_to(root)),
            "summary_json": str(summary_path.relative_to(root)),
        },
    }

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[Batch type stats]")
    for record_type, stat in type_stats.items():
        print(
            f"  {record_type}: records={stat['underlying_records']} | "
            f"batch_size={stat['batch_size']} | batches={stat['num_batches']}"
        )

    print("-" * 88)
    print(f"total_underlying_records: {summary['total_underlying_records']}")
    print(f"total_batches           : {summary['total_batches']}")
    print("-" * 88)
    print("[Outputs]")
    print(f"  full batches : {batches_path}")
    print(f"  small batches: {small_batches_path}")
    print(f"  upload plan  : {upload_plan_path}")
    print(f"  summary      : {summary_path}")
    print("Done.")


if __name__ == "__main__":
    main()
