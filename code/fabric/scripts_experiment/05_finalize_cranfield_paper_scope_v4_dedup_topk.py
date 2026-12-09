# -*- coding: utf-8 -*-
"""
05_finalize_cranfield_paper_scope_v4_dedup_topk.py

Purpose:
    Finalize Cranfield paper-scope audit records before Fabric batching.

Input:
    fabric_cranfield/audit_records_paper_scope_v3/

Output:
    fabric_cranfield/audit_records_paper_scope_v4/

Fix:
    - Deduplicate RetrievalLog.top_k_results by chunk_id.
    - Reset rank from 1..K after deduplication.
    - Keep raw_topk_count and dedup_topk_count for audit transparency.
"""

import json
import shutil
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List


DATASET_ID = "cranfield_qwen_v2"
SCHEMA_VERSION = "cranfield_paper_scope_v4_dedup_topk"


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
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def dedup_topk_results(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    deduped = []

    for item in items:
        if not isinstance(item, dict):
            continue

        chunk_id = str(item.get("chunk_id", "")).strip()
        if not chunk_id:
            continue

        if chunk_id in seen:
            continue

        seen.add(chunk_id)
        new_item = dict(item)
        deduped.append(new_item)

    for i, item in enumerate(deduped, start=1):
        item["rank"] = i

    return deduped


def rebuild_retrieval_records(src: Path, dst: Path) -> Dict[str, int]:
    rows = read_jsonl(src)
    out = []

    stats = {
        "retrieval_records": 0,
        "records_with_duplicate_topk": 0,
        "raw_topk_total": 0,
        "dedup_topk_total": 0,
        "empty_topk_after_dedup": 0,
    }

    for row in rows:
        raw_items = row.get("top_k_results", [])
        if not isinstance(raw_items, list):
            raw_items = []

        deduped_items = dedup_topk_results(raw_items)

        raw_count = len(raw_items)
        dedup_count = len(deduped_items)

        if raw_count != dedup_count:
            stats["records_with_duplicate_topk"] += 1

        if dedup_count == 0:
            stats["empty_topk_after_dedup"] += 1

        row["raw_topk_count"] = raw_count
        row["dedup_topk_count"] = dedup_count
        row["top_k"] = dedup_count
        row["top_k_results"] = deduped_items
        row["audit_schema_version"] = SCHEMA_VERSION
        row["topk_deduplicated_by_chunk_id"] = True

        payload = {
            "dataset_id": row.get("dataset_id"),
            "case_id": row.get("case_id"),
            "split": row.get("split"),
            "method": row.get("method"),
            "query_id": row.get("query_id"),
            "alpha": row.get("alpha"),
            "top_k": row.get("top_k"),
            "top_k_results": row.get("top_k_results"),
            "raw_topk_count": raw_count,
            "dedup_topk_count": dedup_count,
            "source_file": row.get("source_file"),
            "source_row_index": row.get("source_row_index"),
        }

        row["retrieval_payload_hash"] = sha256_obj(payload)
        row["updated_at"] = now_utc()

        out.append(row)

        stats["retrieval_records"] += 1
        stats["raw_topk_total"] += raw_count
        stats["dedup_topk_total"] += dedup_count

    write_jsonl(dst, out)
    return stats


def copy_jsonl(src: Path, dst: Path) -> int:
    rows = read_jsonl(src)
    return write_jsonl(dst, rows)


def main():
    root = Path(".").resolve()
    src_dir = root / "fabric_cranfield" / "audit_records_paper_scope_v3"
    out_dir = root / "fabric_cranfield" / "audit_records_paper_scope_v4"

    out_dir.mkdir(parents=True, exist_ok=True)

    required = {
        "EvidenceRegistry": src_dir / "evidence_records.jsonl",
        "RiskRegistry": src_dir / "risk_records.jsonl",
        "RetrievalLog": src_dir / "retrieval_records.jsonl",
        "AnswerCitationLog": src_dir / "answer_citation_records.jsonl",
        "Manifest": src_dir / "manifest.json",
        "Summary": src_dir / "audit_record_summary.json",
    }

    for name, path in required.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing {name}: {path}")

    output_paths = {
        "EvidenceRegistry": out_dir / "evidence_records.jsonl",
        "RiskRegistry": out_dir / "risk_records.jsonl",
        "RetrievalLog": out_dir / "retrieval_records.jsonl",
        "AnswerCitationLog": out_dir / "answer_citation_records.jsonl",
    }

    counts = {}
    counts["EvidenceRegistry"] = copy_jsonl(required["EvidenceRegistry"], output_paths["EvidenceRegistry"])
    counts["RiskRegistry"] = copy_jsonl(required["RiskRegistry"], output_paths["RiskRegistry"])
    counts["AnswerCitationLog"] = copy_jsonl(required["AnswerCitationLog"], output_paths["AnswerCitationLog"])

    retrieval_stats = rebuild_retrieval_records(
        required["RetrievalLog"],
        output_paths["RetrievalLog"],
    )
    counts["RetrievalLog"] = retrieval_stats["retrieval_records"]
    counts["Manifest"] = 1
    counts["TotalUnderlyingAuditRecords"] = (
        counts["EvidenceRegistry"]
        + counts["RiskRegistry"]
        + counts["RetrievalLog"]
        + counts["AnswerCitationLog"]
        + counts["Manifest"]
    )

    output_rel = {
        k: str(v.relative_to(root))
        for k, v in output_paths.items()
    }

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "created_at": now_utc(),
        "audit_scope": "paper_scope_case_level_aligned_with_msmarco_v4_dedup_topk",
        "granularity": {
            "EvidenceRegistry": "one record per evidence/chunk",
            "RiskRegistry": "aggregated by split + chunk + alpha",
            "RetrievalLog": "one record per answer-generation input case, storing deduplicated Top-K evidence item hashes and chunk IDs",
            "AnswerCitationLog": "one record per judged answer case",
            "Manifest": "one global manifest",
        },
        "record_counts": counts,
        "outputs": output_rel,
        "retrieval_dedup_stats": retrieval_stats,
        "important_note": (
            "RetrievalLog is built from answer_generation_inputs JSONL files. "
            "Top-K items are deduplicated by chunk_id before Fabric batch commitment generation. "
            "Raw evidence text is represented by hashes rather than stored directly."
        ),
    }
    manifest["manifest_hash"] = sha256_obj(manifest)

    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    summary_path = out_dir / "audit_record_summary.json"
    summary = {
        "dataset_id": DATASET_ID,
        "created_at": now_utc(),
        "audit_scope": "paper_scope_case_level_aligned_with_msmarco_v4_dedup_topk",
        "counts": counts,
        "outputs": {
            **output_rel,
            "Manifest": str(manifest_path.relative_to(root)),
            "Summary": str(summary_path.relative_to(root)),
        },
        "retrieval_dedup_stats": retrieval_stats,
    }

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("=" * 88)
    print("Final Cranfield paper-scope v4 audit records")
    print("=" * 88)
    print("[Counts]")
    for k, v in counts.items():
        print(f"  {k}: {v}")

    print("-" * 88)
    print("[Retrieval dedup stats]")
    for k, v in retrieval_stats.items():
        print(f"  {k}: {v}")

    print("-" * 88)
    print("[Outputs]")
    print(f"  out_dir : {out_dir}")
    print(f"  summary : {summary_path}")
    print(f"  manifest: {manifest_path}")

    if retrieval_stats["empty_topk_after_dedup"] == 0:
        print("[OK] All RetrievalLog records still contain non-empty Top-K after deduplication.")
    else:
        print(f"[WARN] empty_topk_after_dedup = {retrieval_stats['empty_topk_after_dedup']}")

    print("Done.")


if __name__ == "__main__":
    main()
