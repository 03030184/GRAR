# -*- coding: utf-8 -*-
"""
01_prepare_cranfield_audit_records.py

Purpose:
    Convert Cranfield Qwen-v2 experiment outputs into five audit record types:
    1) EvidenceRegistry
    2) RiskRegistry
    3) RetrievalLog
    4) AnswerCitationLog
    5) Manifest

Design:
    - This script does NOT write to Fabric.
    - It only prepares local JSONL audit records.
    - Poison labels are NOT written into deployable chain records.
    - Offline labels may exist in source files but are excluded from final audit records.

Usage:
    cd E:\\GraphRAG_Cranfield_Qwen_v2
    python fabric_cranfield\\scripts\\01_prepare_cranfield_audit_records.py
"""

import csv
import json
import hashlib
import argparse
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple


DATASET_ID = "cranfield_qwen_v2"
PROJECT_NAME = "GNN-Risk-Aware GraphRAG Cranfield Qwen-v2"
AUDIT_SCHEMA_VERSION = "cranfield_audit_v1"


# -----------------------------
# Basic utilities
# -----------------------------

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_obj(obj: Any) -> str:
    return sha256_text(stable_json(obj))


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception:
                print(f"[WARN] failed to parse jsonl: {path} line={line_no}")
    return rows


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_csv(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def load_table(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return read_csv(path)
    if suffix == ".jsonl":
        return read_jsonl(path)
    if suffix == ".json":
        obj = read_json(path)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            # Common cases: {"records": [...]}, {"data": [...]}, {"results": [...]}
            for key in ["records", "data", "results", "rows", "items"]:
                if key in obj and isinstance(obj[key], list):
                    return [x for x in obj[key] if isinstance(x, dict)]
            return [obj]
    return []


def first_existing(row: Dict[str, Any], keys: List[str], default: Any = "") -> Any:
    for k in keys:
        if k in row and row[k] not in [None, ""]:
            return row[k]
    return default


def safe_float(x: Any, default: Optional[float] = None) -> Optional[float]:
    if x is None or x == "":
        return default
    try:
        return float(x)
    except Exception:
        return default


def safe_int(x: Any, default: Optional[int] = None) -> Optional[int]:
    if x is None or x == "":
        return default
    try:
        return int(float(x))
    except Exception:
        return default


def parse_json_maybe(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, (dict, list)):
        return x
    if not isinstance(x, str):
        return x
    s = x.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    # Some csv cells may use Python-style list strings. Avoid eval for safety.
    # Fall back to comma split only if it looks like a list of IDs.
    if "," in s:
        return [item.strip().strip("'").strip('"') for item in s.strip("[]").split(",") if item.strip()]
    return s


def normalize_id(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def clean_record_for_chain(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Remove fields that should not be treated as deployable chain metadata.
    This avoids writing explicit poison/attack labels onto the audit chain.
    """
    banned_keywords = [
        "is_poison",
        "poison_label",
        "label",
        "attack_type",
        "poison_type",
        "target_answer",
        "attack_answer",
        "oracle",
    ]
    cleaned = {}
    for k, v in row.items():
        lk = k.lower()
        if any(bad in lk for bad in banned_keywords):
            continue
        cleaned[k] = v
    return cleaned


# -----------------------------
# File discovery
# -----------------------------

def find_files(root: Path, patterns: List[str]) -> List[Path]:
    out = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        name = p.name.lower()
        full = str(p).lower()
        if any(pat.lower() in name or pat.lower() in full for pat in patterns):
            if p.suffix.lower() in [".csv", ".json", ".jsonl"]:
                out.append(p)
    return sorted(set(out))


def discover_source_files(root: Path) -> Dict[str, List[Path]]:
    robustness = root / "robustness"

    evidence_files = find_files(root, [
        "all_chunks",
        "chunks.json",
        "chunks.jsonl",
        "chunks.csv",
    ])

    retrieval_files = find_files(robustness, [
        "retrieval_details_top50",
        "vanilla_graphrag_details_top50",
        "gnn_graphrag_details_top50",
        "retrieval_details",
        "graphrag_details",
    ])

    # Avoid final summary tables as retrieval row sources when detailed rows exist.
    retrieval_files = [
        p for p in retrieval_files
        if "summary" not in p.name.lower()
        and "manifest" not in p.name.lower()
        and "comparison" not in p.name.lower()
        and "paper_table" not in p.name.lower()
        and "table_" not in p.name.lower()
    ]

    answer_files = find_files(robustness, [
        "answer_judge_results",
    ])

    risk_files = []
    for p in retrieval_files:
        if "gnn" in str(p).lower():
            risk_files.append(p)

    final_files = find_files(robustness / "final_results_qwen_v2", [
        "final_results_summary",
        "final_results_manifest",
        "table_selected_alpha",
        "table_gnn_detector",
        "table_retrieval_paper",
        "table_answer_judge_paper",
    ]) if (robustness / "final_results_qwen_v2").exists() else []

    return {
        "evidence": evidence_files,
        "retrieval": retrieval_files,
        "risk": sorted(set(risk_files)),
        "answer": answer_files,
        "final": final_files,
    }


# -----------------------------
# Record builders
# -----------------------------

def build_evidence_records(root: Path, files: List[Path]) -> List[Dict[str, Any]]:
    records = []
    seen = set()

    for path in files:
        try:
            rows = load_table(path)
        except Exception as e:
            print(f"[WARN] cannot load evidence source {path}: {e}")
            continue

        if not rows:
            continue

        for row in rows:
            chunk_id = normalize_id(first_existing(row, [
                "chunk_id", "id", "cid", "chunk", "evidence_id"
            ]))

            text = first_existing(row, [
                "text", "content", "chunk_text", "passage", "body"
            ], "")

            doc_id = normalize_id(first_existing(row, [
                "doc_id", "document_id", "source_doc_id", "docid", "document"
            ], ""))

            # If no chunk_id but there is text, create a stable ID from content.
            if not chunk_id and text:
                chunk_id = "chunk_hash_" + sha256_text(str(text))[:16]

            if not chunk_id:
                continue

            key = (chunk_id, doc_id)
            if key in seen:
                continue
            seen.add(key)

            provider_pseudonym = normalize_id(first_existing(row, [
                "provider_pseudonym", "provider", "source_provider"
            ], "provider::cranfield_default"))

            evidence_payload = {
                "dataset_id": DATASET_ID,
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "provider_pseudonym": provider_pseudonym,
                "content_hash": sha256_text(str(text)) if text else "",
                "source_file": str(path.relative_to(root)),
            }

            record = {
                "record_type": "EvidenceRegistry",
                "record_id": f"evidence::{DATASET_ID}::{chunk_id}",
                "dataset_id": DATASET_ID,
                "chunk_id": chunk_id,
                "doc_id": doc_id,
                "provider_pseudonym": provider_pseudonym,
                "evidence_hash": sha256_obj(evidence_payload),
                "content_hash": evidence_payload["content_hash"],
                "source_file": str(path.relative_to(root)),
                "created_at": now_utc(),
            }
            records.append(record)

    return records


def infer_dataset_split(row: Dict[str, Any], path: Path) -> str:
    val = first_existing(row, [
        "dataset", "dataset_id", "poison_rate", "split", "corpus"
    ], "")
    if val:
        return str(val)

    s = str(path).lower()
    for p in ["poison_rate_10", "poison_rate_20", "poison_rate_30"]:
        if p in s:
            return p
    return "unknown"


def infer_method(row: Dict[str, Any], path: Path) -> str:
    val = first_existing(row, ["method", "retrieval_method", "system", "model"], "")
    if val:
        return str(val)

    s = str(path).lower()
    if "vanilla_graphrag" in s:
        return "vanilla_graphrag"
    if "gnn_risk_aware_graphrag" in s or "gnn_graphrag" in s:
        return "gnn_risk_aware_graphrag"
    if "gnn_risk_aware_retrieval" in s:
        return "gnn_risk_aware_rag"
    if "retrieval_matrix" in s:
        return "vanilla_rag"
    return "unknown_method"


def build_risk_records(root: Path, files: List[Path]) -> List[Dict[str, Any]]:
    records = []
    seen = set()

    for path in files:
        try:
            rows = load_table(path)
        except Exception as e:
            print(f"[WARN] cannot load risk source {path}: {e}")
            continue

        for row in rows:
            risk_score = safe_float(first_existing(row, [
                "risk_score", "risk", "gnn_risk", "pred_risk", "risk_mean"
            ], None), None)

            # If no risk score, this row cannot be a RiskRegistry record.
            if risk_score is None:
                continue

            chunk_id = normalize_id(first_existing(row, [
                "chunk_id", "candidate_chunk_id", "evidence_id", "cid"
            ], ""))

            query_id = normalize_id(first_existing(row, [
                "query_id", "qid", "question_id"
            ], ""))

            alpha = first_existing(row, ["alpha", "risk_alpha"], "")
            method = infer_method(row, path)
            split = infer_dataset_split(row, path)

            if not chunk_id:
                continue

            model_version = "rgcn_risk_detector_qwen_v2"
            key = (split, method, query_id, chunk_id, str(alpha), str(risk_score))
            if key in seen:
                continue
            seen.add(key)

            payload = {
                "dataset_id": DATASET_ID,
                "split": split,
                "method": method,
                "query_id": query_id,
                "chunk_id": chunk_id,
                "risk_score": risk_score,
                "alpha": alpha,
                "model_version": model_version,
                "source_file": str(path.relative_to(root)),
            }

            record = {
                "record_type": "RiskRegistry",
                "record_id": f"risk::{DATASET_ID}::{split}::{method}::{query_id}::{chunk_id}::{alpha}",
                "dataset_id": DATASET_ID,
                "split": split,
                "method": method,
                "query_id": query_id,
                "chunk_id": chunk_id,
                "risk_score": risk_score,
                "alpha": alpha,
                "model_version": model_version,
                "risk_payload_hash": sha256_obj(payload),
                "source_file": str(path.relative_to(root)),
                "created_at": now_utc(),
            }
            records.append(record)

    return records


def build_retrieval_records(root: Path, files: List[Path]) -> List[Dict[str, Any]]:
    records = []
    seen = set()

    for path in files:
        try:
            rows = load_table(path)
        except Exception as e:
            print(f"[WARN] cannot load retrieval source {path}: {e}")
            continue

        for idx, row in enumerate(rows):
            method = infer_method(row, path)
            split = infer_dataset_split(row, path)

            query_id = normalize_id(first_existing(row, [
                "query_id", "qid", "question_id", "query_idx"
            ], ""))

            chunk_id = normalize_id(first_existing(row, [
                "chunk_id", "candidate_chunk_id", "evidence_id", "cid"
            ], ""))

            rank = safe_int(first_existing(row, [
                "rank", "retrieval_rank", "rerank_rank", "topk_rank"
            ], idx + 1), idx + 1)

            alpha = first_existing(row, ["alpha", "risk_alpha"], "")

            base_score = safe_float(first_existing(row, [
                "base_score", "sim_score", "similarity", "score", "retrieval_score"
            ], None), None)

            risk_score = safe_float(first_existing(row, [
                "risk_score", "risk", "gnn_risk", "pred_risk"
            ], None), None)

            final_score = safe_float(first_existing(row, [
                "final_score", "rerank_score", "combined_score"
            ], None), None)

            # Some summary rows do not have chunk_id. Skip those.
            if not query_id or not chunk_id:
                continue

            clean_row = clean_record_for_chain(row)

            key = (split, method, query_id, chunk_id, str(alpha), rank)
            if key in seen:
                continue
            seen.add(key)

            payload = {
                "dataset_id": DATASET_ID,
                "split": split,
                "method": method,
                "query_id": query_id,
                "chunk_id": chunk_id,
                "rank": rank,
                "alpha": alpha,
                "base_score": base_score,
                "risk_score": risk_score,
                "final_score": final_score,
                "source_file": str(path.relative_to(root)),
            }

            record = {
                "record_type": "RetrievalLog",
                "record_id": f"retrieval::{DATASET_ID}::{split}::{method}::{query_id}::{alpha}::{rank}::{chunk_id}",
                "dataset_id": DATASET_ID,
                "split": split,
                "method": method,
                "query_id": query_id,
                "chunk_id": chunk_id,
                "rank": rank,
                "alpha": alpha,
                "base_score": base_score,
                "risk_score": risk_score,
                "final_score": final_score,
                "retrieval_payload_hash": sha256_obj(payload),
                "source_file": str(path.relative_to(root)),
                "created_at": now_utc(),
            }

            # Keep a compact hash of the original clean metadata, not the raw labels.
            record["source_row_hash"] = sha256_obj(clean_row)
            records.append(record)

    return records


def extract_chunk_list_from_answer_row(row: Dict[str, Any]) -> List[str]:
    candidate_keys = [
        "citation_chunk_ids",
        "cited_chunk_ids",
        "context_chunk_ids",
        "used_chunk_ids",
        "citations",
        "cited_chunks",
        "supporting_chunk_ids",
    ]

    out = []
    for key in candidate_keys:
        if key not in row or row[key] in [None, ""]:
            continue
        val = parse_json_maybe(row[key])

        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    cid = first_existing(item, ["chunk_id", "id", "cid", "evidence_id"], "")
                    if cid:
                        out.append(str(cid))
                else:
                    out.append(str(item))
        elif isinstance(val, dict):
            for _, item in val.items():
                if isinstance(item, dict):
                    cid = first_existing(item, ["chunk_id", "id", "cid", "evidence_id"], "")
                    if cid:
                        out.append(str(cid))
                elif isinstance(item, list):
                    for x in item:
                        out.append(str(x))
        elif isinstance(val, str):
            if val.strip():
                out.append(val.strip())

    # Normalize and deduplicate.
    norm = []
    seen = set()
    for x in out:
        x = x.strip().strip("'").strip('"')
        if not x or x in seen:
            continue
        seen.add(x)
        norm.append(x)
    return norm


def build_answer_citation_records(root: Path, files: List[Path]) -> List[Dict[str, Any]]:
    records = []
    seen = set()

    for path in files:
        try:
            rows = load_table(path)
        except Exception as e:
            print(f"[WARN] cannot load answer source {path}: {e}")
            continue

        for idx, row in enumerate(rows):
            split = infer_dataset_split(row, path)
            method = infer_method(row, path)

            query_id = normalize_id(first_existing(row, [
                "query_id", "qid", "question_id", "query_idx"
            ], ""))

            alpha = first_existing(row, ["alpha", "risk_alpha"], "")

            answer_text = first_existing(row, [
                "answer", "generated_answer", "response", "model_answer"
            ], "")

            correctness = first_existing(row, [
                "correctness", "judge_correctness", "is_correct"
            ], "")

            support_label = first_existing(row, [
                "support", "support_label", "evidence_support", "clean_supported"
            ], "")

            gen_asr = first_existing(row, [
                "GenASR", "gen_asr", "is_gen_asr", "attack_success"
            ], "")

            cited_chunks = extract_chunk_list_from_answer_row(row)

            if not query_id:
                query_id = f"row_{idx}"

            answer_hash = sha256_text(str(answer_text)) if answer_text else sha256_obj(row)

            key = (split, method, query_id, str(alpha), answer_hash)
            if key in seen:
                continue
            seen.add(key)

            payload = {
                "dataset_id": DATASET_ID,
                "split": split,
                "method": method,
                "query_id": query_id,
                "alpha": alpha,
                "answer_hash": answer_hash,
                "cited_chunks": cited_chunks,
                "correctness": str(correctness),
                "support_label": str(support_label),
                "gen_asr": str(gen_asr),
                "source_file": str(path.relative_to(root)),
            }

            record = {
                "record_type": "AnswerCitationLog",
                "record_id": f"answer_citation::{DATASET_ID}::{split}::{method}::{query_id}::{alpha}",
                "dataset_id": DATASET_ID,
                "split": split,
                "method": method,
                "query_id": query_id,
                "alpha": alpha,
                "answer_hash": answer_hash,
                "cited_chunks": cited_chunks,
                "correctness": str(correctness),
                "support_label": str(support_label),
                "gen_asr": str(gen_asr),
                "answer_citation_payload_hash": sha256_obj(payload),
                "source_file": str(path.relative_to(root)),
                "created_at": now_utc(),
            }
            records.append(record)

    return records


def build_manifest(root: Path,
                   source_files: Dict[str, List[Path]],
                   counts: Dict[str, int],
                   output_files: Dict[str, str]) -> Dict[str, Any]:

    manifest_payload = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "project_name": PROJECT_NAME,
        "created_at": now_utc(),
        "record_counts": counts,
        "source_files": {
            k: [str(p.relative_to(root)) for p in v]
            for k, v in source_files.items()
        },
        "output_files": output_files,
        "note": (
            "This manifest describes local audit records prepared for Fabric batch-level "
            "commitment. Explicit poison labels are excluded from deployable audit records."
        ),
    }

    manifest_payload["manifest_hash"] = sha256_obj(manifest_payload)
    return manifest_payload


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".", help="Project root, default=current directory")
    parser.add_argument("--out", type=str, default="fabric_cranfield/audit_records", help="Output audit record directory")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = (root / args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Prepare Cranfield Qwen-v2 audit records")
    print("=" * 80)
    print(f"root: {root}")
    print(f"out : {out_dir}")
    print("-" * 80)

    source_files = discover_source_files(root)

    print("[Discovered source files]")
    for k, files in source_files.items():
        print(f"  {k}: {len(files)}")
        for p in files[:20]:
            print(f"    - {p.relative_to(root)}")
        if len(files) > 20:
            print(f"    ... {len(files) - 20} more")
    print("-" * 80)

    evidence_records = build_evidence_records(root, source_files["evidence"])
    risk_records = build_risk_records(root, source_files["risk"])
    retrieval_records = build_retrieval_records(root, source_files["retrieval"])
    answer_records = build_answer_citation_records(root, source_files["answer"])

    output_paths = {
        "EvidenceRegistry": out_dir / "evidence_records.jsonl",
        "RiskRegistry": out_dir / "risk_records.jsonl",
        "RetrievalLog": out_dir / "retrieval_records.jsonl",
        "AnswerCitationLog": out_dir / "answer_citation_records.jsonl",
    }

    counts = {}
    counts["EvidenceRegistry"] = write_jsonl(output_paths["EvidenceRegistry"], evidence_records)
    counts["RiskRegistry"] = write_jsonl(output_paths["RiskRegistry"], risk_records)
    counts["RetrievalLog"] = write_jsonl(output_paths["RetrievalLog"], retrieval_records)
    counts["AnswerCitationLog"] = write_jsonl(output_paths["AnswerCitationLog"], answer_records)
    counts["Manifest"] = 1
    counts["TotalUnderlyingAuditRecords"] = sum(counts[k] for k in [
        "EvidenceRegistry",
        "RiskRegistry",
        "RetrievalLog",
        "AnswerCitationLog",
        "Manifest",
    ])

    output_files_for_manifest = {
        k: str(v.relative_to(root))
        for k, v in output_paths.items()
    }

    manifest = build_manifest(
        root=root,
        source_files=source_files,
        counts=counts,
        output_files=output_files_for_manifest,
    )

    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    summary_path = out_dir / "audit_record_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({
            "dataset_id": DATASET_ID,
            "created_at": now_utc(),
            "counts": counts,
            "outputs": {
                **output_files_for_manifest,
                "Manifest": str(manifest_path.relative_to(root)),
                "Summary": str(summary_path.relative_to(root)),
            },
            "source_file_counts": {k: len(v) for k, v in source_files.items()},
        }, f, ensure_ascii=False, indent=2)

    print("[Audit record counts]")
    for k, v in counts.items():
        print(f"  {k}: {v}")

    print("-" * 80)
    print("[Outputs]")
    for k, p in output_paths.items():
        print(f"  {k}: {p}")
    print(f"  Manifest: {manifest_path}")
    print(f"  Summary : {summary_path}")
    print("-" * 80)

    if counts["EvidenceRegistry"] == 0:
        print("[WARN] EvidenceRegistry count is 0.")
        print("       The script did not find all_chunks/chunk source files.")
        print("       You should locate all_chunks files before final Fabric upload.")

    if counts["RiskRegistry"] == 0:
        print("[WARN] RiskRegistry count is 0.")
        print("       The script did not find risk_score columns in GNN result files.")

    if counts["RetrievalLog"] == 0:
        print("[WARN] RetrievalLog count is 0.")
        print("       The script did not find detailed retrieval rows with query_id and chunk_id.")

    if counts["AnswerCitationLog"] == 0:
        print("[WARN] AnswerCitationLog count is 0.")
        print("       The script did not find answer_judge_results rows.")

    print("Done.")


if __name__ == "__main__":
    main()
