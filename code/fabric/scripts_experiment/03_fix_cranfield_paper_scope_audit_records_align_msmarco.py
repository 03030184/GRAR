# -*- coding: utf-8 -*-
"""
03_fix_cranfield_paper_scope_audit_records_align_msmarco.py

Purpose:
    Fix Cranfield paper-scope audit records to align with MS MARCO-5K audit granularity.

Fixes:
    1. Read only answer_judge_results.csv, not both csv and jsonl.
    2. AnswerCitationLog becomes one record per judged answer row.
       Expected: 2025 selected-alpha + 675 fixed-alpha05 = 2700.
    3. RetrievalLog becomes one record per judged answer case.
       Expected: 2700.
    4. RetrievalLog stores Top-K list inside one record.
       If detailed retrieval rows cannot be matched, fall back to context/cited chunk IDs from answer judge row.

Input:
    fabric_cranfield/audit_records/
        evidence_records.jsonl
        risk_records.jsonl
        retrieval_records.jsonl

    robustness/answer_judge_qwen_v2/answer_judge_results.csv
    robustness/answer_judge_qwen_v2_alpha05/answer_judge_results.csv

Output:
    fabric_cranfield/audit_records_paper_scope_v2/
        evidence_records.jsonl
        risk_records.jsonl
        retrieval_records.jsonl
        answer_citation_records.jsonl
        manifest.json
        audit_record_summary.json

Usage:
    cd E:\\GraphRAG_Cranfield_Qwen_v2
    python fabric_cranfield\\scripts\\03_fix_cranfield_paper_scope_audit_records_align_msmarco.py
"""

import csv
import json
import re
import hashlib
import statistics
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple, Optional


DATASET_ID = "cranfield_qwen_v2"
SCHEMA_VERSION = "cranfield_paper_scope_v2_aligned_with_msmarco"
TOP_K = 5


# =============================================================================
# Basic utilities
# =============================================================================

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
        return rows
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
                print(f"[WARN] failed to parse jsonl: {path} line={line_no} err={e}")
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def read_csv(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(dict(row))
    return rows


def first_existing(row: Dict[str, Any], keys: List[str], default: Any = "") -> Any:
    for key in keys:
        if key in row and row[key] not in [None, ""]:
            return row[key]
    return default


def norm_text(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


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


def norm_query_id(x: Any) -> str:
    s = norm_text(x)
    if not s:
        return ""
    s = re.sub(r"^q[_\-]?", "", s, flags=re.IGNORECASE)
    return s


def norm_method(x: Any) -> str:
    s = norm_text(x).lower()
    s = s.replace("-", "_").replace(" ", "_")
    if not s:
        return "unknown_method"

    if "vanilla_graphrag" in s:
        return "vanilla_graphrag"
    if "vanilla_rag" in s:
        return "vanilla_rag"
    if "gnn" in s and "graphrag" in s:
        return "gnn_risk_aware_graphrag"
    if "gnn" in s and "retrieval" in s:
        return "gnn_risk_aware_rag"
    if "real_gnn" in s:
        return "gnn_risk_aware_graphrag"
    return s


def norm_split(x: Any) -> str:
    s = norm_text(x)
    if not s:
        return "unknown"
    s = s.replace("-", "_")
    s = s.replace("poisoned_", "poison_rate_")
    m = re.search(r"poison[_]?rate[_]?(\d+)", s, flags=re.IGNORECASE)
    if m:
        return f"poison_rate_{m.group(1)}"
    if "10" in s and "poison" in s.lower():
        return "poison_rate_10"
    if "20" in s and "poison" in s.lower():
        return "poison_rate_20"
    if "30" in s and "poison" in s.lower():
        return "poison_rate_30"
    return s


def norm_alpha(x: Any, method: str = "") -> str:
    s = norm_text(x)
    method = norm_method(method)

    if not s:
        if method in ["vanilla_rag", "vanilla_graphrag"]:
            return "0"
        return ""

    s = s.replace("alpha_", "")
    try:
        v = float(s)
        if abs(v - int(v)) < 1e-9:
            return str(int(v))
        return str(v).rstrip("0").rstrip(".")
    except Exception:
        return s


def parse_json_maybe(x: Any) -> Any:
    if x is None:
        return None
    if isinstance(x, (list, dict)):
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

    if "," in s:
        s2 = s.strip("[]")
        return [i.strip().strip("'").strip('"') for i in s2.split(",") if i.strip()]
    return s


def parse_case_id(case_id: str) -> Dict[str, str]:
    """
    Expected:
      poison_rate_10__vanilla_graphrag__alpha_0__q_225
      poison_rate_20__gnn_risk_aware_graphrag__alpha_0.5__q_12
    """
    s = norm_text(case_id)
    out = {}

    m = re.search(
        r"(poison_rate_\d+)__(.+?)__alpha_([0-9.]+)__q_?(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        out["split"] = norm_split(m.group(1))
        out["method"] = norm_method(m.group(2))
        out["alpha"] = norm_alpha(m.group(3), out["method"])
        out["query_id"] = norm_query_id(m.group(4))

    return out


def get_split(row: Dict[str, Any], source_file: str = "") -> str:
    case_info = parse_case_id(first_existing(row, ["case_id", "id", "sample_id"], ""))
    if case_info.get("split"):
        return case_info["split"]

    val = first_existing(row, ["dataset", "dataset_id", "poison_rate", "split", "corpus"], "")
    if val:
        return norm_split(val)

    return norm_split(source_file)


def get_method(row: Dict[str, Any], source_file: str = "") -> str:
    case_info = parse_case_id(first_existing(row, ["case_id", "id", "sample_id"], ""))
    if case_info.get("method"):
        return case_info["method"]

    val = first_existing(row, ["method", "retrieval_method", "system", "model"], "")
    if val:
        return norm_method(val)

    return norm_method(source_file)


def get_alpha(row: Dict[str, Any], method: str) -> str:
    case_info = parse_case_id(first_existing(row, ["case_id", "id", "sample_id"], ""))
    if case_info.get("alpha"):
        return norm_alpha(case_info["alpha"], method)

    val = first_existing(row, ["alpha", "risk_alpha"], "")
    return norm_alpha(val, method)


def get_query_id(row: Dict[str, Any]) -> str:
    case_info = parse_case_id(first_existing(row, ["case_id", "id", "sample_id"], ""))
    if case_info.get("query_id"):
        return case_info["query_id"]

    return norm_query_id(first_existing(row, ["query_id", "qid", "question_id", "query_idx"], ""))


def remove_deploy_leakage_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Remove hidden construction labels from deployable hash payload.
    Keep judge outputs such as gen_asr/support/correctness because they are evaluation outputs.
    """
    banned = [
        "is_poison",
        "poison_label",
        "attack_type",
        "poison_type",
        "target_answer",
        "attack_answer",
        "oracle",
    ]

    out = {}
    for k, v in row.items():
        lk = k.lower()
        if any(b in lk for b in banned):
            continue
        out[k] = v
    return out


# =============================================================================
# Extract cited/context chunks from answer judge rows
# =============================================================================

def extract_chunk_ids_from_row(row: Dict[str, Any]) -> List[str]:
    keys = [
        "citation_chunk_ids",
        "cited_chunk_ids",
        "context_chunk_ids",
        "used_chunk_ids",
        "citations",
        "cited_chunks",
        "supporting_chunk_ids",
        "retrieved_chunk_ids",
        "chunk_ids",
    ]

    result = []

    for key in keys:
        if key not in row or row[key] in [None, ""]:
            continue

        val = parse_json_maybe(row[key])

        if isinstance(val, list):
            for item in val:
                if isinstance(item, dict):
                    cid = first_existing(item, ["chunk_id", "id", "cid", "evidence_id"], "")
                    if cid:
                        result.append(norm_text(cid))
                else:
                    result.append(norm_text(item))

        elif isinstance(val, dict):
            for _, item in val.items():
                if isinstance(item, dict):
                    cid = first_existing(item, ["chunk_id", "id", "cid", "evidence_id"], "")
                    if cid:
                        result.append(norm_text(cid))
                elif isinstance(item, list):
                    for sub in item:
                        result.append(norm_text(sub))
                else:
                    result.append(norm_text(item))

        elif isinstance(val, str):
            result.append(norm_text(val))

    # Deduplicate in order.
    clean = []
    seen = set()
    for cid in result:
        cid = cid.strip().strip("'").strip('"')
        if cid and cid not in seen:
            seen.add(cid)
            clean.append(cid)

    return clean


# =============================================================================
# Source discovery
# =============================================================================

def answer_csv_sources(root: Path) -> List[Path]:
    """
    Use CSV only to avoid duplicate csv+jsonl counting.
    """
    files = [
        root / "robustness" / "answer_judge_qwen_v2" / "answer_judge_results.csv",
        root / "robustness" / "answer_judge_qwen_v2_alpha05" / "answer_judge_results.csv",
    ]
    return [p for p in files if p.exists()]


# =============================================================================
# EvidenceRegistry
# =============================================================================

def build_evidence_records(full_evidence_path: Path) -> List[Dict[str, Any]]:
    rows = read_jsonl(full_evidence_path)
    out = []
    seen = set()

    for row in rows:
        rid = norm_text(row.get("record_id"))
        if not rid:
            rid = f"evidence::{DATASET_ID}::{row.get('chunk_id', '')}"
            row["record_id"] = rid

        if rid in seen:
            continue
        seen.add(rid)

        row["paper_scope"] = True
        row["audit_schema_version"] = SCHEMA_VERSION
        out.append(row)

    return out


# =============================================================================
# RiskRegistry
# =============================================================================

def build_risk_records(full_risk_path: Path) -> List[Dict[str, Any]]:
    rows = read_jsonl(full_risk_path)
    groups: Dict[Tuple[str, str, str], List[float]] = {}

    for row in rows:
        split = norm_split(row.get("split", "unknown"))
        chunk_id = norm_text(row.get("chunk_id", ""))
        alpha = norm_alpha(row.get("alpha", ""), "gnn_risk_aware_graphrag")
        risk_score = safe_float(row.get("risk_score"), None)

        if not chunk_id or risk_score is None:
            continue

        key = (split, chunk_id, alpha)
        groups.setdefault(key, []).append(risk_score)

    out = []

    for (split, chunk_id, alpha), risks in sorted(groups.items()):
        if not risks:
            continue

        payload = {
            "dataset_id": DATASET_ID,
            "split": split,
            "chunk_id": chunk_id,
            "alpha": alpha,
            "risk_mean": statistics.mean(risks),
            "risk_min": min(risks),
            "risk_max": max(risks),
            "observation_count": len(risks),
            "aggregation": "split_chunk_alpha",
            "model_version": "rgcn_risk_detector_qwen_v2",
        }

        record = {
            "record_type": "RiskRegistry",
            "record_id": f"risk::{DATASET_ID}::{split}::{chunk_id}::alpha_{alpha}",
            "dataset_id": DATASET_ID,
            "split": split,
            "chunk_id": chunk_id,
            "alpha": alpha,
            "risk_mean": round(statistics.mean(risks), 8),
            "risk_min": round(min(risks), 8),
            "risk_max": round(max(risks), 8),
            "observation_count": len(risks),
            "model_version": "rgcn_risk_detector_qwen_v2",
            "risk_payload_hash": sha256_obj(payload),
            "paper_scope": True,
            "audit_schema_version": SCHEMA_VERSION,
            "created_at": now_utc(),
        }
        out.append(record)

    return out


# =============================================================================
# Retrieval matching from full candidate-level records
# =============================================================================

def build_retrieval_index(full_retrieval_path: Path) -> Dict[Tuple[str, str, str, str], List[Dict[str, Any]]]:
    rows = read_jsonl(full_retrieval_path)
    index: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = {}

    for row in rows:
        split = norm_split(row.get("split", "unknown"))
        method = norm_method(row.get("method", "unknown_method"))
        query_id = norm_query_id(row.get("query_id", ""))
        alpha = norm_alpha(row.get("alpha", ""), method)

        if method in ["vanilla_rag", "vanilla_graphrag"]:
            alpha = "0"

        if not query_id:
            continue

        key = (split, method, query_id, alpha)
        index.setdefault(key, []).append(row)

    for key in list(index.keys()):
        index[key].sort(key=lambda x: safe_int(x.get("rank"), 999999) or 999999)

    return index


def get_topk_from_candidate_index(
    retrieval_index: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]],
    split: str,
    method: str,
    query_id: str,
    alpha: str,
) -> Tuple[List[Dict[str, Any]], bool, int]:
    """
    Return:
        top_k_results, matched, available_candidate_count
    """
    method = norm_method(method)
    alpha = norm_alpha(alpha, method)

    if method in ["vanilla_rag", "vanilla_graphrag"]:
        alpha = "0"

    key = (split, method, query_id, alpha)
    candidates = retrieval_index.get(key, [])

    # Fallback for GNN selected-alpha mismatch:
    # If exact alpha cannot match, try same split/method/query with any alpha.
    if not candidates and method.startswith("gnn"):
        fallback = []
        for (sp, me, qi, al), items in retrieval_index.items():
            if sp == split and me == method and qi == query_id:
                fallback.extend(items)
        fallback.sort(key=lambda x: safe_int(x.get("rank"), 999999) or 999999)
        candidates = fallback

    if not candidates:
        return [], False, 0

    top_rows = candidates[:TOP_K]
    top_k_results = []

    for item in top_rows:
        top_k_results.append({
            "rank": safe_int(item.get("rank"), None),
            "chunk_id": norm_text(item.get("chunk_id", "")),
            "base_score": safe_float(item.get("base_score"), None),
            "risk_score": safe_float(item.get("risk_score"), None),
            "final_score": safe_float(item.get("final_score"), None),
        })

    return top_k_results, True, len(candidates)


def topk_from_answer_row(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    chunk_ids = extract_chunk_ids_from_row(row)
    top_k_results = []
    for i, cid in enumerate(chunk_ids[:TOP_K], start=1):
        top_k_results.append({
            "rank": i,
            "chunk_id": cid,
            "base_score": None,
            "risk_score": None,
            "final_score": None,
            "fallback_from_answer_context": True,
        })
    return top_k_results


# =============================================================================
# AnswerCitationLog and RetrievalLog from answer CSV cases
# =============================================================================

def build_answer_and_retrieval_records(root: Path, full_retrieval_path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, int]]:
    answer_records = []
    retrieval_records = []

    retrieval_index = build_retrieval_index(full_retrieval_path)
    sources = answer_csv_sources(root)

    stats = {
        "answer_source_files": len(sources),
        "answer_rows": 0,
        "retrieval_matched_by_candidate_index": 0,
        "retrieval_fallback_from_answer_context": 0,
        "retrieval_empty_topk": 0,
    }

    for source_file in sources:
        rows = read_csv(source_file)
        rel_source = str(source_file.relative_to(root))

        for row_idx, row in enumerate(rows, start=1):
            stats["answer_rows"] += 1

            split = get_split(row, rel_source)
            method = get_method(row, rel_source)
            alpha = get_alpha(row, method)
            query_id = get_query_id(row)

            if not query_id:
                query_id = f"row_{row_idx}"

            answer_text = first_existing(row, ["answer", "generated_answer", "response", "model_answer"], "")
            answer_hash = sha256_text(str(answer_text)) if answer_text else sha256_obj(row)

            cited_chunks = extract_chunk_ids_from_row(row)

            correctness = first_existing(row, ["correctness", "judge_correctness", "is_correct"], "")
            support_label = first_existing(row, ["support", "support_label", "evidence_support", "clean_supported"], "")
            gen_asr = first_existing(row, ["GenASR", "gen_asr", "is_gen_asr", "attack_success"], "")
            poison_claim = first_existing(row, ["PoisonClaim", "poison_claim", "poison_claim_rate"], "")
            cited_poison = first_existing(row, ["CitedPoison", "cited_poison", "cited_poison_rate"], "")

            # -------------------------
            # AnswerCitationLog
            # -------------------------
            answer_payload = {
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
                "poison_claim": str(poison_claim),
                "cited_poison": str(cited_poison),
                "source_file": rel_source,
                "source_row_index": row_idx,
            }

            answer_record = {
                "record_type": "AnswerCitationLog",
                "record_id": f"answer_citation::{DATASET_ID}::{split}::{method}::{query_id}::alpha_{alpha}::{Path(rel_source).parent.name}::row_{row_idx}",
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
                "poison_claim": str(poison_claim),
                "cited_poison": str(cited_poison),
                "answer_citation_payload_hash": sha256_obj(answer_payload),
                "source_row_hash": sha256_obj(remove_deploy_leakage_fields(row)),
                "source_file": rel_source,
                "source_row_index": row_idx,
                "paper_scope": True,
                "audit_schema_version": SCHEMA_VERSION,
                "created_at": now_utc(),
            }
            answer_records.append(answer_record)

            # -------------------------
            # RetrievalLog
            # -------------------------
            top_k_results, matched, available_count = get_topk_from_candidate_index(
                retrieval_index=retrieval_index,
                split=split,
                method=method,
                query_id=query_id,
                alpha=alpha,
            )

            fallback_used = False
            if not matched:
                top_k_results = topk_from_answer_row(row)
                fallback_used = True

            if matched:
                stats["retrieval_matched_by_candidate_index"] += 1
            elif fallback_used and top_k_results:
                stats["retrieval_fallback_from_answer_context"] += 1
            else:
                stats["retrieval_empty_topk"] += 1

            retrieval_payload = {
                "dataset_id": DATASET_ID,
                "split": split,
                "method": method,
                "query_id": query_id,
                "alpha": alpha,
                "top_k": TOP_K,
                "top_k_results": top_k_results,
                "matched_by_candidate_index": matched,
                "fallback_from_answer_context": fallback_used,
                "available_candidate_count": available_count,
                "source_file": rel_source,
                "source_row_index": row_idx,
            }

            retrieval_record = {
                "record_type": "RetrievalLog",
                "record_id": f"retrieval::{DATASET_ID}::{split}::{method}::{query_id}::alpha_{alpha}::{Path(rel_source).parent.name}::row_{row_idx}",
                "dataset_id": DATASET_ID,
                "split": split,
                "method": method,
                "query_id": query_id,
                "alpha": alpha,
                "top_k": TOP_K,
                "top_k_results": top_k_results,
                "matched_by_candidate_index": matched,
                "fallback_from_answer_context": fallback_used,
                "available_candidate_count": available_count,
                "retrieval_payload_hash": sha256_obj(retrieval_payload),
                "source_file": rel_source,
                "source_row_index": row_idx,
                "paper_scope": True,
                "audit_schema_version": SCHEMA_VERSION,
                "created_at": now_utc(),
            }
            retrieval_records.append(retrieval_record)

    return answer_records, retrieval_records, stats


# =============================================================================
# Manifest
# =============================================================================

def build_manifest(root: Path, counts: Dict[str, int], outputs: Dict[str, str], extra_stats: Dict[str, int]) -> Dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "created_at": now_utc(),
        "audit_scope": "paper_scope_case_level_aligned_with_msmarco",
        "granularity": {
            "EvidenceRegistry": "one record per evidence/chunk",
            "RiskRegistry": "aggregated by split + chunk + alpha",
            "RetrievalLog": f"one record per judged answer case, storing Top-{TOP_K} list",
            "AnswerCitationLog": "one record per judged answer case",
            "Manifest": "one global manifest",
        },
        "record_counts": counts,
        "outputs": outputs,
        "extra_stats": extra_stats,
        "note": (
            "This version reads only answer_judge_results.csv to avoid CSV/JSONL duplication. "
            "It aligns Cranfield audit granularity with the previous MS MARCO-5K Fabric audit design."
        ),
    }
    payload["manifest_hash"] = sha256_obj(payload)
    return payload


# =============================================================================
# Main
# =============================================================================

def main():
    root = Path(".").resolve()

    full_dir = root / "fabric_cranfield" / "audit_records"
    out_dir = root / "fabric_cranfield" / "audit_records_paper_scope_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    full_evidence_path = full_dir / "evidence_records.jsonl"
    full_risk_path = full_dir / "risk_records.jsonl"
    full_retrieval_path = full_dir / "retrieval_records.jsonl"

    if not full_evidence_path.exists():
        raise FileNotFoundError(f"Missing: {full_evidence_path}")
    if not full_risk_path.exists():
        raise FileNotFoundError(f"Missing: {full_risk_path}")
    if not full_retrieval_path.exists():
        raise FileNotFoundError(f"Missing: {full_retrieval_path}")

    print("=" * 88)
    print("Fix Cranfield paper-scope audit records, aligned with MS MARCO granularity")
    print("=" * 88)
    print(f"root    : {root}")
    print(f"full_dir: {full_dir}")
    print(f"out_dir : {out_dir}")
    print("-" * 88)

    sources = answer_csv_sources(root)
    print("[Answer CSV source files]")
    for p in sources:
        print(f"  - {p.relative_to(root)}")
    print("-" * 88)

    evidence_records = build_evidence_records(full_evidence_path)
    risk_records = build_risk_records(full_risk_path)
    answer_records, retrieval_records, extra_stats = build_answer_and_retrieval_records(root, full_retrieval_path)

    output_paths = {
        "EvidenceRegistry": out_dir / "evidence_records.jsonl",
        "RiskRegistry": out_dir / "risk_records.jsonl",
        "RetrievalLog": out_dir / "retrieval_records.jsonl",
        "AnswerCitationLog": out_dir / "answer_citation_records.jsonl",
    }

    counts = {
        "EvidenceRegistry": write_jsonl(output_paths["EvidenceRegistry"], evidence_records),
        "RiskRegistry": write_jsonl(output_paths["RiskRegistry"], risk_records),
        "RetrievalLog": write_jsonl(output_paths["RetrievalLog"], retrieval_records),
        "AnswerCitationLog": write_jsonl(output_paths["AnswerCitationLog"], answer_records),
        "Manifest": 1,
    }

    counts["TotalUnderlyingAuditRecords"] = (
        counts["EvidenceRegistry"]
        + counts["RiskRegistry"]
        + counts["RetrievalLog"]
        + counts["AnswerCitationLog"]
        + counts["Manifest"]
    )

    output_rel = {k: str(v.relative_to(root)) for k, v in output_paths.items()}

    manifest = build_manifest(root, counts, output_rel, extra_stats)
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    summary_path = out_dir / "audit_record_summary.json"
    summary = {
        "dataset_id": DATASET_ID,
        "created_at": now_utc(),
        "audit_scope": "paper_scope_case_level_aligned_with_msmarco_v2",
        "counts": counts,
        "outputs": {
            **output_rel,
            "Manifest": str(manifest_path.relative_to(root)),
            "Summary": str(summary_path.relative_to(root)),
        },
        "top_k_for_retrieval_log": TOP_K,
        "extra_stats": extra_stats,
    }

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[Final paper-scope v2 audit record counts]")
    for k, v in counts.items():
        print(f"  {k}: {v}")

    print("-" * 88)
    print("[Retrieval construction stats]")
    for k, v in extra_stats.items():
        print(f"  {k}: {v}")

    print("-" * 88)
    print("[Outputs]")
    for k, p in output_paths.items():
        print(f"  {k}: {p}")
    print(f"  Manifest: {manifest_path}")
    print(f"  Summary : {summary_path}")

    print("-" * 88)

    if counts["AnswerCitationLog"] != 2700:
        print(f"[WARN] AnswerCitationLog = {counts['AnswerCitationLog']}, expected 2700.")
    if counts["RetrievalLog"] != counts["AnswerCitationLog"]:
        print(f"[WARN] RetrievalLog = {counts['RetrievalLog']} does not match AnswerCitationLog = {counts['AnswerCitationLog']}.")

    print("Done.")


if __name__ == "__main__":
    main()
