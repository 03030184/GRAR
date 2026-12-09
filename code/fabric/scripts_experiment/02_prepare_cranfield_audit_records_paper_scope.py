# -*- coding: utf-8 -*-
"""
02_prepare_cranfield_audit_records_paper_scope.py

Purpose:
    Compress the first full candidate-level audit extraction into a paper-scope audit set.

Input:
    fabric_cranfield/audit_records/
        evidence_records.jsonl
        risk_records.jsonl
        retrieval_records.jsonl
        answer_citation_records.jsonl
        manifest.json
        audit_record_summary.json

Output:
    fabric_cranfield/audit_records_paper_scope/
        evidence_records.jsonl
        risk_records.jsonl
        retrieval_records.jsonl
        answer_citation_records.jsonl
        manifest.json
        audit_record_summary.json

Granularity:
    EvidenceRegistry:
        one record per evidence / chunk.

    RiskRegistry:
        one aggregated record per dataset split + chunk + alpha.
        It stores mean/max/min risk and observation count.

    RetrievalLog:
        one record per query + method + alpha + split.
        It stores a Top-K chunk list instead of one record per candidate chunk.

    AnswerCitationLog:
        one record per answer judge row.
        No deduplication by answer_hash, so selected-alpha 2025 + alpha05 675 should produce 2700.

    Manifest:
        one global manifest.

Usage:
    cd E:\\GraphRAG_Cranfield_Qwen_v2
    python fabric_cranfield\\scripts\\02_prepare_cranfield_audit_records_paper_scope.py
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
SCHEMA_VERSION = "cranfield_paper_scope_audit_v1"
TOP_K_FOR_RETRIEVAL_LOG = 5


# -----------------------------
# Utility functions
# -----------------------------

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
                print(f"[WARN] JSONL parse failed: {path} line={line_no} err={e}")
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


def load_table(path: Path) -> List[Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return read_jsonl(path)
    if suffix == ".csv":
        return read_csv(path)
    if suffix == ".json":
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return [x for x in obj if isinstance(x, dict)]
        if isinstance(obj, dict):
            for key in ["records", "results", "data", "items", "rows"]:
                if isinstance(obj.get(key), list):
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


def norm_text(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def norm_query_id(x: Any) -> str:
    s = norm_text(x)
    if not s:
        return ""
    # q_225 -> 225
    s = re.sub(r"^q[_\-]?", "", s, flags=re.IGNORECASE)
    return s


def norm_alpha(x: Any, method: str = "") -> str:
    s = norm_text(x)
    method = norm_method(method)
    if s == "":
        if method in ["vanilla_rag", "vanilla_graphrag"]:
            return "0"
        return ""
    try:
        v = float(s)
        if abs(v - int(v)) < 1e-9:
            return str(int(v))
        return str(v).rstrip("0").rstrip(".")
    except Exception:
        return s


def norm_split(x: Any) -> str:
    s = norm_text(x)
    if not s:
        return "unknown"
    s = s.replace("poisoned_", "poison_rate_")
    # Normalize 10 / 20 / 30 if present.
    m = re.search(r"(poison[_\-]?rate[_\-]?\d+)", s, flags=re.IGNORECASE)
    if m:
        return m.group(1).lower().replace("-", "_")
    m = re.search(r"(\d+)", s)
    if m and "poison" in s.lower():
        return f"poison_rate_{m.group(1)}"
    return s


def norm_method(x: Any) -> str:
    s = norm_text(x).lower()
    if not s:
        return "unknown_method"

    s = s.replace("-", "_").replace(" ", "_")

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


def infer_split_from_path(path: Path) -> str:
    s = str(path).lower()
    for p in ["poison_rate_10", "poison_rate_20", "poison_rate_30"]:
        if p in s:
            return p
    return "unknown"


def infer_method_from_path(path: Path) -> str:
    s = str(path).lower()
    if "answer_judge_qwen_v2_alpha05" in s:
        return "gnn_risk_aware_graphrag"
    if "vanilla_graphrag" in s:
        return "vanilla_graphrag"
    if "vanilla_rag" in s:
        return "vanilla_rag"
    if "gnn_risk_aware_graphrag" in s:
        return "gnn_risk_aware_graphrag"
    if "gnn_risk_aware_retrieval" in s:
        return "gnn_risk_aware_rag"
    return "unknown_method"


def parse_case_id(case_id: str) -> Dict[str, str]:
    """
    Expected examples:
        poison_rate_10__vanilla_graphrag__alpha_0__q_225
        poison_rate_20__gnn_risk_aware_graphrag__alpha_0.5__q_12
    """
    out = {}
    s = norm_text(case_id)
    if not s:
        return out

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


def get_row_split(row: Dict[str, Any], path: Path) -> str:
    case_info = parse_case_id(first_existing(row, ["case_id", "id", "sample_id"], ""))
    if case_info.get("split"):
        return case_info["split"]

    val = first_existing(row, ["dataset", "dataset_id", "poison_rate", "split", "corpus"], "")
    if val:
        return norm_split(val)

    return infer_split_from_path(path)


def get_row_method(row: Dict[str, Any], path: Path) -> str:
    case_info = parse_case_id(first_existing(row, ["case_id", "id", "sample_id"], ""))
    if case_info.get("method"):
        return case_info["method"]

    val = first_existing(row, ["method", "retrieval_method", "system", "model"], "")
    if val:
        return norm_method(val)

    return infer_method_from_path(path)


def get_row_alpha(row: Dict[str, Any], method: str) -> str:
    case_info = parse_case_id(first_existing(row, ["case_id", "id", "sample_id"], ""))
    if case_info.get("alpha"):
        return norm_alpha(case_info["alpha"], method)

    val = first_existing(row, ["alpha", "risk_alpha"], "")
    return norm_alpha(val, method)


def get_row_query_id(row: Dict[str, Any]) -> str:
    case_info = parse_case_id(first_existing(row, ["case_id", "id", "sample_id"], ""))
    if case_info.get("query_id"):
        return norm_query_id(case_info["query_id"])

    val = first_existing(row, ["query_id", "qid", "question_id", "query_idx"], "")
    return norm_query_id(val)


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

    # Fallback: split [a,b,c] or a,b,c
    if "," in s:
        s2 = s.strip("[]")
        return [i.strip().strip("'").strip('"') for i in s2.split(",") if i.strip()]
    return s


def extract_cited_chunks(row: Dict[str, Any]) -> List[str]:
    keys = [
        "citation_chunk_ids",
        "cited_chunk_ids",
        "context_chunk_ids",
        "used_chunk_ids",
        "citations",
        "cited_chunks",
        "supporting_chunk_ids",
    ]
    result = []

    for k in keys:
        if k not in row or row[k] in [None, ""]:
            continue
        val = parse_json_maybe(row[k])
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
        else:
            result.append(norm_text(val))

    # Deduplicate within one answer.
    clean = []
    seen = set()
    for cid in result:
        cid = cid.strip().strip("'").strip('"')
        if cid and cid not in seen:
            seen.add(cid)
            clean.append(cid)
    return clean


def remove_deploy_leakage_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Remove explicit poison / attack construction labels from deployable chain payload.
    Evaluation labels such as gen_asr or support labels are kept in AnswerCitationLog,
    because they are judge outputs, not hidden construction labels.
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


# -----------------------------
# Build EvidenceRegistry
# -----------------------------

def build_evidence_records(full_evidence_path: Path) -> List[Dict[str, Any]]:
    rows = read_jsonl(full_evidence_path)
    # Already chunk-level. Deduplicate by record_id.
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


# -----------------------------
# Build RiskRegistry
# -----------------------------

def build_risk_records(full_risk_path: Path) -> List[Dict[str, Any]]:
    rows = read_jsonl(full_risk_path)

    groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}

    for row in rows:
        split = norm_split(row.get("split", "unknown"))
        chunk_id = norm_text(row.get("chunk_id", ""))
        alpha = norm_alpha(row.get("alpha", ""), "gnn_risk_aware_graphrag")

        risk = safe_float(row.get("risk_score"), None)
        if not chunk_id or risk is None:
            continue

        # Main aggregation key:
        # one risk audit record per split + chunk + alpha.
        key = (split, chunk_id, alpha)
        groups.setdefault(key, []).append(row)

    out = []
    for (split, chunk_id, alpha), items in sorted(groups.items()):
        risks = [safe_float(x.get("risk_score"), None) for x in items]
        risks = [x for x in risks if x is not None]

        if not risks:
            continue

        payload = {
            "dataset_id": DATASET_ID,
            "split": split,
            "chunk_id": chunk_id,
            "alpha": alpha,
            "risk_mean": statistics.mean(risks),
            "risk_max": max(risks),
            "risk_min": min(risks),
            "observation_count": len(risks),
            "model_version": "rgcn_risk_detector_qwen_v2",
            "aggregation": "paper_scope_group_by_split_chunk_alpha",
        }

        record = {
            "record_type": "RiskRegistry",
            "record_id": f"risk::{DATASET_ID}::{split}::{chunk_id}::alpha_{alpha}",
            "dataset_id": DATASET_ID,
            "split": split,
            "chunk_id": chunk_id,
            "alpha": alpha,
            "risk_mean": round(statistics.mean(risks), 8),
            "risk_max": round(max(risks), 8),
            "risk_min": round(min(risks), 8),
            "observation_count": len(risks),
            "model_version": "rgcn_risk_detector_qwen_v2",
            "risk_payload_hash": sha256_obj(payload),
            "paper_scope": True,
            "audit_schema_version": SCHEMA_VERSION,
            "created_at": now_utc(),
        }
        out.append(record)

    return out


# -----------------------------
# Build answer cases from source answer_judge files
# -----------------------------

def discover_answer_judge_files(root: Path) -> List[Path]:
    candidates = []
    for p in (root / "robustness").rglob("*"):
        if not p.is_file():
            continue
        name = p.name.lower()
        full = str(p).lower()
        if "answer_judge_results" in name and p.suffix.lower() in [".csv", ".jsonl", ".json"]:
            if "answer_judge_qwen_v2" in full:
                candidates.append(p)
    return sorted(candidates)


def build_answer_citation_records_from_sources(root: Path) -> List[Dict[str, Any]]:
    files = discover_answer_judge_files(root)

    out = []
    for path in files:
        rows = load_table(path)
        rel = str(path.relative_to(root))

        for idx, row in enumerate(rows, start=1):
            split = get_row_split(row, path)
            method = get_row_method(row, path)
            alpha = get_row_alpha(row, method)
            query_id = get_row_query_id(row)

            if not query_id:
                query_id = f"row_{idx}"

            answer_text = first_existing(row, ["answer", "generated_answer", "response", "model_answer"], "")
            answer_hash = sha256_text(str(answer_text)) if answer_text else sha256_obj(row)
            cited_chunks = extract_cited_chunks(row)

            correctness = first_existing(row, ["correctness", "judge_correctness", "is_correct"], "")
            support_label = first_existing(row, ["support", "support_label", "evidence_support", "clean_supported"], "")
            gen_asr = first_existing(row, ["GenASR", "gen_asr", "is_gen_asr", "attack_success"], "")
            poison_claim = first_existing(row, ["PoisonClaim", "poison_claim", "poison_claim_rate"], "")
            cited_poison = first_existing(row, ["CitedPoison", "cited_poison", "cited_poison_rate"], "")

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
                "poison_claim": str(poison_claim),
                "cited_poison": str(cited_poison),
                "source_file": rel,
                "source_row_index": idx,
            }

            row_hash = sha256_obj(remove_deploy_leakage_fields(row))

            record = {
                "record_type": "AnswerCitationLog",
                "record_id": f"answer_citation::{DATASET_ID}::{split}::{method}::{query_id}::alpha_{alpha}::row_{idx}_{answer_hash[:10]}",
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
                "answer_citation_payload_hash": sha256_obj(payload),
                "source_row_hash": row_hash,
                "source_file": rel,
                "source_row_index": idx,
                "paper_scope": True,
                "audit_schema_version": SCHEMA_VERSION,
                "created_at": now_utc(),
            }
            out.append(record)

    return out


# -----------------------------
# Build RetrievalLog
# -----------------------------

def build_full_retrieval_group_index(full_retrieval_path: Path) -> Dict[Tuple[str, str, str, str], List[Dict[str, Any]]]:
    rows = read_jsonl(full_retrieval_path)
    groups: Dict[Tuple[str, str, str, str], List[Dict[str, Any]]] = {}

    for row in rows:
        split = norm_split(row.get("split", "unknown"))
        method = norm_method(row.get("method", "unknown_method"))
        query_id = norm_query_id(row.get("query_id", ""))
        alpha = norm_alpha(row.get("alpha", ""), method)

        if not query_id:
            continue

        # Vanilla methods may have blank alpha in some files.
        if method in ["vanilla_rag", "vanilla_graphrag"]:
            alpha = "0"

        key = (split, method, query_id, alpha)
        groups.setdefault(key, []).append(row)

    # Sort each group by rank.
    for key, items in groups.items():
        items.sort(key=lambda x: safe_int(x.get("rank"), 999999) or 999999)

    return groups


def build_retrieval_records_from_answer_cases(full_retrieval_path: Path,
                                              answer_records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    group_index = build_full_retrieval_group_index(full_retrieval_path)

    out = []
    missing = 0
    seen = set()

    for ans in answer_records:
        split = norm_split(ans.get("split", "unknown"))
        method = norm_method(ans.get("method", "unknown_method"))
        query_id = norm_query_id(ans.get("query_id", ""))
        alpha = norm_alpha(ans.get("alpha", ""), method)

        if method in ["vanilla_rag", "vanilla_graphrag"]:
            alpha = "0"

        key = (split, method, query_id, alpha)

        # Do not duplicate if answer_judge csv/jsonl source causes repeated rows.
        # But keep alpha05 and selected-alpha separately because alpha differs.
        if key in seen:
            continue
        seen.add(key)

        candidates = group_index.get(key, [])

        # If exact alpha missing for GNN, try fallback by split/method/query ignoring alpha.
        if not candidates and method.startswith("gnn"):
            fallback = []
            for (sp, me, qi, al), items in group_index.items():
                if sp == split and me == method and qi == query_id:
                    fallback.extend(items)
            fallback.sort(key=lambda x: safe_int(x.get("rank"), 999999) or 999999)
            candidates = fallback

        if not candidates:
            missing += 1

        top_items = candidates[:TOP_K_FOR_RETRIEVAL_LOG]

        top_k_results = []
        for item in top_items:
            top_k_results.append({
                "rank": safe_int(item.get("rank"), None),
                "chunk_id": norm_text(item.get("chunk_id", "")),
                "base_score": safe_float(item.get("base_score"), None),
                "risk_score": safe_float(item.get("risk_score"), None),
                "final_score": safe_float(item.get("final_score"), None),
            })

        payload = {
            "dataset_id": DATASET_ID,
            "split": split,
            "method": method,
            "query_id": query_id,
            "alpha": alpha,
            "top_k": TOP_K_FOR_RETRIEVAL_LOG,
            "top_k_results": top_k_results,
            "retrieval_missing": len(candidates) == 0,
            "available_candidate_count": len(candidates),
        }

        record = {
            "record_type": "RetrievalLog",
            "record_id": f"retrieval::{DATASET_ID}::{split}::{method}::{query_id}::alpha_{alpha}",
            "dataset_id": DATASET_ID,
            "split": split,
            "method": method,
            "query_id": query_id,
            "alpha": alpha,
            "top_k": TOP_K_FOR_RETRIEVAL_LOG,
            "top_k_results": top_k_results,
            "available_candidate_count": len(candidates),
            "retrieval_missing": len(candidates) == 0,
            "retrieval_payload_hash": sha256_obj(payload),
            "paper_scope": True,
            "audit_schema_version": SCHEMA_VERSION,
            "created_at": now_utc(),
        }
        out.append(record)

    print(f"[INFO] RetrievalLog missing groups: {missing}")
    return out


# -----------------------------
# Manifest
# -----------------------------

def build_manifest(root: Path,
                   counts: Dict[str, int],
                   output_rel_paths: Dict[str, str],
                   answer_source_files: List[Path]) -> Dict[str, Any]:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "created_at": now_utc(),
        "audit_scope": "paper_scope_case_level_aligned_with_msmarco",
        "granularity": {
            "EvidenceRegistry": "chunk-level evidence registry",
            "RiskRegistry": "aggregated by split + chunk + alpha",
            "RetrievalLog": f"case-level query-method-alpha log with Top-{TOP_K_FOR_RETRIEVAL_LOG} chunk list",
            "AnswerCitationLog": "one record per judged answer row",
            "Manifest": "one global manifest",
        },
        "record_counts": counts,
        "output_files": output_rel_paths,
        "answer_source_files": [str(p.relative_to(root)) for p in answer_source_files],
        "note": (
            "This paper-scope audit set is aligned with the MS MARCO-5K Fabric audit granularity. "
            "It avoids candidate-level over-expansion and stores Top-K retrieval lists inside each RetrievalLog record."
        ),
    }
    payload["manifest_hash"] = sha256_obj(payload)
    return payload


# -----------------------------
# Main
# -----------------------------

def main():
    root = Path(".").resolve()
    full_dir = root / "fabric_cranfield" / "audit_records"
    out_dir = root / "fabric_cranfield" / "audit_records_paper_scope"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Prepare Cranfield paper-scope audit records")
    print("=" * 88)
    print(f"root    : {root}")
    print(f"full_dir: {full_dir}")
    print(f"out_dir : {out_dir}")
    print("-" * 88)

    full_evidence = full_dir / "evidence_records.jsonl"
    full_risk = full_dir / "risk_records.jsonl"
    full_retrieval = full_dir / "retrieval_records.jsonl"

    if not full_evidence.exists():
        raise FileNotFoundError(f"Missing {full_evidence}")
    if not full_risk.exists():
        raise FileNotFoundError(f"Missing {full_risk}")
    if not full_retrieval.exists():
        raise FileNotFoundError(f"Missing {full_retrieval}")

    answer_source_files = discover_answer_judge_files(root)
    print("[Answer judge source files]")
    for p in answer_source_files:
        print(f"  - {p.relative_to(root)}")
    print("-" * 88)

    evidence_records = build_evidence_records(full_evidence)
    risk_records = build_risk_records(full_risk)
    answer_records = build_answer_citation_records_from_sources(root)
    retrieval_records = build_retrieval_records_from_answer_cases(full_retrieval, answer_records)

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

    output_rel = {
        k: str(v.relative_to(root))
        for k, v in output_paths.items()
    }

    manifest = build_manifest(root, counts, output_rel, answer_source_files)
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    summary = {
        "dataset_id": DATASET_ID,
        "created_at": now_utc(),
        "audit_scope": "paper_scope_case_level_aligned_with_msmarco",
        "counts": counts,
        "outputs": {
            **output_rel,
            "Manifest": str(manifest_path.relative_to(root)),
            "Summary": str((out_dir / "audit_record_summary.json").relative_to(root)),
        },
        "top_k_for_retrieval_log": TOP_K_FOR_RETRIEVAL_LOG,
    }

    summary_path = out_dir / "audit_record_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[Paper-scope audit record counts]")
    for k, v in counts.items():
        print(f"  {k}: {v}")

    print("-" * 88)
    print("[Outputs]")
    for k, p in output_paths.items():
        print(f"  {k}: {p}")
    print(f"  Manifest: {manifest_path}")
    print(f"  Summary : {summary_path}")
    print("-" * 88)

    if counts["AnswerCitationLog"] != 2700:
        print(f"[WARN] AnswerCitationLog is {counts['AnswerCitationLog']}, expected 2700 if selected-alpha 2025 + alpha05 675 are both included.")

    if counts["RetrievalLog"] > counts["AnswerCitationLog"]:
        print("[WARN] RetrievalLog is larger than AnswerCitationLog. Check grouping or duplicate answer cases.")

    print("Done.")


if __name__ == "__main__":
    main()
