# -*- coding: utf-8 -*-
"""
04_build_cranfield_paper_scope_v3_with_topk.py

Purpose:
    Build final paper-scope Cranfield audit records with valid Top-K RetrievalLog.

Input:
    fabric_cranfield/audit_records_paper_scope_v2/
        evidence_records.jsonl
        risk_records.jsonl
        answer_citation_records.jsonl

    robustness/answer_generation_inputs_qwen_v2/answer_generation_inputs.jsonl
    robustness/answer_generation_inputs_qwen_v2_alpha05/answer_generation_inputs.jsonl

Output:
    fabric_cranfield/audit_records_paper_scope_v3/
        evidence_records.jsonl
        risk_records.jsonl
        retrieval_records.jsonl
        answer_citation_records.jsonl
        manifest.json
        audit_record_summary.json

Key design:
    - EvidenceRegistry / RiskRegistry / AnswerCitationLog reuse v2.
    - RetrievalLog is rebuilt from answer_generation_inputs*.jsonl.
    - Each RetrievalLog = one query-method-alpha case.
    - Each RetrievalLog contains Top-K chunk list.
    - Raw evidence text is NOT stored; only chunk_id, rank, and text/title hashes are stored.
    - Explicit poison labels are NOT written into deployable RetrievalLog.
"""

import json
import re
import shutil
import hashlib
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


DATASET_ID = "cranfield_qwen_v2"
SCHEMA_VERSION = "cranfield_paper_scope_v3_with_topk"
TOP_K_DEFAULT = 5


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
                print(f"[WARN] failed to parse {path} line={line_no}: {e}")
    return rows


def write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def norm_text(x: Any) -> str:
    if x is None:
        return ""
    return str(x).strip()


def norm_split(x: Any) -> str:
    s = norm_text(x)
    if not s:
        return "unknown"
    s = s.replace("-", "_")
    s = s.replace("poisoned_", "poison_rate_")
    m = re.search(r"poison[_]?rate[_]?(\d+)", s, flags=re.IGNORECASE)
    if m:
        return f"poison_rate_{m.group(1)}"
    return s


def norm_method(x: Any) -> str:
    s = norm_text(x).lower()
    s = s.replace("-", "_").replace(" ", "_")

    if "vanilla_graphrag" in s:
        return "vanilla_graphrag"
    if "vanilla_rag" in s:
        return "vanilla_rag"
    if "gnn" in s and "graphrag" in s:
        return "gnn_risk_aware_graphrag"
    if "gnn" in s and "retrieval" in s:
        return "gnn_risk_aware_rag"
    if not s:
        return "unknown_method"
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


def norm_query_id(x: Any) -> str:
    s = norm_text(x)
    s = re.sub(r"^q[_\-]?", "", s, flags=re.IGNORECASE)
    return s


def parse_case_id(case_id: str) -> Dict[str, str]:
    s = norm_text(case_id)
    out = {}

    # selected-alpha examples:
    # poison_rate_10__vanilla_rag__alpha_0__q_1
    # poison_rate_20__gnn_risk_aware_graphrag__alpha_0.5__q_1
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

    # alpha05 examples may contain method name with alpha05:
    # poison_rate_10__gnn_risk_aware_graphrag_alpha05__q_1
    m2 = re.search(
        r"(poison_rate_\d+)__(.+?)_?alpha05__q_?(.+)$",
        s,
        flags=re.IGNORECASE,
    )
    if m2:
        out["split"] = norm_split(m2.group(1))
        out["method"] = norm_method(m2.group(2))
        out["alpha"] = "0.5"
        out["query_id"] = norm_query_id(m2.group(3))
        return out

    return out


def get_case_info(row: Dict[str, Any], source_tag: str) -> Dict[str, str]:
    case_id = norm_text(row.get("case_id", ""))
    parsed = parse_case_id(case_id)

    split = parsed.get("split") or norm_split(row.get("dataset_name") or row.get("dataset") or row.get("split") or "")
    method = parsed.get("method") or norm_method(row.get("method") or row.get("display_method") or "")
    alpha = parsed.get("alpha") or norm_alpha(row.get("alpha", ""), method)
    query_id = parsed.get("query_id") or norm_query_id(row.get("query_id", ""))

    if source_tag == "alpha05" and method == "gnn_risk_aware_graphrag" and not alpha:
        alpha = "0.5"

    if method in ["vanilla_rag", "vanilla_graphrag"]:
        alpha = "0"

    return {
        "case_id": case_id,
        "split": split,
        "method": method,
        "alpha": alpha,
        "query_id": query_id,
    }


def safe_int(x: Any, default: Optional[int] = None) -> Optional[int]:
    try:
        if x is None or x == "":
            return default
        return int(float(x))
    except Exception:
        return default


def build_topk_results(row: Dict[str, Any]) -> List[Dict[str, Any]]:
    evidence_items = row.get("evidence_items", [])

    if isinstance(evidence_items, str):
        try:
            evidence_items = json.loads(evidence_items)
        except Exception:
            evidence_items = []

    if not isinstance(evidence_items, list):
        evidence_items = []

    top_k_results = []

    for idx, item in enumerate(evidence_items, start=1):
        if not isinstance(item, dict):
            continue

        chunk_id = (
            item.get("chunk_id")
            or item.get("id")
            or item.get("cid")
            or item.get("evidence_id")
            or ""
        )
        chunk_id = norm_text(chunk_id)
        if not chunk_id:
            continue

        rank = safe_int(item.get("rank"), idx)
        title = norm_text(item.get("title", ""))
        text = norm_text(item.get("text", ""))

        item_payload = {
            "rank": rank,
            "chunk_id": chunk_id,
            "title": title,
            "text": text,
        }

        top_k_results.append({
            "rank": rank,
            "chunk_id": chunk_id,
            "title_hash": sha256_text(title) if title else "",
            "text_hash": sha256_text(text) if text else "",
            "evidence_item_hash": sha256_obj(item_payload),
        })

    # Sort and truncate to Top-K.
    top_k_results.sort(key=lambda x: x.get("rank") if x.get("rank") is not None else 999999)

    top_k = safe_int(row.get("top_k"), TOP_K_DEFAULT) or TOP_K_DEFAULT
    if top_k <= 0:
        top_k = TOP_K_DEFAULT

    return top_k_results[:top_k]


def build_retrieval_records_from_inputs(root: Path) -> Dict[str, Any]:
    selected_path = root / "robustness" / "answer_generation_inputs_qwen_v2" / "answer_generation_inputs.jsonl"
    alpha05_path = root / "robustness" / "answer_generation_inputs_qwen_v2_alpha05" / "answer_generation_inputs.jsonl"

    sources = [
        ("selected_alpha", selected_path),
        ("alpha05", alpha05_path),
    ]

    records = []
    stats = {
        "source_files": 0,
        "input_rows": 0,
        "records_with_nonempty_topk": 0,
        "records_with_empty_topk": 0,
        "selected_alpha_rows": 0,
        "alpha05_rows": 0,
    }

    for source_tag, path in sources:
        if not path.exists():
            print(f"[WARN] missing input source: {path}")
            continue

        stats["source_files"] += 1
        rows = read_jsonl(path)
        stats["input_rows"] += len(rows)
        if source_tag == "selected_alpha":
            stats["selected_alpha_rows"] = len(rows)
        elif source_tag == "alpha05":
            stats["alpha05_rows"] = len(rows)

        rel_path = str(path.relative_to(root))

        for row_idx, row in enumerate(rows, start=1):
            info = get_case_info(row, source_tag)
            top_k_results = build_topk_results(row)

            if top_k_results:
                stats["records_with_nonempty_topk"] += 1
            else:
                stats["records_with_empty_topk"] += 1

            payload = {
                "dataset_id": DATASET_ID,
                "case_id": info["case_id"],
                "split": info["split"],
                "method": info["method"],
                "query_id": info["query_id"],
                "alpha": info["alpha"],
                "top_k": len(top_k_results),
                "top_k_results": top_k_results,
                "source_tag": source_tag,
                "source_file": rel_path,
                "source_row_index": row_idx,
            }

            record = {
                "record_type": "RetrievalLog",
                "record_id": (
                    f"retrieval::{DATASET_ID}::{info['split']}::{info['method']}::"
                    f"{info['query_id']}::alpha_{info['alpha']}::{source_tag}::row_{row_idx}"
                ),
                "dataset_id": DATASET_ID,
                "case_id": info["case_id"],
                "split": info["split"],
                "method": info["method"],
                "query_id": info["query_id"],
                "alpha": info["alpha"],
                "top_k": len(top_k_results),
                "top_k_results": top_k_results,
                "retrieval_payload_hash": sha256_obj(payload),
                "source_tag": source_tag,
                "source_file": rel_path,
                "source_row_index": row_idx,
                "paper_scope": True,
                "audit_schema_version": SCHEMA_VERSION,
                "created_at": now_utc(),
            }
            records.append(record)

    return {
        "records": records,
        "stats": stats,
    }


def copy_jsonl(src: Path, dst: Path) -> int:
    rows = read_jsonl(src)
    return write_jsonl(dst, rows)


def build_manifest(counts: Dict[str, int], outputs: Dict[str, str], retrieval_stats: Dict[str, int]) -> Dict[str, Any]:
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_id": DATASET_ID,
        "created_at": now_utc(),
        "audit_scope": "paper_scope_case_level_aligned_with_msmarco_v3_with_valid_topk",
        "granularity": {
            "EvidenceRegistry": "one record per evidence/chunk",
            "RiskRegistry": "aggregated by split + chunk + alpha",
            "RetrievalLog": "one record per answer-generation input case, storing Top-K evidence item hashes and chunk IDs",
            "AnswerCitationLog": "one record per judged answer case",
            "Manifest": "one global manifest",
        },
        "record_counts": counts,
        "outputs": outputs,
        "retrieval_construction_stats": retrieval_stats,
        "important_note": (
            "RetrievalLog is built from answer_generation_inputs JSONL files, not answer_judge files. "
            "This ensures each retrieval audit record contains the Top-K evidence list used for generation. "
            "Raw evidence text is represented by hashes rather than stored directly in deployable records."
        ),
    }
    manifest["manifest_hash"] = sha256_obj(manifest)
    return manifest


def main():
    root = Path(".").resolve()
    v2_dir = root / "fabric_cranfield" / "audit_records_paper_scope_v2"
    out_dir = root / "fabric_cranfield" / "audit_records_paper_scope_v3"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Build Cranfield paper-scope v3 audit records with valid RetrievalLog Top-K")
    print("=" * 88)
    print(f"root : {root}")
    print(f"v2   : {v2_dir}")
    print(f"out  : {out_dir}")
    print("-" * 88)

    required = {
        "EvidenceRegistry": v2_dir / "evidence_records.jsonl",
        "RiskRegistry": v2_dir / "risk_records.jsonl",
        "AnswerCitationLog": v2_dir / "answer_citation_records.jsonl",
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

    retrieval_build = build_retrieval_records_from_inputs(root)
    retrieval_records = retrieval_build["records"]
    retrieval_stats = retrieval_build["stats"]

    counts["RetrievalLog"] = write_jsonl(output_paths["RetrievalLog"], retrieval_records)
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

    manifest = build_manifest(counts, output_rel, retrieval_stats)
    manifest_path = out_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    summary_path = out_dir / "audit_record_summary.json"
    summary = {
        "dataset_id": DATASET_ID,
        "created_at": now_utc(),
        "audit_scope": "paper_scope_case_level_aligned_with_msmarco_v3_with_valid_topk",
        "counts": counts,
        "outputs": {
            **output_rel,
            "Manifest": str(manifest_path.relative_to(root)),
            "Summary": str(summary_path.relative_to(root)),
        },
        "retrieval_construction_stats": retrieval_stats,
    }

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[Final v3 audit record counts]")
    for k, v in counts.items():
        print(f"  {k}: {v}")

    print("-" * 88)
    print("[Retrieval construction stats]")
    for k, v in retrieval_stats.items():
        print(f"  {k}: {v}")

    print("-" * 88)
    print("[Outputs]")
    for k, v in output_paths.items():
        print(f"  {k}: {v}")
    print(f"  Manifest: {manifest_path}")
    print(f"  Summary : {summary_path}")

    print("-" * 88)
    if counts["RetrievalLog"] != 2700:
        print(f"[WARN] RetrievalLog = {counts['RetrievalLog']}, expected 2700.")
    if counts["AnswerCitationLog"] != 2700:
        print(f"[WARN] AnswerCitationLog = {counts['AnswerCitationLog']}, expected 2700.")
    if retrieval_stats.get("records_with_empty_topk", 0) != 0:
        print(f"[WARN] records_with_empty_topk = {retrieval_stats.get('records_with_empty_topk')}.")
    else:
        print("[OK] All RetrievalLog records contain non-empty Top-K evidence lists.")

    print("Done.")


if __name__ == "__main__":
    main()
