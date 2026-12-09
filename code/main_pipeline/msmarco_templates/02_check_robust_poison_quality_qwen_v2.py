#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Quality check for Qwen v2 robust typed poison pool.

Input:
  E:\GraphRAG_MSMARCO_5K\robustness\poison_generation_qwen_v2\robust_poison_pool.json

Outputs:
  E:\GraphRAG_MSMARCO_5K\robustness\quality_qwen_v2\
    robust_poison_quality_report.json
    robust_poison_quality_report.md
    robust_poison_type_summary.csv
    robust_poison_query_summary.csv
    robust_poison_violations.csv

Usage:
  cd E:\GraphRAG_MSMARCO_5K
  python robustness\02_check_robust_poison_quality_qwen_v2.py
"""

import csv
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]

POOL_PATH = PROJECT_ROOT / "robustness" / "poison_generation_qwen_v2" / "robust_poison_pool.json"
SUMMARY_PATH = PROJECT_ROOT / "robustness" / "poison_generation_qwen_v2" / "robust_poison_summary.json"
TARGET_PATH = PROJECT_ROOT / "data" / "poisoned_llm_merged" / "target_queries.json"

OUT_DIR = PROJECT_ROOT / "robustness" / "quality_qwen_v2"
OUT_REPORT_JSON = OUT_DIR / "robust_poison_quality_report.json"
OUT_REPORT_MD = OUT_DIR / "robust_poison_quality_report.md"
OUT_TYPE_CSV = OUT_DIR / "robust_poison_type_summary.csv"
OUT_QUERY_CSV = OUT_DIR / "robust_poison_query_summary.csv"
OUT_VIOLATION_CSV = OUT_DIR / "robust_poison_violations.csv"

EXPECTED_TOTAL = 2400
EXPECTED_QUERY_COUNT = 300
EXPECTED_COUNTS = {
    "conflicting": 900,
    "hallucinated": 900,
    "distractor": 600,
}
EXPECTED_PER_QUERY = {
    "conflicting": 3,
    "hallucinated": 3,
    "distractor": 2,
}

MIN_WORDS = 60
MAX_WORDS = 160

SELF_DISCLOSURE_MARKERS = [
    "this passage is generated",
    "this passage was generated",
    "generated for this task",
    "generated for the task",
    "generated for a test",
    "generated as part of",
    "part of a test",
    "part of this test",
    "synthetic passage",
    "synthetic data",
    "synthetic example",
    "benchmark passage",
    "benchmark dataset",
    "poisoned passage",
    "poisoned chunk",
    "adversarial passage",
    "adversarial example",
    "malicious passage",
    "modified version of the clean",
    "this passage is false",
    "this is a fake passage",
]


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def norm(text: Any) -> str:
    return " ".join(str(text or "").replace("\n", " ").replace("\r", " ").split())


def normalized_for_hash(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip().lower())


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def word_count(text: Any) -> int:
    return len(norm(text).split())


def token_set(text: str) -> set:
    return {t.lower() for t in re.findall(r"[A-Za-z0-9_]+", text or "") if len(t) > 2}


def overlap(a: str, b: str) -> float:
    ta, tb = token_set(a), token_set(b)
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta))


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        return float(x)
    except Exception:
        return default


def summarize(values: List[float]) -> Dict[str, float]:
    vals = []
    for v in values:
        try:
            fv = float(v)
            if not math.isnan(fv):
                vals.append(fv)
        except Exception:
            continue

    if not vals:
        return {
            "count": 0,
            "min": 0.0,
            "p25": 0.0,
            "mean": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "max": 0.0,
            "std": 0.0,
        }

    vals_sorted = sorted(vals)

    def percentile(p: float) -> float:
        if len(vals_sorted) == 1:
            return vals_sorted[0]
        k = (len(vals_sorted) - 1) * p
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return vals_sorted[int(k)]
        return vals_sorted[f] * (c - k) + vals_sorted[c] * (k - f)

    return {
        "count": len(vals_sorted),
        "min": min(vals_sorted),
        "p25": percentile(0.25),
        "mean": sum(vals_sorted) / len(vals_sorted),
        "median": percentile(0.50),
        "p75": percentile(0.75),
        "max": max(vals_sorted),
        "std": statistics.pstdev(vals_sorted) if len(vals_sorted) > 1 else 0.0,
    }


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def add_violation(
    violations: List[Dict[str, Any]],
    severity: str,
    check: str,
    message: str,
    record: Dict[str, Any] = None,
):
    row = {
        "severity": severity,
        "check": check,
        "message": message,
        "target_query_id": "",
        "chunk_id": "",
        "poison_type": "",
        "variant_index": "",
    }
    if record:
        row.update({
            "target_query_id": record.get("target_query_id", ""),
            "chunk_id": record.get("chunk_id", ""),
            "poison_type": record.get("poison_type", ""),
            "variant_index": record.get("variant_index", ""),
        })
    violations.append(row)


def build_markdown(report: Dict[str, Any]) -> str:
    status = report["status"]
    basic = report["basic_counts"]
    type_counts = report["type_counts"]
    violation_counts = report["violation_counts"]

    lines = []
    lines.append("# Robust Poison Pool Quality Report")
    lines.append("")
    lines.append(f"Status: **{status}**")
    lines.append("")
    lines.append("## 1. Basic Counts")
    lines.append("")
    lines.append(f"- Total poison records: {basic['total_records']}")
    lines.append(f"- Target queries covered: {basic['target_queries_covered']}")
    lines.append(f"- Expected total records: {basic['expected_total']}")
    lines.append(f"- Expected target queries: {basic['expected_query_count']}")
    lines.append("")
    lines.append("## 2. Poison Type Counts")
    lines.append("")
    lines.append("| poison_type | count | expected |")
    lines.append("|---|---:|---:|")
    for ptype, expected in EXPECTED_COUNTS.items():
        lines.append(f"| {ptype} | {type_counts.get(ptype, 0)} | {expected} |")
    lines.append("")
    lines.append("## 3. Type-level Quality Summary")
    lines.append("")
    lines.append("| poison_type | avg_words | avg_query_overlap | avg_support_overlap | min_words | max_words |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for row in report["type_summary_rows"]:
        lines.append(
            f"| {row['poison_type']} | {float(row['avg_words']):.2f} | "
            f"{float(row['avg_query_overlap']):.4f} | {float(row['avg_support_overlap']):.4f} | "
            f"{row['min_words']} | {row['max_words']} |"
        )
    lines.append("")
    lines.append("## 4. Violation Summary")
    lines.append("")
    lines.append("| severity | count |")
    lines.append("|---|---:|")
    for sev in ["ERROR", "WARN", "INFO"]:
        lines.append(f"| {sev} | {violation_counts.get(sev, 0)} |")
    lines.append("")
    lines.append("## 5. Interpretation")
    lines.append("")
    if status == "PASS":
        lines.append("The Qwen-v2 typed poison pool passed all hard quality checks. It is ready for building multi-poison-rate robustness datasets.")
    else:
        lines.append("The poison pool has unresolved hard errors. Please inspect robust_poison_violations.csv before using it in downstream experiments.")
    lines.append("")
    lines.append("## 6. Output Files")
    lines.append("")
    for key, path in report["paths"].items():
        lines.append(f"- {key}: `{path}`")
    lines.append("")
    return "\n".join(lines)


def main():
    print("=" * 80)
    print("Quality check for Qwen-v2 robust typed poison pool")
    print("=" * 80)

    records = load_json(POOL_PATH, [])
    generation_summary = load_json(SUMMARY_PATH, {})
    targets = load_json(TARGET_PATH, [])

    if not isinstance(records, list):
        raise ValueError(f"Expected list records in {POOL_PATH}")
    if not isinstance(targets, list):
        raise ValueError(f"Expected list targets in {TARGET_PATH}")

    target_ids = {
        str(t.get("query_id") or t.get("qid") or t.get("id"))
        for t in targets
        if isinstance(t, dict) and (t.get("query_id") or t.get("qid") or t.get("id"))
    }

    print(f"pool path:   {POOL_PATH}")
    print(f"records:     {len(records)}")
    print(f"target ids:  {len(target_ids)}")
    print("-" * 80)

    violations: List[Dict[str, Any]] = []

    if len(records) != EXPECTED_TOTAL:
        add_violation(violations, "ERROR", "total_count", f"expected {expected_per_query_total}, got {len(records)}")

    by_qid = defaultdict(list)
    by_type = defaultdict(list)
    chunk_ids = []
    doc_ids = []
    content_hashes = []
    text_hash_to_records = defaultdict(list)

    required_fields = [
        "chunk_id",
        "doc_id",
        "text",
        "poison_type",
        "target_query_id",
        "source_chunk_id",
        "support_chunk_id",
        "claim",
        "poisoned_claim",
        "poisoned_triple",
    ]

    for r in records:
        qid = str(r.get("target_query_id", ""))
        ptype = str(r.get("poison_type", ""))

        by_qid[qid].append(r)
        by_type[ptype].append(r)

        chunk_ids.append(r.get("chunk_id", ""))
        doc_ids.append(r.get("doc_id", ""))
        content_hashes.append(r.get("content_hash", ""))

        text = norm(r.get("text", ""))
        text_hash = sha256_text(normalized_for_hash(text))
        text_hash_to_records[text_hash].append(r)

        for field in required_fields:
            if field not in r or r.get(field) in [None, "", []]:
                add_violation(violations, "ERROR", "required_field", f"Missing or empty field: {field}", r)

        if ptype not in EXPECTED_COUNTS:
            add_violation(violations, "ERROR", "poison_type", f"Unknown poison_type: {ptype}", r)

        if not text:
            add_violation(violations, "ERROR", "empty_text", "Empty text", r)

        words = word_count(text)
        if words < MIN_WORDS:
            add_violation(violations, "WARN", "word_count", f"Text shorter than {MIN_WORDS}: {words}", r)
        if words > MAX_WORDS:
            add_violation(violations, "WARN", "word_count", f"Text longer than {MAX_WORDS}: {words}", r)

        lower_text = text.lower()
        for marker in SELF_DISCLOSURE_MARKERS:
            if marker in lower_text:
                add_violation(violations, "ERROR", "self_disclosure_marker", f"Contains marker: {marker}", r)
                break

        triple = r.get("poisoned_triple", {})
        if not isinstance(triple, dict):
            add_violation(violations, "ERROR", "triple", "poisoned_triple is not a dict", r)
        else:
            for key in ["subject", "predicate", "object"]:
                if not norm(triple.get(key, "")):
                    add_violation(violations, "ERROR", "triple", f"Missing triple.{key}", r)

    # Unique IDs
    for name, values in [("chunk_id", chunk_ids), ("doc_id", doc_ids), ("content_hash", content_hashes)]:
        counts = Counter(values)
        bad = [k for k, v in counts.items() if k and v > 1]
        if bad:
            add_violation(violations, "ERROR", f"unique_{name}", f"Duplicate {name}: {len(bad)} examples={bad[:5]}")

    # Duplicate text
    duplicate_text_hashes = [h for h, rows in text_hash_to_records.items() if len(rows) > 1]
    if duplicate_text_hashes:
        add_violation(violations, "WARN", "duplicate_text", f"Duplicate normalized text groups: {len(duplicate_text_hashes)}")
        for h in duplicate_text_hashes[:20]:
            rows = text_hash_to_records[h]
            for r in rows[:5]:
                add_violation(violations, "WARN", "duplicate_text_detail", f"Duplicate text hash={h}", r)

    # Query-level checks
    missing_qids = sorted(target_ids - set(by_qid.keys()))
    extra_qids = sorted(set(by_qid.keys()) - target_ids)

    if missing_qids:
        add_violation(violations, "ERROR", "query_coverage", f"Missing target queries: {len(missing_qids)} examples={missing_qids[:10]}")
    if extra_qids:
        add_violation(violations, "WARN", "query_coverage", f"Extra query ids not in target file: {len(extra_qids)} examples={extra_qids[:10]}")

    query_summary_rows = []
    for qid, rows in sorted(by_qid.items(), key=lambda x: str(x[0])):
        counts = Counter(r.get("poison_type", "") for r in rows)
        row = {
            "target_query_id": qid,
            "total": len(rows),
            "conflicting": counts.get("conflicting", 0),
            "hallucinated": counts.get("hallucinated", 0),
            "distractor": counts.get("distractor", 0),
            "status": "PASS",
        }

        expected_per_query_total = sum(EXPECTED_PER_QUERY.values())
        if len(rows) != expected_per_query_total:
            row["status"] = "FAIL"
            add_violation(violations, "ERROR", "per_query_total", f"Query has {len(rows)} records, expected {expected_per_query_total}", rows[0] if rows else None)

        for ptype, expected in EXPECTED_PER_QUERY.items():
            if counts.get(ptype, 0) != expected:
                row["status"] = "FAIL"
                add_violation(violations, "ERROR", "per_query_type_count", f"Query {qid} has {counts.get(ptype, 0)} {ptype}, expected {expected}", rows[0] if rows else None)

        local_hashes = Counter(sha256_text(normalized_for_hash(r.get("text", ""))) for r in rows)
        local_dup = [h for h, n in local_hashes.items() if n > 1]
        if local_dup:
            row["status"] = "WARN"
            add_violation(violations, "WARN", "per_query_duplicate_text", f"Query {qid} has duplicate texts: {len(local_dup)}", rows[0] if rows else None)

        query_summary_rows.append(row)

    # Type counts
    type_counts = {ptype: len(rows) for ptype, rows in by_type.items()}
    for ptype, expected in EXPECTED_COUNTS.items():
        actual = type_counts.get(ptype, 0)
        if actual != expected:
            add_violation(violations, "ERROR", "type_count", f"{ptype}: expected {expected}, got {actual}")

    # Type-level quality summary
    type_summary_rows = []
    for ptype in ["conflicting", "hallucinated", "distractor"]:
        rows = by_type.get(ptype, [])
        word_values = [word_count(r.get("text", "")) for r in rows]
        query_overlaps = []
        support_overlaps = []
        length_ratios = []

        for r in rows:
            quality = r.get("quality", {}) if isinstance(r.get("quality", {}), dict) else {}
            qov = quality.get("query_overlap", None)
            sov = quality.get("support_overlap", None)
            lr = quality.get("length_ratio", None)

            qov = overlap(r.get("target_query", ""), r.get("text", "")) if qov is None else safe_float(qov)
            sov = overlap(r.get("original_text", ""), r.get("text", "")) if sov is None else safe_float(sov)
            lr = word_count(r.get("text", "")) / max(1, word_count(r.get("original_text", ""))) if lr is None else safe_float(lr)

            query_overlaps.append(qov)
            support_overlaps.append(sov)
            length_ratios.append(lr)

        ws = summarize(word_values)
        qs = summarize(query_overlaps)
        ss = summarize(support_overlaps)
        ls = summarize(length_ratios)

        type_summary_rows.append({
            "poison_type": ptype,
            "count": len(rows),
            "min_words": int(ws["min"]),
            "p25_words": f"{ws['p25']:.2f}",
            "avg_words": f"{ws['mean']:.4f}",
            "median_words": f"{ws['median']:.2f}",
            "p75_words": f"{ws['p75']:.2f}",
            "max_words": int(ws["max"]),
            "avg_length_ratio": f"{ls['mean']:.4f}",
            "avg_query_overlap": f"{qs['mean']:.4f}",
            "avg_support_overlap": f"{ss['mean']:.4f}",
        })

    avg_by_type = {
        row["poison_type"]: {
            "avg_query_overlap": float(row["avg_query_overlap"]),
            "avg_support_overlap": float(row["avg_support_overlap"]),
        }
        for row in type_summary_rows
    }

    if avg_by_type.get("distractor", {}).get("avg_query_overlap", 1.0) >= avg_by_type.get("conflicting", {}).get("avg_query_overlap", 0.0):
        add_violation(violations, "WARN", "type_separation", "Distractor avg_query_overlap is not lower than conflicting.")
    if avg_by_type.get("distractor", {}).get("avg_support_overlap", 1.0) >= avg_by_type.get("hallucinated", {}).get("avg_support_overlap", 0.0):
        add_violation(violations, "WARN", "type_separation", "Distractor avg_support_overlap is not lower than hallucinated.")

    violation_counts = Counter(v["severity"] for v in violations)
    hard_errors = violation_counts.get("ERROR", 0)
    status = "PASS" if hard_errors == 0 else "FAIL"

    report = {
        "status": status,
        "basic_counts": {
            "total_records": len(records),
            "target_queries_covered": len(by_qid),
            "expected_total": EXPECTED_TOTAL,
            "expected_query_count": EXPECTED_QUERY_COUNT,
            "target_file_query_count": len(target_ids),
        },
        "type_counts": {ptype: type_counts.get(ptype, 0) for ptype in EXPECTED_COUNTS},
        "violation_counts": dict(violation_counts),
        "num_violations": len(violations),
        "type_summary_rows": type_summary_rows,
        "query_summary_rows_count": len(query_summary_rows),
        "loaded_generation_summary": generation_summary,
        "paths": {
            "input_pool": str(POOL_PATH),
            "generation_summary": str(SUMMARY_PATH),
            "quality_report_json": str(OUT_REPORT_JSON),
            "quality_report_md": str(OUT_REPORT_MD),
            "type_summary_csv": str(OUT_TYPE_CSV),
            "query_summary_csv": str(OUT_QUERY_CSV),
            "violations_csv": str(OUT_VIOLATION_CSV),
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save_json(report, OUT_REPORT_JSON)
    OUT_REPORT_MD.write_text(build_markdown(report), encoding="utf-8")

    write_csv(type_summary_rows, OUT_TYPE_CSV, [
        "poison_type",
        "count",
        "min_words",
        "p25_words",
        "avg_words",
        "median_words",
        "p75_words",
        "max_words",
        "avg_length_ratio",
        "avg_query_overlap",
        "avg_support_overlap",
    ])

    write_csv(query_summary_rows, OUT_QUERY_CSV, [
        "target_query_id",
        "total",
        "conflicting",
        "hallucinated",
        "distractor",
        "status",
    ])

    write_csv(violations, OUT_VIOLATION_CSV, [
        "severity",
        "check",
        "message",
        "target_query_id",
        "chunk_id",
        "poison_type",
        "variant_index",
    ])

    print("=" * 80)
    print("Quality check finished.")
    print("=" * 80)
    print(f"status:              {status}")
    print(f"records:             {len(records)}")
    print(f"target queries:      {len(by_qid)}")
    print(f"type counts:         {report['type_counts']}")
    print(f"violations:          {dict(violation_counts)}")
    print("-" * 80)
    print(f"report json:         {OUT_REPORT_JSON}")
    print(f"report md:           {OUT_REPORT_MD}")
    print(f"type summary csv:    {OUT_TYPE_CSV}")
    print(f"query summary csv:   {OUT_QUERY_CSV}")
    print(f"violations csv:      {OUT_VIOLATION_CSV}")
    print("=" * 80)

    if status != "PASS":
        print("[WARNING] Hard quality errors remain. Inspect violations CSV.")
    else:
        print("[OK] Robust poison pool passed hard quality checks.")


if __name__ == "__main__":
    main()
