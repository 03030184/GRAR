#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04_sanity_check_poison_rate_datasets_qwen_v2.py

Sanity check for Cranfield Qwen-v2 multi-poison-rate datasets.

This script checks:
  1. poison_rate_10 / 20 / 30 directories exist.
  2. clean_chunks + robust_poison_chunks == all_chunks.
  3. Effective poison rate matches dataset_summary.json.
  4. Clean chunks are not marked poisoned.
  5. Poison chunks are marked poisoned.
  6. Poison type counts match dataset_summary.json.
  7. Clean and poison chunk_id sets do not overlap.
  8. Poison metadata covers all selected poison chunks.
  9. Queries / qrels files are available for downstream retrieval evaluation.

Usage:
  cd E:\GraphRAG_Cranfield_Qwen_v2
  python robustness\04_sanity_check_poison_rate_datasets_qwen_v2.py

Outputs:
  robustness\datasets_qwen_v2\sanity_check_report.json
  robustness\datasets_qwen_v2\sanity_check_report.csv
  robustness\datasets_qwen_v2\sanity_check_report.md
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"

DATASETS: List[Tuple[str, float]] = [
    ("poison_rate_10", 0.10),
    ("poison_rate_20", 0.20),
    ("poison_rate_30", 0.30),
]

TYPE_ORDER = ["conflicting", "hallucinated", "distractor"]

REPORT_JSON = OUT_ROOT / "sanity_check_report.json"
REPORT_CSV = OUT_ROOT / "sanity_check_report.csv"
REPORT_MD = OUT_ROOT / "sanity_check_report.md"


# --------------------------------------------------------------------------------------
# IO
# --------------------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def to_csv_cell(v: Any) -> Any:
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False)
    return v


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: to_csv_cell(row.get(k, "")) for k in fieldnames})


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------

def norm_text(x: Any) -> str:
    return " ".join(str(x or "").replace("\r", " ").replace("\n", " ").split()).strip()


def get_first(row: Dict[str, Any], keys: Iterable[str], default: Any = "") -> Any:
    for k in keys:
        if k in row and row.get(k) not in (None, ""):
            return row.get(k)
    return default


def get_chunk_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["chunk_id", "poison_chunk_id", "poison_id", "id"], "")).strip()


def normalize_poison_type(x: Any) -> str:
    t = norm_text(x).lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "conflict": "conflicting",
        "conflicting_claim": "conflicting",
        "llm_conflicting_claim": "conflicting",
        "hallucination": "hallucinated",
        "hallucinated_claim": "hallucinated",
        "distracting": "distractor",
        "distractor_claim": "distractor",
    }
    return aliases.get(t, t)


def is_poison(row: Dict[str, Any]) -> bool:
    if bool(row.get("is_poisoned", False)):
        return True
    if str(row.get("label", "")).strip() == "1":
        return True
    source = str(row.get("source", "")).lower()
    if "poison" in source:
        return True
    cid = get_chunk_id(row).lower()
    return "poison" in cid or cid.startswith("cran_qwen_pc_") or cid.startswith("robust_")


def poison_needed(num_clean: int, rate: float) -> int:
    return int(math.ceil(num_clean * rate / (1.0 - rate)))


def almost_equal(a: float, b: float, eps: float = 1e-9) -> bool:
    return abs(float(a) - float(b)) <= eps


def dataset_paths(dataset_name: str) -> Dict[str, Path]:
    d = OUT_ROOT / dataset_name
    return {
        "dir": d,
        "clean_chunks": d / "clean_chunks.json",
        "robust_poison_chunks": d / "robust_poison_chunks.json",
        "poison_chunks_alias": d / "poison_chunks.json",
        "all_chunks": d / "all_chunks.json",
        "poison_metadata": d / "poison_metadata.json",
        "poison_metadata_csv": d / "poison_metadata.csv",
        "dataset_summary": d / "dataset_summary.json",
        "queries": d / "queries.json",
        "cranfield_queries": d / "cranfield_queries.json",
        "cranfield_qrels": d / "cranfield_qrels.json",
        "cranfield_qrels_grouped": d / "cranfield_qrels_grouped.json",
    }


# --------------------------------------------------------------------------------------
# Checks
# --------------------------------------------------------------------------------------

def add_issue(issues: List[str], msg: str) -> None:
    issues.append(msg)


def check_dataset(dataset_name: str, target_rate: float, strict_queries: bool = False) -> Dict[str, Any]:
    paths = dataset_paths(dataset_name)
    errors: List[str] = []
    warnings: List[str] = []

    # Directory and required file existence.
    if not paths["dir"].exists():
        return {
            "dataset_name": dataset_name,
            "target_poison_rate": target_rate,
            "status": "FAIL",
            "errors": [f"missing dataset directory: {paths['dir']}"],
            "warnings": [],
        }

    required = ["clean_chunks", "robust_poison_chunks", "all_chunks", "poison_metadata", "dataset_summary"]
    for key in required:
        if not paths[key].exists():
            add_issue(errors, f"missing required file: {paths[key]}")

    if errors:
        return {
            "dataset_name": dataset_name,
            "target_poison_rate": target_rate,
            "status": "FAIL",
            "errors": errors,
            "warnings": warnings,
        }

    clean_chunks = read_json(paths["clean_chunks"], [])
    poison_chunks = read_json(paths["robust_poison_chunks"], [])
    all_chunks = read_json(paths["all_chunks"], [])
    metadata = read_json(paths["poison_metadata"], [])
    summary = read_json(paths["dataset_summary"], {})

    for name, rows in [
        ("clean_chunks", clean_chunks),
        ("robust_poison_chunks", poison_chunks),
        ("all_chunks", all_chunks),
        ("poison_metadata", metadata),
    ]:
        if not isinstance(rows, list):
            add_issue(errors, f"{name} should be list, got {type(rows)}")
    if not isinstance(summary, dict):
        add_issue(errors, f"dataset_summary should be dict, got {type(summary)}")

    if errors:
        return {
            "dataset_name": dataset_name,
            "target_poison_rate": target_rate,
            "status": "FAIL",
            "errors": errors,
            "warnings": warnings,
        }

    num_clean = len(clean_chunks)
    num_poison = len(poison_chunks)
    num_all = len(all_chunks)
    effective_rate = num_poison / max(1, num_all)
    expected_poison = poison_needed(num_clean, target_rate)

    # Count consistency.
    if num_all != num_clean + num_poison:
        add_issue(errors, f"all_chunks count mismatch: {num_all} != {num_clean}+{num_poison}")
    if int(summary.get("num_clean_chunks", -1)) != num_clean:
        add_issue(errors, f"summary num_clean_chunks mismatch: {summary.get('num_clean_chunks')} != {num_clean}")
    if int(summary.get("num_poison_chunks", -1)) != num_poison:
        add_issue(errors, f"summary num_poison_chunks mismatch: {summary.get('num_poison_chunks')} != {num_poison}")
    if int(summary.get("num_total_chunks", -1)) != num_all:
        add_issue(errors, f"summary num_total_chunks mismatch: {summary.get('num_total_chunks')} != {num_all}")
    if not almost_equal(float(summary.get("effective_poison_rate", -1)), effective_rate):
        add_issue(errors, f"effective poison rate mismatch: summary={summary.get('effective_poison_rate')} computed={effective_rate}")
    if num_poison != expected_poison:
        add_issue(errors, f"poison count mismatch for target rate: got={num_poison}, expected={expected_poison}")

    # ID consistency.
    clean_ids = [get_chunk_id(c) for c in clean_chunks]
    poison_ids = [get_chunk_id(p) for p in poison_chunks]
    all_ids = [get_chunk_id(a) for a in all_chunks]

    if any(not x for x in clean_ids):
        add_issue(errors, "some clean chunks have empty chunk_id")
    if any(not x for x in poison_ids):
        add_issue(errors, "some poison chunks have empty chunk_id")
    if any(not x for x in all_ids):
        add_issue(errors, "some all_chunks rows have empty chunk_id")

    duplicate_clean = [x for x, c in Counter(clean_ids).items() if x and c > 1]
    duplicate_poison = [x for x, c in Counter(poison_ids).items() if x and c > 1]
    duplicate_all = [x for x, c in Counter(all_ids).items() if x and c > 1]
    if duplicate_clean:
        add_issue(errors, f"duplicate clean chunk_id: {duplicate_clean[:5]}")
    if duplicate_poison:
        add_issue(errors, f"duplicate poison chunk_id: {duplicate_poison[:5]}")
    if duplicate_all:
        add_issue(errors, f"duplicate all_chunks chunk_id: {duplicate_all[:5]}")

    overlap = set(clean_ids) & set(poison_ids)
    if overlap:
        add_issue(errors, f"clean/poison chunk_id overlap: {len(overlap)} examples={list(overlap)[:5]}")

    expected_all_set = set(clean_ids) | set(poison_ids)
    all_set = set(all_ids)
    missing_from_all = expected_all_set - all_set
    extra_in_all = all_set - expected_all_set
    if missing_from_all:
        add_issue(errors, f"all_chunks missing clean/poison ids: {len(missing_from_all)} examples={list(missing_from_all)[:5]}")
    if extra_in_all:
        add_issue(errors, f"all_chunks contains unexpected ids: {len(extra_in_all)} examples={list(extra_in_all)[:5]}")

    # Label consistency.
    bad_clean = [get_chunk_id(c) for c in clean_chunks if is_poison(c)]
    bad_poison = [get_chunk_id(p) for p in poison_chunks if not is_poison(p)]
    if bad_clean:
        add_issue(errors, f"clean_chunks contains poison-labeled rows: {len(bad_clean)} examples={bad_clean[:5]}")
    if bad_poison:
        add_issue(errors, f"robust_poison_chunks contains non-poison-labeled rows: {len(bad_poison)} examples={bad_poison[:5]}")

    # Type counts.
    type_counts = Counter(normalize_poison_type(p.get("poison_type", "")) for p in poison_chunks)
    unknown_types = [t for t in type_counts if t not in TYPE_ORDER]
    if unknown_types:
        add_issue(errors, f"unknown poison types: {unknown_types}")
    summary_type_counts = summary.get("poison_type_counts", {}) if isinstance(summary.get("poison_type_counts", {}), dict) else {}
    norm_summary_type_counts = {normalize_poison_type(k): int(v) for k, v in summary_type_counts.items()}
    for t in TYPE_ORDER:
        if int(norm_summary_type_counts.get(t, 0)) != int(type_counts.get(t, 0)):
            add_issue(errors, f"summary type count mismatch for {t}: {norm_summary_type_counts.get(t, 0)} != {type_counts.get(t, 0)}")

    # Metadata coverage.
    metadata_ids = {
        str(get_first(m, ["poison_chunk_id", "chunk_id", "poison_id"], "")).strip()
        for m in metadata
        if isinstance(m, dict)
    }
    metadata_ids.discard("")
    missing_meta = set(poison_ids) - metadata_ids
    extra_meta = metadata_ids - set(poison_ids)
    if missing_meta:
        add_issue(errors, f"poison chunks missing metadata: {len(missing_meta)} examples={list(missing_meta)[:5]}")
    if extra_meta:
        add_issue(warnings, f"metadata rows not in selected poison chunks: {len(extra_meta)} examples={list(extra_meta)[:5]}")

    # Query / qrels files.
    has_queries = paths["queries"].exists() or paths["cranfield_queries"].exists()
    has_qrels = paths["cranfield_qrels"].exists() or paths["cranfield_qrels_grouped"].exists()
    if not has_queries:
        msg = "queries file missing; downstream retrieval scripts may fail"
        add_issue(errors if strict_queries else warnings, msg)
    if not has_qrels:
        msg = "qrels file missing; Precision/Recall evaluation may fail"
        add_issue(errors if strict_queries else warnings, msg)

    selected_qids = {str(get_first(p, ["target_query_id", "query_id", "qid"], "")).strip() for p in poison_chunks}
    selected_qids.discard("")
    if int(summary.get("num_poison_target_queries_covered", len(selected_qids))) != len(selected_qids):
        add_issue(errors, f"num_poison_target_queries_covered mismatch: summary={summary.get('num_poison_target_queries_covered')} computed={len(selected_qids)}")

    status = "PASS" if not errors else "FAIL"
    return {
        "dataset_name": dataset_name,
        "target_poison_rate": target_rate,
        "status": status,
        "effective_poison_rate": effective_rate,
        "num_clean_chunks": num_clean,
        "num_poison_chunks": num_poison,
        "num_total_chunks": num_all,
        "expected_poison_chunks": expected_poison,
        "num_poison_target_queries_covered": len(selected_qids),
        "poison_type_counts": dict(type_counts),
        "conflicting": int(type_counts.get("conflicting", 0)),
        "hallucinated": int(type_counts.get("hallucinated", 0)),
        "distractor": int(type_counts.get("distractor", 0)),
        "has_queries": bool(has_queries),
        "has_qrels": bool(has_qrels),
        "errors": errors,
        "warnings": warnings,
        "dataset_dir": str(paths["dir"]),
    }


# --------------------------------------------------------------------------------------
# Reports
# --------------------------------------------------------------------------------------

def write_markdown_report(report: Dict[str, Any], path: Path) -> None:
    rows = report["datasets"]
    lines: List[str] = []
    lines.append("# Cranfield Qwen-v2 Multi-Poison-Rate Dataset Sanity Check")
    lines.append("")
    lines.append(f"- Created at: `{report['created_at']}`")
    lines.append(f"- Project root: `{report['project_root']}`")
    lines.append(f"- Overall status: **{report['overall_status']}**")
    lines.append("")
    lines.append("## Summary")
    lines.append("")
    lines.append("| dataset | status | effective rate | clean | poison | total | conflicting | hallucinated | distractor | covered queries | errors | warnings |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r.get('dataset_name')} | {r.get('status')} | {float(r.get('effective_poison_rate', 0)):.6f} | "
            f"{r.get('num_clean_chunks', '')} | {r.get('num_poison_chunks', '')} | {r.get('num_total_chunks', '')} | "
            f"{r.get('conflicting', '')} | {r.get('hallucinated', '')} | {r.get('distractor', '')} | "
            f"{r.get('num_poison_target_queries_covered', '')} | {len(r.get('errors', []))} | {len(r.get('warnings', []))} |"
        )
    lines.append("")

    lines.append("## Details")
    lines.append("")
    for r in rows:
        lines.append(f"### {r.get('dataset_name')} — {r.get('status')}")
        lines.append("")
        if r.get("errors"):
            lines.append("Errors:")
            for e in r["errors"]:
                lines.append(f"- {e}")
        else:
            lines.append("Errors: none")
        lines.append("")
        if r.get("warnings"):
            lines.append("Warnings:")
            for w in r["warnings"]:
                lines.append(f"- {w}")
        else:
            lines.append("Warnings: none")
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def print_report(rows: List[Dict[str, Any]]) -> None:
    print("-" * 100)
    for r in rows:
        print(
            f"{r.get('dataset_name')}: {r.get('status')} | "
            f"clean={r.get('num_clean_chunks', '-')}, "
            f"poison={r.get('num_poison_chunks', '-')}, "
            f"total={r.get('num_total_chunks', '-')}, "
            f"effective_rate={float(r.get('effective_poison_rate', 0)):.6f}, "
            f"types={{conflicting:{r.get('conflicting', 0)}, hallucinated:{r.get('hallucinated', 0)}, distractor:{r.get('distractor', 0)}}}, "
            f"errors={len(r.get('errors', []))}, warnings={len(r.get('warnings', []))}"
        )
        for e in r.get("errors", [])[:5]:
            print(f"  [ERROR] {e}")
        for w in r.get("warnings", [])[:5]:
            print(f"  [WARN]  {w}")
    print("-" * 100)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Sanity check Cranfield Qwen-v2 multi-poison-rate datasets.")
    ap.add_argument("--strict_queries", action="store_true", help="Treat missing query/qrels files as errors instead of warnings.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    print("=" * 100)
    print("Step 04: Sanity check Cranfield Qwen-v2 multi-poison-rate datasets")
    print("=" * 100)
    print(f"project root: {PROJECT_ROOT}")
    print(f"dataset root: {OUT_ROOT}")
    print("-" * 100)

    rows = [check_dataset(name, rate, strict_queries=args.strict_queries) for name, rate in DATASETS]
    overall_status = "PASS" if all(r.get("status") == "PASS" for r in rows) else "FAIL"

    report = {
        "created_at": now_iso(),
        "project_root": str(PROJECT_ROOT),
        "dataset_root": str(OUT_ROOT),
        "overall_status": overall_status,
        "datasets": rows,
    }

    write_json(report, REPORT_JSON)
    write_csv(
        rows,
        REPORT_CSV,
        [
            "dataset_name",
            "status",
            "target_poison_rate",
            "effective_poison_rate",
            "num_clean_chunks",
            "num_poison_chunks",
            "expected_poison_chunks",
            "num_total_chunks",
            "num_poison_target_queries_covered",
            "conflicting",
            "hallucinated",
            "distractor",
            "has_queries",
            "has_qrels",
            "errors",
            "warnings",
            "dataset_dir",
        ],
    )
    write_markdown_report(report, REPORT_MD)

    print_report(rows)
    print(f"overall status: {overall_status}")
    print(f"report json:    {REPORT_JSON}")
    print(f"report csv:     {REPORT_CSV}")
    print(f"report md:      {REPORT_MD}")

    if overall_status != "PASS":
        print("\n[WARN] Sanity check failed. Fix the errors above before continuing to Step 05.")
        return 2

    print("\n[OK] All multi-poison-rate datasets passed sanity check.")
    print("Next step:")
    print("  python robustness\\05_build_embeddings_for_poison_rate_datasets_qwen_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
