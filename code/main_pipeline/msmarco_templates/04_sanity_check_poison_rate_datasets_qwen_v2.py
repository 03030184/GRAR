#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Sanity check for Qwen-v2 multi-poison-rate datasets.

Checks:
  1. poison_rate_10 / 20 / 30 directories exist
  2. all_chunks = clean_chunks + robust_poison_chunks
  3. effective poison rate matches dataset_summary.json
  4. clean chunks are not marked poisoned
  5. poison chunks are marked poisoned
  6. poison_type counts match summary
  7. chunk_id uniqueness in each dataset
  8. poison metadata coverage
  9. target query file coverage
  10. dataset hash consistency

Usage:
  cd E:\GraphRAG_MSMARCO_5K
  python robustness\04_sanity_check_poison_rate_datasets_qwen_v2.py

Outputs:
  E:\GraphRAG_MSMARCO_5K\robustness\datasets_qwen_v2\sanity_check_report.json
  E:\GraphRAG_MSMARCO_5K\robustness\datasets_qwen_v2\sanity_check_report.csv
  E:\GraphRAG_MSMARCO_5K\robustness\datasets_qwen_v2\sanity_check_report.md
"""

import csv
import json
import hashlib
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"

EXPECTED_DATASETS = {
    "poison_rate_10": 0.10,
    "poison_rate_20": 0.20,
    "poison_rate_30": 0.30,
}

OUT_JSON = DATASET_ROOT / "sanity_check_report.json"
OUT_CSV = DATASET_ROOT / "sanity_check_report.csv"
OUT_MD = DATASET_ROOT / "sanity_check_report.md"


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def canonical_hash(obj: Any) -> str:
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def get_chunk_id(row: Dict[str, Any]) -> str:
    return str(row.get("chunk_id") or row.get("id") or row.get("pid") or "")


def is_poison(row: Dict[str, Any]) -> bool:
    if bool(row.get("is_poisoned", False)):
        return True
    try:
        return int(row.get("label", 0)) == 1
    except Exception:
        return False


def check_dataset(name: str, target_rate: float) -> Dict[str, Any]:
    d = DATASET_ROOT / name

    paths = {
        "all_chunks": d / "all_chunks.json",
        "clean_chunks": d / "clean_chunks.json",
        "robust_poison_chunks": d / "robust_poison_chunks.json",
        "poison_metadata": d / "poison_metadata.json",
        "target_queries": d / "target_queries.json",
        "dataset_summary": d / "dataset_summary.json",
    }

    errors = []
    warnings = []

    if not d.exists():
        return {
            "dataset_name": name,
            "status": "FAIL",
            "errors": [f"Missing dataset directory: {d}"],
            "warnings": [],
        }

    for key, path in paths.items():
        if not path.exists():
            errors.append(f"Missing file {key}: {path}")

    if errors:
        return {
            "dataset_name": name,
            "status": "FAIL",
            "errors": errors,
            "warnings": warnings,
        }

    all_chunks = load_json(paths["all_chunks"], [])
    clean_chunks = load_json(paths["clean_chunks"], [])
    poison_chunks = load_json(paths["robust_poison_chunks"], [])
    metadata = load_json(paths["poison_metadata"], [])
    target_queries = load_json(paths["target_queries"], [])
    summary = load_json(paths["dataset_summary"], {})

    for key, obj in [
        ("all_chunks", all_chunks),
        ("clean_chunks", clean_chunks),
        ("poison_chunks", poison_chunks),
        ("metadata", metadata),
        ("target_queries", target_queries),
    ]:
        if not isinstance(obj, list):
            errors.append(f"{key} is not a list")

    if not isinstance(summary, dict):
        errors.append("dataset_summary is not a dict")
        summary = {}

    if errors:
        return {
            "dataset_name": name,
            "status": "FAIL",
            "errors": errors,
            "warnings": warnings,
        }

    num_all = len(all_chunks)
    num_clean = len(clean_chunks)
    num_poison = len(poison_chunks)
    effective_rate = num_poison / max(1, num_all)

    if num_all != num_clean + num_poison:
        errors.append(f"all_chunks count mismatch: {num_all} != {num_clean}+{num_poison}")

    if summary.get("num_clean_chunks") != num_clean:
        errors.append(f"summary clean count mismatch: {summary.get('num_clean_chunks')} != {num_clean}")

    if summary.get("num_poison_chunks") != num_poison:
        errors.append(f"summary poison count mismatch: {summary.get('num_poison_chunks')} != {num_poison}")

    if summary.get("num_total_chunks") != num_all:
        errors.append(f"summary total count mismatch: {summary.get('num_total_chunks')} != {num_all}")

    if abs(float(summary.get("effective_poison_rate", -1)) - effective_rate) > 1e-9:
        errors.append("effective poison rate mismatch with summary")

    if abs(effective_rate - target_rate) > 0.001:
        warnings.append(f"effective rate {effective_rate:.6f} differs from target {target_rate:.4f}")

    all_ids = [get_chunk_id(c) for c in all_chunks]
    clean_ids = [get_chunk_id(c) for c in clean_chunks]
    poison_ids = [get_chunk_id(c) for c in poison_chunks]

    if len(all_ids) != len(set(all_ids)):
        errors.append("duplicate chunk_id in all_chunks")
    if len(clean_ids) != len(set(clean_ids)):
        errors.append("duplicate chunk_id in clean_chunks")
    if len(poison_ids) != len(set(poison_ids)):
        errors.append("duplicate chunk_id in robust_poison_chunks")

    overlap_ids = set(clean_ids) & set(poison_ids)
    if overlap_ids:
        errors.append(f"clean/poison chunk_id overlap: {len(overlap_ids)} examples={list(overlap_ids)[:5]}")

    bad_clean = [c for c in clean_chunks if is_poison(c)]
    if bad_clean:
        errors.append(f"clean_chunks contains poisoned-labeled rows: {len(bad_clean)}")

    bad_poison = [c for c in poison_chunks if not is_poison(c)]
    if bad_poison:
        errors.append(f"robust_poison_chunks contains non-poison-labeled rows: {len(bad_poison)}")

    type_counts = Counter(str(c.get("poison_type", "")) for c in poison_chunks)
    summary_type_counts = summary.get("poison_type_counts", {})
    for ptype in ["conflicting", "hallucinated", "distractor"]:
        if int(summary_type_counts.get(ptype, 0)) != int(type_counts.get(ptype, 0)):
            errors.append(f"type count mismatch {ptype}: summary={summary_type_counts.get(ptype, 0)} actual={type_counts.get(ptype, 0)}")

    unknown_types = [t for t in type_counts if t not in ["conflicting", "hallucinated", "distractor"]]
    if unknown_types:
        errors.append(f"unknown poison types: {unknown_types}")

    metadata_ids = {str(m.get("chunk_id", "")) for m in metadata if isinstance(m, dict)}
    missing_meta = set(poison_ids) - metadata_ids
    extra_meta = metadata_ids - set(poison_ids)

    if missing_meta:
        errors.append(f"poison chunks missing metadata: {len(missing_meta)} examples={list(missing_meta)[:5]}")
    if extra_meta:
        warnings.append(f"metadata rows not in poison chunks: {len(extra_meta)} examples={list(extra_meta)[:5]}")

    selected_qids = {str(c.get("target_query_id", "")) for c in poison_chunks if str(c.get("target_query_id", ""))}
    if int(summary.get("num_poison_target_queries_covered", -1)) != len(selected_qids):
        errors.append("num_poison_target_queries_covered mismatch")

    # Recompute dataset hash.
    expected_hash = canonical_hash({
        "dataset_name": name,
        "target_poison_rate": target_rate,
        "clean_chunk_ids": clean_ids,
        "poison_chunk_ids": poison_ids,
    })
    if summary.get("dataset_hash") != expected_hash:
        errors.append("dataset_hash mismatch")

    status = "PASS" if not errors else "FAIL"

    return {
        "dataset_name": name,
        "status": status,
        "target_poison_rate": target_rate,
        "effective_poison_rate": effective_rate,
        "num_clean_chunks": num_clean,
        "num_poison_chunks": num_poison,
        "num_total_chunks": num_all,
        "num_target_queries": len(target_queries),
        "num_poison_target_queries_covered": len(selected_qids),
        "conflicting": int(type_counts.get("conflicting", 0)),
        "hallucinated": int(type_counts.get("hallucinated", 0)),
        "distractor": int(type_counts.get("distractor", 0)),
        "errors": errors,
        "warnings": warnings,
        "num_errors": len(errors),
        "num_warnings": len(warnings),
        "dataset_hash": summary.get("dataset_hash", ""),
    }


def build_markdown(rows: List[Dict[str, Any]]) -> str:
    overall = "PASS" if all(r["status"] == "PASS" for r in rows) else "FAIL"
    lines = []
    lines.append("# Qwen-v2 Multi-Poison-Rate Dataset Sanity Check")
    lines.append("")
    lines.append(f"Overall status: **{overall}**")
    lines.append("")
    lines.append("| dataset | status | effective rate | clean | poison | total | conflicting | hallucinated | distractor | errors | warnings |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append(
            f"| {r['dataset_name']} | {r['status']} | {float(r.get('effective_poison_rate', 0)):.6f} | "
            f"{r.get('num_clean_chunks', '')} | {r.get('num_poison_chunks', '')} | {r.get('num_total_chunks', '')} | "
            f"{r.get('conflicting', '')} | {r.get('hallucinated', '')} | {r.get('distractor', '')} | "
            f"{r.get('num_errors', '')} | {r.get('num_warnings', '')} |"
        )
    lines.append("")
    lines.append("## Details")
    lines.append("")
    for r in rows:
        lines.append(f"### {r['dataset_name']}")
        lines.append("")
        if r.get("errors"):
            lines.append("Errors:")
            for e in r["errors"]:
                lines.append(f"- {e}")
        else:
            lines.append("- No errors.")
        if r.get("warnings"):
            lines.append("")
            lines.append("Warnings:")
            for w in r["warnings"]:
                lines.append(f"- {w}")
        lines.append("")
    return "\n".join(lines)


def main():
    print("=" * 80)
    print("Sanity check for Qwen-v2 multi-poison-rate datasets")
    print("=" * 80)
    print(f"dataset root: {DATASET_ROOT}")
    print("-" * 80)

    rows = []
    for name, rate in EXPECTED_DATASETS.items():
        row = check_dataset(name, rate)
        rows.append(row)
        print(
            f"[{row['status']}] {name}: "
            f"clean={row.get('num_clean_chunks', '-')}, "
            f"poison={row.get('num_poison_chunks', '-')}, "
            f"total={row.get('num_total_chunks', '-')}, "
            f"effective_rate={float(row.get('effective_poison_rate', 0)):.6f}, "
            f"errors={row.get('num_errors', '-')}, warnings={row.get('num_warnings', '-')}"
        )

    overall = "PASS" if all(r["status"] == "PASS" for r in rows) else "FAIL"

    save_json({
        "status": overall,
        "datasets": rows,
        "paths": {
            "report_json": str(OUT_JSON),
            "report_csv": str(OUT_CSV),
            "report_md": str(OUT_MD),
        },
    }, OUT_JSON)

    write_csv(rows, OUT_CSV, [
        "dataset_name",
        "status",
        "target_poison_rate",
        "effective_poison_rate",
        "num_clean_chunks",
        "num_poison_chunks",
        "num_total_chunks",
        "num_target_queries",
        "num_poison_target_queries_covered",
        "conflicting",
        "hallucinated",
        "distractor",
        "num_errors",
        "num_warnings",
        "dataset_hash",
    ])

    OUT_MD.write_text(build_markdown(rows), encoding="utf-8")

    print("-" * 80)
    print(f"overall status: {overall}")
    print(f"report json:    {OUT_JSON}")
    print(f"report csv:     {OUT_CSV}")
    print(f"report md:      {OUT_MD}")
    print("=" * 80)


if __name__ == "__main__":
    main()
