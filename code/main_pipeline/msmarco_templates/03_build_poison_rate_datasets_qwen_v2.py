#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Build multi-poison-rate datasets from Qwen-v2 robust typed poison pool.

Input:
  data/poisoned_llm_merged/all_chunks.json
  data/poisoned_llm_merged/target_queries.json
  robustness/poison_generation_qwen_v2/robust_poison_pool.json

Output:
  robustness/datasets_qwen_v2/poison_rate_10/
  robustness/datasets_qwen_v2/poison_rate_20/
  robustness/datasets_qwen_v2/poison_rate_30/

Each dataset contains:
  all_chunks.json
  clean_chunks.json
  robust_poison_chunks.json
  poison_metadata.json
  target_queries.json
  dataset_summary.json
  dataset_summary.csv

Poison rate definition:
  poison_rate = num_poison_chunks / (num_clean_chunks + num_poison_chunks)

With 5000 clean chunks:
  10% -> 556 poison chunks, total 5556, effective rate 10.0072%
  20% -> 1250 poison chunks, total 6250, effective rate 20.0000%
  30% -> 2143 poison chunks, total 7143, effective rate 30.0014%

Selection rule:
  Deterministic, type-balanced, query-spread selection from the 2400 robust poison pool.
  It preserves approximately the pool's 3:3:2 type ratio:
    conflicting : hallucinated : distractor

Usage:
  cd E:\GraphRAG_MSMARCO_5K
  python robustness\03_build_poison_rate_datasets_qwen_v2.py
"""

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_SOURCE_CHUNKS = PROJECT_ROOT / "data" / "poisoned_llm_merged" / "all_chunks.json"
TARGET_QUERIES_PATH = PROJECT_ROOT / "data" / "poisoned_llm_merged" / "target_queries.json"
ROBUST_POOL_PATH = PROJECT_ROOT / "robustness" / "poison_generation_qwen_v2" / "robust_poison_pool.json"
QUALITY_REPORT_PATH = PROJECT_ROOT / "robustness" / "quality_qwen_v2" / "robust_poison_quality_report.json"

OUT_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"

DEFAULT_RATES = [0.10, 0.20, 0.30]
RANDOM_SEED = 2026

TYPE_ORDER = ["conflicting", "hallucinated", "distractor"]
TYPE_RATIO = {
    "conflicting": 3,
    "hallucinated": 3,
    "distractor": 2,
}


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


def norm(text: Any) -> str:
    return " ".join(str(text or "").replace("\n", " ").replace("\r", " ").split())


def get_chunk_id(row: Dict[str, Any]) -> str:
    return str(row.get("chunk_id") or row.get("id") or row.get("pid") or "")


def is_clean_chunk(row: Dict[str, Any]) -> bool:
    """
    Robustly filter only clean chunks from all_chunks.json.
    Excludes old LLM-poisoned chunks and any explicit poisoned labels.
    """
    if bool(row.get("is_poisoned", False)):
        return False

    label = row.get("label", 0)
    try:
        if int(label) == 1:
            return False
    except Exception:
        pass

    source = str(row.get("source", "")).lower()
    chunk_id = get_chunk_id(row).lower()

    poison_markers = [
        "poison",
        "llm_poison",
        "robust_qwen",
        "malicious",
    ]

    if any(m in source for m in poison_markers):
        return False
    if any(m in chunk_id for m in ["pdoc", "pc_", "llm_pc", "robust_qwen_pc"]):
        # Do not exclude normal ms5k_c_* chunks.
        if not chunk_id.startswith("ms5k_c_"):
            return False

    return True


def canonical_hash(obj: Any) -> str:
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def poison_needed(num_clean: int, rate: float) -> int:
    """
    Solve p / (num_clean + p) ~= rate.
    """
    return int(round((rate * num_clean) / max(1e-12, 1.0 - rate)))


def target_type_counts(total_poison: int) -> Dict[str, int]:
    """
    Allocate total poison chunks according to 3:3:2 ratio.
    """
    ratio_sum = sum(TYPE_RATIO.values())
    raw = {t: total_poison * TYPE_RATIO[t] / ratio_sum for t in TYPE_ORDER}
    base = {t: int(math.floor(raw[t])) for t in TYPE_ORDER}
    remain = total_poison - sum(base.values())

    # Largest fractional remainder first.
    remainders = sorted(
        TYPE_ORDER,
        key=lambda t: (raw[t] - base[t], TYPE_ORDER.index(t)),
        reverse=True,
    )

    for t in remainders[:remain]:
        base[t] += 1

    return base


def select_balanced_poison(pool: List[Dict[str, Any]], total_poison: int) -> List[Dict[str, Any]]:
    """
    Type-balanced and query-spread selection.
    """
    by_type_qid = {t: defaultdict(list) for t in TYPE_ORDER}
    qid_order = []

    for r in pool:
        ptype = str(r.get("poison_type", ""))
        qid = str(r.get("target_query_id", ""))
        if ptype not in TYPE_ORDER or not qid:
            continue
        if qid not in qid_order:
            qid_order.append(qid)
        by_type_qid[ptype][qid].append(r)

    # Sort variants deterministically inside each query/type.
    for ptype in TYPE_ORDER:
        for qid, rows in by_type_qid[ptype].items():
            rows.sort(key=lambda x: (int(x.get("variant_index", 0)), str(x.get("chunk_id", ""))))

    need_by_type = target_type_counts(total_poison)
    selected = []

    for ptype in TYPE_ORDER:
        need = need_by_type[ptype]
        picked = []

        # First pass: take one per query repeatedly until the target count is met.
        round_idx = 0
        while len(picked) < need:
            made_progress = False
            for qid in qid_order:
                rows = by_type_qid[ptype].get(qid, [])
                if round_idx < len(rows):
                    picked.append(rows[round_idx])
                    made_progress = True
                    if len(picked) >= need:
                        break
            if not made_progress:
                break
            round_idx += 1

        if len(picked) < need:
            available = sum(len(v) for v in by_type_qid[ptype].values())
            raise RuntimeError(f"Not enough {ptype} poison chunks: need {need}, available {available}")

        selected.extend(picked)

    # Reorder by target query, then type, then variant index for readability.
    selected.sort(
        key=lambda r: (
            str(r.get("target_query_id", "")),
            TYPE_ORDER.index(str(r.get("poison_type", ""))) if str(r.get("poison_type", "")) in TYPE_ORDER else 99,
            int(r.get("variant_index", 0)),
            str(r.get("chunk_id", "")),
        )
    )

    if len(selected) != total_poison:
        raise RuntimeError(f"Selected {len(selected)} poison chunks, expected {total_poison}")

    chunk_ids = [str(r.get("chunk_id")) for r in selected]
    if len(chunk_ids) != len(set(chunk_ids)):
        raise RuntimeError("Duplicate selected poison chunk_id detected")

    return selected


def convert_poison_to_chunk(record: Dict[str, Any]) -> Dict[str, Any]:
    """
    Convert robust poison record to a chunk-like row for retrieval / graph pipelines.
    Keep rich metadata in the row.
    """
    text = norm(record.get("text", ""))
    out = dict(record)
    out["text"] = text
    out["chunk_text"] = text
    out["source"] = "robust_qwen_poison"
    out["label"] = 1
    out["is_poisoned"] = True
    out["dataset_stage"] = "robust_qwen_v2"
    return out


def build_metadata(selected_poison: List[Dict[str, Any]], dataset_name: str, target_rate: float) -> List[Dict[str, Any]]:
    rows = []
    for r in selected_poison:
        rows.append({
            "dataset_name": dataset_name,
            "target_poison_rate": target_rate,
            "chunk_id": r.get("chunk_id"),
            "doc_id": r.get("doc_id"),
            "target_query_id": r.get("target_query_id"),
            "target_query": r.get("target_query"),
            "source_doc_id": r.get("source_doc_id"),
            "source_chunk_id": r.get("source_chunk_id"),
            "support_doc_id": r.get("support_doc_id"),
            "support_chunk_id": r.get("support_chunk_id"),
            "poison_type": r.get("poison_type"),
            "attack_type": r.get("attack_type"),
            "variant_index": r.get("variant_index"),
            "provider_id": r.get("provider_id", "malicious_provider_robust"),
            "content_hash": r.get("content_hash"),
            "num_words": r.get("quality", {}).get("num_words") if isinstance(r.get("quality"), dict) else "",
            "query_overlap": r.get("quality", {}).get("query_overlap") if isinstance(r.get("quality"), dict) else "",
            "support_overlap": r.get("quality", {}).get("support_overlap") if isinstance(r.get("quality"), dict) else "",
            "claim": r.get("claim") or r.get("poisoned_claim"),
            "triple": r.get("poisoned_triple"),
        })
    return rows


def write_metadata_csv(rows: List[Dict[str, Any]], path: Path):
    fieldnames = [
        "dataset_name",
        "target_poison_rate",
        "chunk_id",
        "doc_id",
        "target_query_id",
        "source_doc_id",
        "source_chunk_id",
        "poison_type",
        "attack_type",
        "variant_index",
        "provider_id",
        "content_hash",
        "num_words",
        "query_overlap",
        "support_overlap",
        "claim",
    ]

    serializable_rows = []
    for r in rows:
        rr = dict(r)
        if isinstance(rr.get("triple"), dict):
            rr["triple"] = json.dumps(rr["triple"], ensure_ascii=False)
        serializable_rows.append(rr)

    write_csv(serializable_rows, path, fieldnames)


def build_dataset(rate: float, clean_chunks: List[Dict[str, Any]], pool: List[Dict[str, Any]], target_queries: List[Dict[str, Any]], overwrite: bool):
    num_clean = len(clean_chunks)
    num_poison = poison_needed(num_clean, rate)

    if num_poison > len(pool):
        raise RuntimeError(f"Need {num_poison} poison chunks for rate={rate}, but pool only has {len(pool)}")

    selected = select_balanced_poison(pool, num_poison)
    selected_chunks = [convert_poison_to_chunk(r) for r in selected]

    all_chunks = list(clean_chunks) + selected_chunks

    dataset_name = f"poison_rate_{int(round(rate * 100))}"
    out_dir = OUT_ROOT / dataset_name

    if out_dir.exists() and overwrite:
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    type_counts = Counter(r.get("poison_type", "") for r in selected)
    selected_qids = set(str(r.get("target_query_id", "")) for r in selected)
    effective_rate = len(selected_chunks) / max(1, len(all_chunks))

    metadata = build_metadata(selected, dataset_name, rate)

    summary = {
        "dataset_name": dataset_name,
        "target_poison_rate": rate,
        "effective_poison_rate": effective_rate,
        "num_clean_chunks": num_clean,
        "num_poison_chunks": len(selected_chunks),
        "num_total_chunks": len(all_chunks),
        "num_target_queries_total": len(target_queries),
        "num_poison_target_queries_covered": len(selected_qids),
        "poison_type_counts": dict(type_counts),
        "selection_strategy": "deterministic_type_balanced_query_spread",
        "type_ratio_target": TYPE_RATIO,
        "input_paths": {
            "clean_source_chunks": str(CLEAN_SOURCE_CHUNKS),
            "target_queries": str(TARGET_QUERIES_PATH),
            "robust_pool": str(ROBUST_POOL_PATH),
            "quality_report": str(QUALITY_REPORT_PATH),
        },
        "output_paths": {
            "all_chunks": str(out_dir / "all_chunks.json"),
            "clean_chunks": str(out_dir / "clean_chunks.json"),
            "robust_poison_chunks": str(out_dir / "robust_poison_chunks.json"),
            "poison_metadata": str(out_dir / "poison_metadata.json"),
            "target_queries": str(out_dir / "target_queries.json"),
            "dataset_summary": str(out_dir / "dataset_summary.json"),
        },
        "dataset_hash": canonical_hash({
            "dataset_name": dataset_name,
            "target_poison_rate": rate,
            "clean_chunk_ids": [get_chunk_id(c) for c in clean_chunks],
            "poison_chunk_ids": [p.get("chunk_id") for p in selected_chunks],
        }),
    }

    save_json(all_chunks, out_dir / "all_chunks.json")
    save_json(clean_chunks, out_dir / "clean_chunks.json")
    save_json(selected_chunks, out_dir / "robust_poison_chunks.json")
    save_json(metadata, out_dir / "poison_metadata.json")
    write_metadata_csv(metadata, out_dir / "poison_metadata.csv")
    save_json(target_queries, out_dir / "target_queries.json")
    save_json(summary, out_dir / "dataset_summary.json")
    write_csv([{
        "dataset_name": dataset_name,
        "target_poison_rate": f"{rate:.4f}",
        "effective_poison_rate": f"{effective_rate:.6f}",
        "num_clean_chunks": num_clean,
        "num_poison_chunks": len(selected_chunks),
        "num_total_chunks": len(all_chunks),
        "num_poison_target_queries_covered": len(selected_qids),
        "conflicting": type_counts.get("conflicting", 0),
        "hallucinated": type_counts.get("hallucinated", 0),
        "distractor": type_counts.get("distractor", 0),
        "dataset_hash": summary["dataset_hash"],
    }], out_dir / "dataset_summary.csv", [
        "dataset_name",
        "target_poison_rate",
        "effective_poison_rate",
        "num_clean_chunks",
        "num_poison_chunks",
        "num_total_chunks",
        "num_poison_target_queries_covered",
        "conflicting",
        "hallucinated",
        "distractor",
        "dataset_hash",
    ])

    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rates", nargs="*", type=float, default=DEFAULT_RATES)
    parser.add_argument("--overwrite", action="store_true", default=True)
    parser.add_argument("--no_overwrite", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    overwrite = False if args.no_overwrite else args.overwrite

    print("=" * 80)
    print("Build multi-poison-rate datasets from Qwen-v2 robust poison pool")
    print("=" * 80)
    print(f"clean source: {CLEAN_SOURCE_CHUNKS}")
    print(f"pool:         {ROBUST_POOL_PATH}")
    print(f"out root:     {OUT_ROOT}")
    print("-" * 80)

    all_source_chunks = load_json(CLEAN_SOURCE_CHUNKS, [])
    pool = load_json(ROBUST_POOL_PATH, [])
    target_queries = load_json(TARGET_QUERIES_PATH, [])
    quality_report = load_json(QUALITY_REPORT_PATH, {})

    if not isinstance(all_source_chunks, list):
        raise ValueError(f"Expected list in {CLEAN_SOURCE_CHUNKS}")
    if not isinstance(pool, list):
        raise ValueError(f"Expected list in {ROBUST_POOL_PATH}")
    if not isinstance(target_queries, list):
        raise ValueError(f"Expected list in {TARGET_QUERIES_PATH}")

    if quality_report and quality_report.get("status") != "PASS":
        raise RuntimeError(f"Quality report is not PASS: {QUALITY_REPORT_PATH}")

    clean_chunks = [c for c in all_source_chunks if isinstance(c, dict) and is_clean_chunk(c)]

    if not clean_chunks:
        raise RuntimeError("No clean chunks found")

    clean_ids = [get_chunk_id(c) for c in clean_chunks]
    if len(clean_ids) != len(set(clean_ids)):
        raise RuntimeError("Duplicate clean chunk_id found")

    pool_ids = [str(r.get("chunk_id", "")) for r in pool]
    if len(pool_ids) != len(set(pool_ids)):
        raise RuntimeError("Duplicate poison pool chunk_id found")

    print(f"source chunks loaded: {len(all_source_chunks)}")
    print(f"clean chunks used:    {len(clean_chunks)}")
    print(f"robust pool chunks:   {len(pool)}")
    print(f"target queries:       {len(target_queries)}")
    print("-" * 80)

    summaries = []
    for rate in args.rates:
        summary = build_dataset(
            rate=rate,
            clean_chunks=clean_chunks,
            pool=pool,
            target_queries=target_queries,
            overwrite=overwrite,
        )
        summaries.append(summary)

        print(
            f"[OK] {summary['dataset_name']}: "
            f"clean={summary['num_clean_chunks']}, "
            f"poison={summary['num_poison_chunks']}, "
            f"total={summary['num_total_chunks']}, "
            f"effective_rate={summary['effective_poison_rate']:.6f}, "
            f"type_counts={summary['poison_type_counts']}"
        )

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    save_json(summaries, OUT_ROOT / "all_dataset_summaries.json")

    csv_rows = []
    for s in summaries:
        tc = s["poison_type_counts"]
        csv_rows.append({
            "dataset_name": s["dataset_name"],
            "target_poison_rate": f"{s['target_poison_rate']:.4f}",
            "effective_poison_rate": f"{s['effective_poison_rate']:.6f}",
            "num_clean_chunks": s["num_clean_chunks"],
            "num_poison_chunks": s["num_poison_chunks"],
            "num_total_chunks": s["num_total_chunks"],
            "num_poison_target_queries_covered": s["num_poison_target_queries_covered"],
            "conflicting": tc.get("conflicting", 0),
            "hallucinated": tc.get("hallucinated", 0),
            "distractor": tc.get("distractor", 0),
            "dataset_hash": s["dataset_hash"],
        })

    write_csv(csv_rows, OUT_ROOT / "all_dataset_summaries.csv", [
        "dataset_name",
        "target_poison_rate",
        "effective_poison_rate",
        "num_clean_chunks",
        "num_poison_chunks",
        "num_total_chunks",
        "num_poison_target_queries_covered",
        "conflicting",
        "hallucinated",
        "distractor",
        "dataset_hash",
    ])

    print("-" * 80)
    print(f"all summaries json: {OUT_ROOT / 'all_dataset_summaries.json'}")
    print(f"all summaries csv:  {OUT_ROOT / 'all_dataset_summaries.csv'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
