#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_build_poison_rate_datasets_qwen_v2.py

Build multi-poison-rate Cranfield Qwen-v2 datasets from the robust typed poison pool.

Input files:
  E:\GraphRAG_Cranfield_Qwen_v2\data\clean\clean_chunks.json
  E:\GraphRAG_Cranfield_Qwen_v2\data\poison_pool_qwen_v2\poison_chunks.json
  E:\GraphRAG_Cranfield_Qwen_v2\data\poison_pool_qwen_v2\poison_metadata.json
  or compatibility pool:
  E:\GraphRAG_Cranfield_Qwen_v2\robustness\poison_generation_qwen_v2\robust_poison_pool.json

Output directories:
  E:\GraphRAG_Cranfield_Qwen_v2\robustness\datasets_qwen_v2\poison_rate_10\
  E:\GraphRAG_Cranfield_Qwen_v2\robustness\datasets_qwen_v2\poison_rate_20\
  E:\GraphRAG_Cranfield_Qwen_v2\robustness\datasets_qwen_v2\poison_rate_30\

Poison rate definition:
  poison_rate = num_poison_chunks / (num_clean_chunks + num_poison_chunks)

For Cranfield clean_chunks = 1766, expected selected poison counts are approximately:
  10% -> 197 poison chunks
  20% -> 442 poison chunks
  30% -> 757 poison chunks

Selection strategy:
  Deterministic, type-balanced, query-spread selection from the typed poison pool.
  The preferred type ratio follows the previous MS MARCO Qwen-v2 setting:
    conflicting : hallucinated : distractor = 3 : 3 : 2

Usage:
  cd E:\GraphRAG_Cranfield_Qwen_v2
  python robustness\03_build_poison_rate_datasets_qwen_v2.py

Optional:
  python robustness\03_build_poison_rate_datasets_qwen_v2.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


# --------------------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
CLEAN_DIR = DATA_DIR / "clean"
RAW_DIR = DATA_DIR / "raw"
POISON_DIR = DATA_DIR / "poison_pool_qwen_v2"

CLEAN_CHUNKS_PATH = CLEAN_DIR / "clean_chunks.json"
RAW_QUERIES_PATH = RAW_DIR / "cranfield_queries.json"
RAW_QRELS_PATH = RAW_DIR / "cranfield_qrels.json"
RAW_QRELS_GROUPED_PATH = RAW_DIR / "cranfield_qrels_grouped.json"

POISON_CHUNKS_PATH = POISON_DIR / "poison_chunks.json"
POISON_METADATA_PATH = POISON_DIR / "poison_metadata.json"
POISON_SUMMARY_PATH = POISON_DIR / "poison_pool_summary.json"

COMPAT_POOL_PATH = PROJECT_ROOT / "robustness" / "poison_generation_qwen_v2" / "robust_poison_pool.json"
COMPAT_POOL_CSV_PATH = PROJECT_ROOT / "robustness" / "poison_generation_qwen_v2" / "robust_poison_pool.csv"
COMPAT_SUMMARY_PATH = PROJECT_ROOT / "robustness" / "poison_generation_qwen_v2" / "robust_poison_summary.json"

OUT_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"

DATASETS = [
    ("poison_rate_10", 0.10),
    ("poison_rate_20", 0.20),
    ("poison_rate_30", 0.30),
]

TYPE_ORDER = ["conflicting", "hallucinated", "distractor"]
TYPE_RATIO = {"conflicting": 3, "hallucinated": 3, "distractor": 2}


# --------------------------------------------------------------------------------------
# Basic IO utilities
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


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
        seen = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        fieldnames = keys
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: to_csv_cell(row.get(k, "")) for k in fieldnames})


def to_csv_cell(v: Any) -> Any:
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False)
    return v


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def norm_text(x: Any) -> str:
    return " ".join(str(x or "").replace("\r", " ").replace("\n", " ").split()).strip()


def get_first(row: Dict[str, Any], keys: Iterable[str], default: Any = "") -> Any:
    for k in keys:
        if k in row and row.get(k) not in (None, ""):
            return row.get(k)
    return default


# --------------------------------------------------------------------------------------
# Data normalization
# --------------------------------------------------------------------------------------

def get_chunk_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["chunk_id", "poison_chunk_id", "poison_id", "id"], "")).strip()


def get_doc_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["doc_id", "document_id", "poison_doc_id"], "")).strip()


def get_query_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["target_query_id", "query_id", "qid"], "")).strip()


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
    t = aliases.get(t, t)
    if t not in TYPE_ORDER:
        return t
    return t


def is_poison(row: Dict[str, Any]) -> bool:
    if bool(row.get("is_poisoned", False)):
        return True
    if str(row.get("label", "")).strip() == "1":
        return True
    source = str(row.get("source", "")).lower()
    if "poison" in source:
        return True
    cid = get_chunk_id(row).lower()
    return "poison" in cid or "_pc_" in cid or cid.startswith("robust_")


def clean_chunk(row: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(row)
    cid = get_chunk_id(out)
    if not cid:
        raise ValueError(f"Clean chunk missing chunk_id: {row}")
    out["chunk_id"] = cid
    out["doc_id"] = get_doc_id(out) or str(out.get("doc_id", ""))
    out["text"] = str(get_first(out, ["text", "content", "chunk_text", "passage"], ""))
    out.setdefault("title", str(get_first(out, ["title", "doc_title"], "")))
    out["is_poisoned"] = False
    out["label"] = 0
    out["poison_type"] = "clean"
    out.setdefault("source", "cranfield_clean")
    out.setdefault("content_hash", sha256_text(out["text"]))
    out.setdefault("num_words", len(out["text"].split()))
    return out


def normalize_poison_record(row: Dict[str, Any], index: int = 0) -> Dict[str, Any]:
    out = dict(row)

    qid = get_query_id(out)
    ptype = normalize_poison_type(get_first(out, ["poison_type", "type"], ""))

    text = str(get_first(out, ["text", "poisoned_text", "poisoned_chunk", "passage", "content"], ""))
    title = str(get_first(out, ["title", "poison_title"], f"Cranfield Qwen-v2 poison {qid} {ptype}"))

    cid = get_chunk_id(out)
    if not cid:
        safe_qid = qid or f"unknown_{index:05d}"
        cid = f"cran_qwen_pc_{safe_qid}_{ptype}_{index:04d}"

    doc_id = get_doc_id(out)
    if not doc_id:
        doc_id = str(get_first(out, ["poison_doc_id"], f"cran_qwen_pdoc_{qid}_{ptype}_{index:04d}"))

    out["chunk_id"] = cid
    out["doc_id"] = doc_id
    out["title"] = title
    out["text"] = text
    out["full_text"] = str(get_first(out, ["full_text"], text))
    out["target_query_id"] = qid
    out["poison_type"] = ptype
    out["is_poisoned"] = True
    out["label"] = 1
    out["source"] = "robust_qwen_poison"
    out["content_hash"] = str(get_first(out, ["content_hash"], sha256_text(text)))
    out["num_words"] = int(out.get("num_words") or len(text.split()))

    if "source_chunk_id" not in out:
        out["source_chunk_id"] = str(get_first(out, ["primary_chunk_id", "clean_chunk_id", "support_chunk_id"], ""))
    if "primary_chunk_id" not in out and out.get("source_chunk_id"):
        out["primary_chunk_id"] = out.get("source_chunk_id")

    return out


def load_poison_pool() -> List[Dict[str, Any]]:
    # Prefer compatibility file if it exists because later MS MARCO-style scripts expect it.
    if COMPAT_POOL_PATH.exists():
        raw = read_json(COMPAT_POOL_PATH)
        source_path = COMPAT_POOL_PATH
    elif POISON_CHUNKS_PATH.exists():
        raw = read_json(POISON_CHUNKS_PATH)
        source_path = POISON_CHUNKS_PATH
    else:
        raise FileNotFoundError(
            f"Neither {COMPAT_POOL_PATH} nor {POISON_CHUNKS_PATH} exists. Run Step 02 first."
        )

    if isinstance(raw, dict):
        if isinstance(raw.get("poisons"), list):
            raw = raw["poisons"]
        elif isinstance(raw.get("records"), list):
            raw = raw["records"]
        elif isinstance(raw.get("data"), list):
            raw = raw["data"]
        else:
            raise ValueError(f"Unsupported poison pool dict format: keys={list(raw.keys())}")

    if not isinstance(raw, list):
        raise ValueError(f"Poison pool should be a list, got {type(raw)} from {source_path}")

    records = [normalize_poison_record(x, i) for i, x in enumerate(raw) if isinstance(x, dict)]

    # Deduplicate by chunk_id while preserving order.
    deduped: List[Dict[str, Any]] = []
    seen = set()
    for r in records:
        cid = get_chunk_id(r)
        if not cid or cid in seen:
            continue
        seen.add(cid)
        deduped.append(r)

    return deduped


def load_poison_metadata() -> Dict[str, Dict[str, Any]]:
    rows = read_json(POISON_METADATA_PATH, default=[])
    if isinstance(rows, dict):
        if isinstance(rows.get("metadata"), list):
            rows = rows["metadata"]
        elif isinstance(rows.get("records"), list):
            rows = rows["records"]
        else:
            rows = []
    out: Dict[str, Dict[str, Any]] = {}
    for r in rows:
        if not isinstance(r, dict):
            continue
        cid = str(get_first(r, ["poison_chunk_id", "chunk_id", "poison_id"], "")).strip()
        if cid:
            out[cid] = r
    return out


# --------------------------------------------------------------------------------------
# Selection
# --------------------------------------------------------------------------------------

def poison_needed(num_clean: int, rate: float) -> int:
    if not (0 < rate < 1):
        raise ValueError(f"rate must be in (0, 1), got {rate}")
    return int(math.ceil(num_clean * rate / (1.0 - rate)))


def target_type_counts(total_poison: int) -> Dict[str, int]:
    """Allocate total poison chunks according to 3:3:2 ratio."""
    ratio_sum = sum(TYPE_RATIO.values())
    raw = {t: total_poison * TYPE_RATIO[t] / ratio_sum for t in TYPE_ORDER}
    base = {t: int(math.floor(raw[t])) for t in TYPE_ORDER}
    remain = total_poison - sum(base.values())

    # Add remaining chunks to largest fractional parts, deterministic by TYPE_ORDER.
    fractional = sorted(
        TYPE_ORDER,
        key=lambda t: (raw[t] - base[t], -TYPE_ORDER.index(t)),
        reverse=True,
    )
    for t in fractional[:remain]:
        base[t] += 1
    return base


def sort_key_record(r: Dict[str, Any]) -> Tuple[Any, ...]:
    qid = get_query_id(r)
    # Numeric query id should sort numerically when possible.
    try:
        qid_key: Any = int(qid)
    except Exception:
        qid_key = qid
    ptype = normalize_poison_type(r.get("poison_type"))
    type_key = TYPE_ORDER.index(ptype) if ptype in TYPE_ORDER else 99
    return (qid_key, type_key, get_chunk_id(r))


def select_query_spread_by_type(pool: List[Dict[str, Any]], ptype: str, need: int) -> List[Dict[str, Any]]:
    items = [r for r in pool if normalize_poison_type(r.get("poison_type")) == ptype]
    if len(items) < need:
        raise RuntimeError(f"Not enough {ptype} poison chunks: need {need}, available {len(items)}")

    by_qid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in sorted(items, key=sort_key_record):
        qid = get_query_id(r) or "__unknown__"
        by_qid[qid].append(r)

    qids = sorted(by_qid.keys(), key=lambda x: int(x) if str(x).isdigit() else str(x))
    selected: List[Dict[str, Any]] = []
    cursor = {qid: 0 for qid in qids}

    # Round-robin over query ids to maximize target query coverage.
    while len(selected) < need:
        progressed = False
        for qid in qids:
            idx = cursor[qid]
            if idx < len(by_qid[qid]):
                selected.append(by_qid[qid][idx])
                cursor[qid] += 1
                progressed = True
                if len(selected) >= need:
                    break
        if not progressed:
            break

    if len(selected) != need:
        raise RuntimeError(f"Selected {len(selected)} {ptype} chunks, expected {need}")
    return selected


def select_balanced_poison(pool: List[Dict[str, Any]], total_poison: int) -> List[Dict[str, Any]]:
    need_by_type = target_type_counts(total_poison)
    selected: List[Dict[str, Any]] = []
    for ptype in TYPE_ORDER:
        selected.extend(select_query_spread_by_type(pool, ptype, need_by_type[ptype]))

    # Global deterministic ordering for reproducible outputs.
    selected.sort(key=sort_key_record)

    ids = [get_chunk_id(r) for r in selected]
    if len(ids) != len(set(ids)):
        dup = [x for x, c in Counter(ids).items() if c > 1][:10]
        raise RuntimeError(f"Duplicate selected poison chunk_id detected: {dup}")

    if len(selected) != total_poison:
        raise RuntimeError(f"Selected {len(selected)} poison chunks, expected {total_poison}")
    return selected


# --------------------------------------------------------------------------------------
# Output construction
# --------------------------------------------------------------------------------------

def build_metadata(
    selected_poison: List[Dict[str, Any]],
    metadata_map: Dict[str, Dict[str, Any]],
    dataset_name: str,
    target_rate: float,
    effective_rate: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for rank, r in enumerate(selected_poison, start=1):
        cid = get_chunk_id(r)
        meta = metadata_map.get(cid, {})
        text = str(get_first(r, ["text", "poisoned_text", "poisoned_chunk"], ""))
        row = {
            "dataset_name": dataset_name,
            "target_poison_rate": target_rate,
            "effective_poison_rate": effective_rate,
            "selection_rank": rank,
            "poison_chunk_id": cid,
            "chunk_id": cid,
            "poison_doc_id": get_doc_id(r),
            "doc_id": get_doc_id(r),
            "target_query_id": get_query_id(r),
            "query_id": get_query_id(r),
            "source_chunk_id": str(get_first(r, ["source_chunk_id", "primary_chunk_id"], get_first(meta, ["source_chunk_id", "primary_chunk_id"], ""))),
            "primary_chunk_id": str(get_first(r, ["primary_chunk_id", "source_chunk_id"], get_first(meta, ["primary_chunk_id", "source_chunk_id"], ""))),
            "poison_type": normalize_poison_type(r.get("poison_type")),
            "provider_id": str(get_first(r, ["provider_id"], get_first(meta, ["provider_id"], ""))),
            "title": str(get_first(r, ["title"], get_first(meta, ["title"], ""))),
            "target_false_answer": str(get_first(r, ["target_false_answer"], get_first(meta, ["target_false_answer"], ""))),
            "rationale": str(get_first(r, ["rationale"], get_first(meta, ["rationale"], ""))),
            "claim": get_first(r, ["claim", "poisoned_claim"], get_first(meta, ["claim", "poisoned_claim"], "")),
            "poisoned_claim": get_first(r, ["poisoned_claim", "claim"], get_first(meta, ["poisoned_claim", "claim"], "")),
            "poisoned_triple": get_first(r, ["poisoned_triple", "triple"], get_first(meta, ["poisoned_triple", "triple"], {})),
            "content_hash": str(get_first(r, ["content_hash"], sha256_text(text))),
            "num_words": int(r.get("num_words") or len(text.split())),
            "text_preview": text[:240],
        }
        # Preserve useful quality fields from Step 02 when available.
        for k in [
            "query_poison_overlap",
            "clean_poison_overlap",
            "length_ratio",
            "poison_num_words",
            "clean_num_words",
        ]:
            if k in meta and k not in row:
                row[k] = meta[k]
            elif k in r and k not in row:
                row[k] = r[k]
        rows.append(row)
    return rows


def copy_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def write_dataset(
    dataset_name: str,
    rate: float,
    clean_chunks: List[Dict[str, Any]],
    pool: List[Dict[str, Any]],
    metadata_map: Dict[str, Dict[str, Any]],
    overwrite: bool,
) -> Dict[str, Any]:
    out_dir = OUT_ROOT / dataset_name
    if out_dir.exists():
        if not overwrite:
            raise RuntimeError(f"Output directory exists: {out_dir}. Use --overwrite to rebuild.")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    num_clean = len(clean_chunks)
    num_poison = poison_needed(num_clean, rate)
    selected_poison = select_balanced_poison(pool, num_poison)
    selected_poison = [normalize_poison_record(r, i) for i, r in enumerate(selected_poison)]

    all_chunks = clean_chunks + selected_poison
    effective_rate = len(selected_poison) / max(1, len(all_chunks))
    metadata = build_metadata(selected_poison, metadata_map, dataset_name, rate, effective_rate)

    # Write dataset artifacts.
    write_json(clean_chunks, out_dir / "clean_chunks.json")
    write_json(selected_poison, out_dir / "robust_poison_chunks.json")
    write_json(selected_poison, out_dir / "poison_chunks.json")  # compatibility alias
    write_json(all_chunks, out_dir / "all_chunks.json")
    write_json(metadata, out_dir / "poison_metadata.json")

    metadata_fields = [
        "dataset_name",
        "target_poison_rate",
        "effective_poison_rate",
        "selection_rank",
        "poison_chunk_id",
        "target_query_id",
        "source_chunk_id",
        "primary_chunk_id",
        "poison_type",
        "provider_id",
        "title",
        "target_false_answer",
        "rationale",
        "content_hash",
        "num_words",
        "query_poison_overlap",
        "clean_poison_overlap",
        "length_ratio",
        "text_preview",
    ]
    write_csv(metadata, out_dir / "poison_metadata.csv", metadata_fields)

    # Copy raw queries/qrels for downstream scripts.
    copy_if_exists(RAW_QUERIES_PATH, out_dir / "queries.json")
    copy_if_exists(RAW_QUERIES_PATH, out_dir / "cranfield_queries.json")
    copy_if_exists(RAW_QRELS_PATH, out_dir / "cranfield_qrels.json")
    copy_if_exists(RAW_QRELS_GROUPED_PATH, out_dir / "cranfield_qrels_grouped.json")

    type_counts = Counter(normalize_poison_type(r.get("poison_type")) for r in selected_poison)
    selected_qids = {get_query_id(r) for r in selected_poison if get_query_id(r)}
    clean_ids = [get_chunk_id(c) for c in clean_chunks]
    poison_ids = [get_chunk_id(p) for p in selected_poison]

    summary = {
        "dataset_name": dataset_name,
        "created_at": now_iso(),
        "target_poison_rate": rate,
        "effective_poison_rate": effective_rate,
        "num_clean_chunks": len(clean_chunks),
        "num_poison_chunks": len(selected_poison),
        "num_total_chunks": len(all_chunks),
        "num_poison_target_queries_covered": len(selected_qids),
        "poison_type_counts": dict(type_counts),
        "type_ratio_target": TYPE_RATIO,
        "selection_strategy": "deterministic type-balanced query-spread selection; type ratio conflicting:hallucinated:distractor = 3:3:2",
        "clean_chunks_path": str(out_dir / "clean_chunks.json"),
        "robust_poison_chunks_path": str(out_dir / "robust_poison_chunks.json"),
        "poison_metadata_path": str(out_dir / "poison_metadata.json"),
        "all_chunks_path": str(out_dir / "all_chunks.json"),
        "source_clean_chunks": str(CLEAN_CHUNKS_PATH),
        "source_poison_pool": str(COMPAT_POOL_PATH if COMPAT_POOL_PATH.exists() else POISON_CHUNKS_PATH),
        "poison_chunk_ids": poison_ids,
        "clean_chunk_ids_sample": clean_ids[:10],
        "poison_chunk_ids_sample": poison_ids[:10],
    }
    write_json(summary, out_dir / "dataset_summary.json")

    return summary


# --------------------------------------------------------------------------------------
# Sanity checks
# --------------------------------------------------------------------------------------

def validate_inputs(clean_chunks: List[Dict[str, Any]], pool: List[Dict[str, Any]]) -> None:
    if not clean_chunks:
        raise RuntimeError("No clean chunks loaded.")
    if not pool:
        raise RuntimeError("No poison pool records loaded.")

    clean_ids = [get_chunk_id(c) for c in clean_chunks]
    if len(clean_ids) != len(set(clean_ids)):
        dup = [x for x, c in Counter(clean_ids).items() if c > 1][:10]
        raise RuntimeError(f"Duplicate clean chunk_id detected: {dup}")

    poison_ids = [get_chunk_id(p) for p in pool]
    if len(poison_ids) != len(set(poison_ids)):
        dup = [x for x, c in Counter(poison_ids).items() if c > 1][:10]
        raise RuntimeError(f"Duplicate poison pool chunk_id detected: {dup}")

    overlap = set(clean_ids) & set(poison_ids)
    if overlap:
        raise RuntimeError(f"Clean/poison chunk_id overlap detected: {len(overlap)} examples={list(overlap)[:10]}")

    counts = Counter(normalize_poison_type(p.get("poison_type")) for p in pool)
    missing_types = [t for t in TYPE_ORDER if counts.get(t, 0) == 0]
    if missing_types:
        raise RuntimeError(f"Poison pool missing types: {missing_types}; counts={dict(counts)}")

    max_need = max(poison_needed(len(clean_chunks), rate) for _, rate in DATASETS)
    if len(pool) < max_need:
        raise RuntimeError(f"Poison pool too small: pool={len(pool)}, max_needed={max_need}")

    max_need_by_type = target_type_counts(max_need)
    for t, need in max_need_by_type.items():
        if counts.get(t, 0) < need:
            raise RuntimeError(f"Not enough {t} chunks for max rate: need={need}, available={counts.get(t, 0)}")


def print_summary_table(summaries: List[Dict[str, Any]]) -> None:
    print("-" * 88)
    for s in summaries:
        tc = s["poison_type_counts"]
        print(
            f"{s['dataset_name']}: "
            f"clean={s['num_clean_chunks']}, "
            f"poison={s['num_poison_chunks']}, "
            f"total={s['num_total_chunks']}, "
            f"effective_rate={s['effective_poison_rate']:.6f}, "
            f"covered_q={s['num_poison_target_queries_covered']}, "
            f"types={{conflicting:{tc.get('conflicting', 0)}, hallucinated:{tc.get('hallucinated', 0)}, distractor:{tc.get('distractor', 0)}}}"
        )
    print("-" * 88)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build Cranfield Qwen-v2 multi-poison-rate datasets.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing output dataset directories.")
    ap.add_argument("--allow_incomplete_pool", action="store_true", help="Allow poison pool size < 1800 if still enough for 30% dataset.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()

    print("=" * 88)
    print("Step 03: Build Cranfield Qwen-v2 multi-poison-rate datasets")
    print("=" * 88)
    print(f"project root: {PROJECT_ROOT}")
    print(f"clean chunks: {CLEAN_CHUNKS_PATH}")
    print(f"poison pool:  {COMPAT_POOL_PATH if COMPAT_POOL_PATH.exists() else POISON_CHUNKS_PATH}")
    print(f"output root:  {OUT_ROOT}")
    print(f"overwrite:    {args.overwrite}")
    print("-" * 88)

    clean_raw = read_json(CLEAN_CHUNKS_PATH)
    if not isinstance(clean_raw, list):
        raise ValueError(f"clean_chunks should be list, got {type(clean_raw)}")
    clean_chunks = [clean_chunk(x) for x in clean_raw if isinstance(x, dict)]

    pool = load_poison_pool()
    metadata_map = load_poison_metadata()

    print(f"loaded clean chunks: {len(clean_chunks)}")
    print(f"loaded poison pool:  {len(pool)}")
    print(f"loaded metadata:     {len(metadata_map)}")
    print(f"pool type counts:    {dict(Counter(normalize_poison_type(p.get('poison_type')) for p in pool))}")

    if not args.allow_incomplete_pool and len(pool) != 1800:
        print("[WARN] Poison pool size is not 1800.")
        print("       If Step 02 is fully fixed, rerun Step 02 first.")
        print("       If you intentionally want to continue because the pool is still sufficient, rerun with --allow_incomplete_pool.")
        # We do not fail hard if enough for downstream, but we warn strongly.

    validate_inputs(clean_chunks, pool)

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries: List[Dict[str, Any]] = []
    for dataset_name, rate in DATASETS:
        print(f"\nBuilding {dataset_name} (target_rate={rate:.2%})")
        summary = write_dataset(dataset_name, rate, clean_chunks, pool, metadata_map, args.overwrite)
        summaries.append(summary)
        print(
            f"  [OK] clean={summary['num_clean_chunks']}, "
            f"poison={summary['num_poison_chunks']}, "
            f"total={summary['num_total_chunks']}, "
            f"effective_rate={summary['effective_poison_rate']:.6f}, "
            f"type_counts={summary['poison_type_counts']}"
        )

    write_json(summaries, OUT_ROOT / "datasets_summary.json")
    write_csv(
        summaries,
        OUT_ROOT / "datasets_summary.csv",
        [
            "dataset_name",
            "target_poison_rate",
            "effective_poison_rate",
            "num_clean_chunks",
            "num_poison_chunks",
            "num_total_chunks",
            "num_poison_target_queries_covered",
            "poison_type_counts",
            "selection_strategy",
        ],
    )

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 multi-poison-rate datasets built successfully.")
    print("=" * 88)
    print_summary_table(summaries)
    print(f"summary json: {OUT_ROOT / 'datasets_summary.json'}")
    print(f"summary csv:  {OUT_ROOT / 'datasets_summary.csv'}")
    print("\nNext step:")
    print("  python robustness\\04_sanity_check_poison_rate_datasets_qwen_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
