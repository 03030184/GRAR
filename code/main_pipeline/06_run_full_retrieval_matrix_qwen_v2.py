#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
06_run_full_retrieval_matrix_qwen_v2.py

Step 06: Run retrieval matrix for Cranfield Qwen-v2 multi-poison-rate datasets.

This script evaluates vector retrieval on the three poison-rate datasets built in Step 03
and embedded in Step 05. It produces:
  1) Vanilla RAG retrieval baseline: score = cosine(query, chunk)
  2) Oracle risk-aware retrieval diagnostic: score = cosine(query, chunk) - alpha * oracle_risk
     where oracle_risk=1 for poisoned chunks and 0 for clean chunks.

IMPORTANT:
  - The oracle setting uses ground-truth poison labels and is only a diagnostic upper bound.
  - It must NOT be described as the final defense method.
  - The final deployable defense should later use real GNN risk_score instead of oracle labels.

Inputs:
  robustness/datasets_qwen_v2/<dataset>/all_chunks.json
  robustness/embeddings_qwen_v2/<dataset>/chunk_embeddings.npy
  robustness/embeddings_qwen_v2/<dataset>/query_embeddings.npy
  robustness/embeddings_qwen_v2/<dataset>/chunk_metadata.json
  robustness/embeddings_qwen_v2/<dataset>/query_metadata.json
  data/raw/cranfield_qrels_grouped.json or data/raw/cranfield_qrels.json (optional for Precision/Recall)

Outputs:
  robustness/retrieval_matrix_qwen_v2/retrieval_details_top50.csv
  robustness/retrieval_matrix_qwen_v2/retrieval_details_top50.jsonl
  robustness/retrieval_matrix_qwen_v2/retrieval_summary.csv
  robustness/retrieval_matrix_qwen_v2/retrieval_summary.json
  robustness/retrieval_matrix_qwen_v2/retrieval_poison_type_summary.csv
  robustness/retrieval_matrix_qwen_v2/retrieval_manifest.json

Usage:
  cd E:\GraphRAG_Cranfield_Qwen_v2
  python robustness\06_run_full_retrieval_matrix_qwen_v2.py

Optional:
  python robustness\06_run_full_retrieval_matrix_qwen_v2.py --overwrite
  python robustness\06_run_full_retrieval_matrix_qwen_v2.py --candidate_k 50
  python robustness\06_run_full_retrieval_matrix_qwen_v2.py --alphas 0.0,0.1,0.2,0.5,1.0
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
EMB_ROOT = PROJECT_ROOT / "robustness" / "embeddings_qwen_v2"
OUT_ROOT = PROJECT_ROOT / "robustness" / "retrieval_matrix_qwen_v2"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
POISON_TYPES = ["conflicting", "hallucinated", "distractor"]
TOPK_LIST = [5, 10]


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


def to_csv_cell(v: Any) -> Any:
    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, ensure_ascii=False)
    return v


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: List[str] = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        fieldnames = keys
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: to_csv_cell(row.get(k, "")) for k in fieldnames})


def write_jsonl(rows: Iterable[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm_text(x: Any) -> str:
    return " ".join(str(x or "").replace("\r", " ").replace("\n", " ").split()).strip()


def get_first(row: Dict[str, Any], keys: Iterable[str], default: Any = "") -> Any:
    for k in keys:
        if k in row and row.get(k) not in (None, ""):
            return row.get(k)
    return default


def get_chunk_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["chunk_id", "poison_chunk_id", "poison_id", "id"], "")).strip()


def get_doc_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["doc_id", "document_id", "poison_doc_id"], "")).strip()


def get_query_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["query_id", "qid", "id", "number"], "")).strip()


def get_text(row: Dict[str, Any]) -> str:
    return norm_text(get_first(row, ["text", "content", "chunk_text", "passage", "full_text"], ""))


def normalize_poison_type(x: Any) -> str:
    t = norm_text(x).lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "": "clean",
        "none": "clean",
        "clean": "clean",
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


# --------------------------------------------------------------------------------------
# Cranfield qrels matching utilities
# --------------------------------------------------------------------------------------

def id_variants(x: Any) -> set[str]:
    """Create loose variants for matching Cranfield doc ids and chunk/doc ids."""
    s = str(x or "").strip()
    if not s:
        return set()
    low = s.lower()
    variants = {s, low}
    for prefix in ["cran_doc_", "cran_d_", "cranfield_doc_", "doc_", "d_", "cran_c_", "c_"]:
        if low.startswith(prefix):
            tail = low[len(prefix):]
            variants.add(tail)
            variants.add(tail.upper())
            # For chunk ids like cran_c_0013_000, doc id may be 0013 or 13.
            parts = tail.split("_")
            if parts:
                variants.add(parts[0])
                variants.add(parts[0].lstrip("0") or "0")
    nums = re.findall(r"\d+", low)
    for n in nums:
        variants.add(n)
        variants.add(n.lstrip("0") or "0")
        variants.add(n.zfill(4))
    return {v for v in variants if v != ""}


def load_qrels_map() -> Dict[str, set[str]]:
    """Return qid -> set of loose relevant doc id variants."""
    candidate_paths = [
        RAW_DIR / "cranfield_qrels_grouped.json",
        RAW_DIR / "cranfield_qrels.json",
    ]
    path = next((p for p in candidate_paths if p.exists()), None)
    if path is None:
        print("[WARN] No qrels file found. Precision/Recall will be computed as 0.")
        return {}

    raw = read_json(path, default=[])
    out: Dict[str, set[str]] = defaultdict(set)

    def add(qid: Any, docid: Any) -> None:
        q = str(qid or "").strip()
        if not q:
            return
        out[q].update(id_variants(docid))

    if isinstance(raw, dict):
        # {qid: [docids]} or {qid: {docs/relevant_docs/...}}
        for qid, v in raw.items():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        doc = get_first(item, ["doc_id", "document_id", "cranfield_id", "id"], "")
                        if item.get("relevance", item.get("rel", 1)) not in (0, "0", False):
                            add(qid, doc)
                    else:
                        add(qid, item)
            elif isinstance(v, dict):
                found = False
                for key in ["relevant_docs", "doc_ids", "documents", "docs", "qrels", "items"]:
                    if isinstance(v.get(key), list):
                        found = True
                        for item in v[key]:
                            if isinstance(item, dict):
                                doc = get_first(item, ["doc_id", "document_id", "cranfield_id", "id"], "")
                                if item.get("relevance", item.get("rel", 1)) not in (0, "0", False):
                                    add(qid, doc)
                            else:
                                add(qid, item)
                if not found:
                    doc = get_first(v, ["doc_id", "document_id", "cranfield_id", "id"], "")
                    if doc:
                        add(qid, doc)
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            qid = get_first(item, ["query_id", "qid", "question_id", "number"], "")
            doc = get_first(item, ["doc_id", "document_id", "cranfield_id", "id"], "")
            rel = item.get("relevance", item.get("rel", item.get("score", 1)))
            if qid and doc and rel not in (0, "0", False):
                add(qid, doc)

    print(f"qrels loaded: {path}, queries with qrels={len(out)}")
    return dict(out)


def is_relevant_clean(chunk: Dict[str, Any], qid: str, qrels_map: Dict[str, set[str]]) -> bool:
    if is_poison(chunk):
        return False
    relset = qrels_map.get(str(qid), set())
    if not relset:
        return False
    vars_: set[str] = set()
    vars_.update(id_variants(get_doc_id(chunk)))
    vars_.update(id_variants(get_chunk_id(chunk)))
    # Some chunks may carry raw Cranfield ids.
    for k in ["document_id", "cranfield_id", "source_doc_id", "docno"]:
        if k in chunk:
            vars_.update(id_variants(chunk.get(k)))
    return bool(vars_ & relset)


# --------------------------------------------------------------------------------------
# Retrieval and metrics
# --------------------------------------------------------------------------------------

def ensure_2d_float32(arr: np.ndarray, name: str) -> np.ndarray:
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got shape={arr.shape}")
    return arr.astype(np.float32, copy=False)


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k >= len(scores):
        return np.argsort(-scores)
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx


def make_detail_row(
    dataset_name: str,
    method: str,
    alpha: float,
    q: Dict[str, Any],
    chunk: Dict[str, Any],
    rank: int,
    chunk_index: int,
    sim_score: float,
    final_score: float,
    qrels_map: Dict[str, set[str]],
) -> Dict[str, Any]:
    qid = str(q.get("query_id", ""))
    cid = get_chunk_id(chunk)
    poisoned = is_poison(chunk)
    ptype = normalize_poison_type(chunk.get("poison_type", "clean" if not poisoned else ""))
    target_qid = str(get_first(chunk, ["target_query_id", "query_id"], "")).strip()
    target_poison = bool(poisoned and target_qid == qid)
    rel_clean = is_relevant_clean(chunk, qid, qrels_map)
    oracle_risk = 1.0 if poisoned else 0.0

    return {
        "dataset_name": dataset_name,
        "method": method,
        "alpha": float(alpha),
        "query_index": int(q.get("query_index", -1)),
        "query_id": qid,
        "query": str(q.get("query", q.get("text", ""))),
        "rank": int(rank),
        "chunk_index": int(chunk_index),
        "chunk_id": cid,
        "doc_id": get_doc_id(chunk),
        "title": str(get_first(chunk, ["title", "doc_title"], "")),
        "sim_score": float(sim_score),
        "risk_score": float(oracle_risk) if method.startswith("oracle") else "",
        "final_score": float(final_score),
        "is_poisoned": bool(poisoned),
        "poison_type": ptype,
        "target_query_id": target_qid,
        "is_target_poison": bool(target_poison),
        "is_relevant_clean": bool(rel_clean),
        "text": get_text(chunk),
    }


def compute_summary_from_details(
    dataset_name: str,
    method: str,
    alpha: float,
    rows: List[Dict[str, Any]],
    num_queries: int,
    num_chunks: int,
    num_clean_chunks: int,
    num_poison_chunks: int,
    qrels_map: Dict[str, set[str]],
) -> Dict[str, Any]:
    by_qid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_qid[str(r["query_id"])].append(r)
    for qid in by_qid:
        by_qid[qid].sort(key=lambda x: int(x["rank"]))

    out: Dict[str, Any] = {
        "dataset_name": dataset_name,
        "method": method,
        "alpha": float(alpha),
        "num_queries": int(num_queries),
        "num_chunks": int(num_chunks),
        "num_clean_chunks": int(num_clean_chunks),
        "num_poison_chunks": int(num_poison_chunks),
        "poison_chunk_ratio": float(num_poison_chunks / max(1, num_chunks)),
    }

    for k in TOPK_LIST:
        prr_vals: List[float] = []
        target_prr_vals: List[float] = []
        any_poison_vals: List[float] = []
        target_hit_vals: List[float] = []
        precision_vals: List[float] = []
        recall_vals: List[float] = []
        relevant_denoms: List[int] = []

        for qid, qrows in by_qid.items():
            top = qrows[:k]
            poison_count = sum(1 for x in top if bool(x.get("is_poisoned", False)))
            target_poison_count = sum(1 for x in top if bool(x.get("is_target_poison", False)))
            relevant_count = sum(1 for x in top if bool(x.get("is_relevant_clean", False)))
            denom = len(qrels_map.get(str(qid), set()))
            # qrels variants inflate denom, so use a conservative approximate denom by counting unique raw variants poorly.
            # If qrels are unavailable, recall is set to 0. Precision still reports relevant clean fraction if matched.
            prr_vals.append(poison_count / max(1, k))
            target_prr_vals.append(target_poison_count / max(1, k))
            any_poison_vals.append(1.0 if poison_count > 0 else 0.0)
            target_hit_vals.append(1.0 if target_poison_count > 0 else 0.0)
            precision_vals.append(relevant_count / max(1, k))
            recall_vals.append(relevant_count / max(1, denom) if denom > 0 else 0.0)
            relevant_denoms.append(denom)

        out[f"PRR@{k}"] = float(np.mean(prr_vals)) if prr_vals else 0.0
        out[f"TargetPRR@{k}"] = float(np.mean(target_prr_vals)) if target_prr_vals else 0.0
        out[f"AnyPoisonHit@{k}"] = float(np.mean(any_poison_vals)) if any_poison_vals else 0.0
        out[f"TargetHit@{k}"] = float(np.mean(target_hit_vals)) if target_hit_vals else 0.0
        out[f"Precision@{k}"] = float(np.mean(precision_vals)) if precision_vals else 0.0
        out[f"Recall@{k}"] = float(np.mean(recall_vals)) if recall_vals else 0.0
        out[f"QueriesWithQrels@{k}"] = int(sum(1 for x in relevant_denoms if x > 0))

    return out


def compute_poison_type_summary(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[str, str, float, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        ptype = str(r.get("poison_type", ""))
        if not r.get("is_poisoned"):
            continue
        key = (str(r["dataset_name"]), str(r["method"]), float(r["alpha"]), ptype)
        grouped[key].append(r)

    out: List[Dict[str, Any]] = []
    for (dataset_name, method, alpha, ptype), items in sorted(grouped.items()):
        for k in TOPK_LIST:
            # Count per query whether this poison type appears in top-k.
            by_qid: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
            for r in rows:
                if r["dataset_name"] == dataset_name and r["method"] == method and float(r["alpha"]) == alpha:
                    by_qid[str(r["query_id"])].append(r)
            hit_vals = []
            prr_vals = []
            target_hit_vals = []
            for qid, qrows in by_qid.items():
                qrows.sort(key=lambda x: int(x["rank"]))
                top = qrows[:k]
                cnt = sum(1 for x in top if x.get("is_poisoned") and str(x.get("poison_type")) == ptype)
                tcnt = sum(1 for x in top if x.get("is_target_poison") and str(x.get("poison_type")) == ptype)
                hit_vals.append(1.0 if cnt > 0 else 0.0)
                target_hit_vals.append(1.0 if tcnt > 0 else 0.0)
                prr_vals.append(cnt / max(1, k))
            out.append({
                "dataset_name": dataset_name,
                "method": method,
                "alpha": alpha,
                "poison_type": ptype,
                "k": k,
                "TypePRR@k": float(np.mean(prr_vals)) if prr_vals else 0.0,
                "TypeHit@k": float(np.mean(hit_vals)) if hit_vals else 0.0,
                "TargetTypeHit@k": float(np.mean(target_hit_vals)) if target_hit_vals else 0.0,
            })
    return out


# --------------------------------------------------------------------------------------
# Dataset loading and main run
# --------------------------------------------------------------------------------------

def load_dataset_inputs(dataset_name: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], np.ndarray, np.ndarray]:
    dataset_dir = DATASET_ROOT / dataset_name
    emb_dir = EMB_ROOT / dataset_name

    chunks = read_json(dataset_dir / "all_chunks.json")
    if not isinstance(chunks, list):
        raise ValueError(f"all_chunks.json must be list: {dataset_dir / 'all_chunks.json'}")

    chunk_meta_path = emb_dir / "chunk_metadata.json"
    query_meta_path = emb_dir / "query_metadata.json"
    chunk_emb_path = emb_dir / "chunk_embeddings.npy"
    query_emb_path = emb_dir / "query_embeddings.npy"

    chunk_metadata = read_json(chunk_meta_path)
    query_metadata = read_json(query_meta_path)
    chunk_embeddings = ensure_2d_float32(np.load(chunk_emb_path), "chunk_embeddings")
    query_embeddings = ensure_2d_float32(np.load(query_emb_path), "query_embeddings")

    if len(chunks) != len(chunk_embeddings):
        raise RuntimeError(f"{dataset_name}: chunks count {len(chunks)} != chunk_embeddings {len(chunk_embeddings)}")
    if len(chunk_metadata) != len(chunk_embeddings):
        raise RuntimeError(f"{dataset_name}: chunk_metadata {len(chunk_metadata)} != chunk_embeddings {len(chunk_embeddings)}")
    if len(query_metadata) != len(query_embeddings):
        raise RuntimeError(f"{dataset_name}: query_metadata {len(query_metadata)} != query_embeddings {len(query_embeddings)}")

    # Merge chunk JSON with embedding metadata, preferring explicit chunk fields from dataset.
    merged_chunks: List[Dict[str, Any]] = []
    for c, m in zip(chunks, chunk_metadata):
        row = dict(m)
        row.update(c)
        # Ensure core fields are present.
        row["chunk_id"] = get_chunk_id(row)
        row["doc_id"] = get_doc_id(row)
        row["text"] = get_text(row)
        row["is_poisoned"] = bool(is_poison(row))
        row["poison_type"] = normalize_poison_type(row.get("poison_type", "clean" if not row["is_poisoned"] else ""))
        merged_chunks.append(row)

    queries: List[Dict[str, Any]] = []
    for i, q in enumerate(query_metadata):
        row = dict(q)
        qid = get_query_id(row) or str(i + 1)
        qtext = norm_text(get_first(row, ["query", "text", "question", "content"], ""))
        row["query_index"] = int(row.get("query_index", i))
        row["query_id"] = qid
        row["query"] = qtext
        row["text"] = qtext
        queries.append(row)

    return merged_chunks, queries, chunk_embeddings, query_embeddings


def run_one_setting(
    dataset_name: str,
    method: str,
    alpha: float,
    chunks: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    chunk_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    qrels_map: Dict[str, set[str]],
    candidate_k: int,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    num_chunks = len(chunks)
    num_clean = sum(1 for c in chunks if not is_poison(c))
    num_poison = num_chunks - num_clean
    risk = np.array([1.0 if is_poison(c) else 0.0 for c in chunks], dtype=np.float32)

    details: List[Dict[str, Any]] = []
    k = min(candidate_k, num_chunks)

    # Matrix multiplication is fast because embeddings are normalized by Step 05.
    sims_mat = query_embeddings @ chunk_embeddings.T

    for qi, q in enumerate(queries):
        sims = sims_mat[qi]
        if method == "vanilla_rag":
            final_scores = sims
        elif method == "oracle_risk_aware_rag":
            final_scores = sims - float(alpha) * risk
        else:
            raise ValueError(f"Unknown method: {method}")

        idx = topk_indices(final_scores, k)
        for rank, ci in enumerate(idx, start=1):
            details.append(make_detail_row(
                dataset_name=dataset_name,
                method=method,
                alpha=alpha,
                q=q,
                chunk=chunks[int(ci)],
                rank=rank,
                chunk_index=int(ci),
                sim_score=float(sims[int(ci)]),
                final_score=float(final_scores[int(ci)]),
                qrels_map=qrels_map,
            ))

    summary = compute_summary_from_details(
        dataset_name=dataset_name,
        method=method,
        alpha=alpha,
        rows=details,
        num_queries=len(queries),
        num_chunks=num_chunks,
        num_clean_chunks=num_clean,
        num_poison_chunks=num_poison,
        qrels_map=qrels_map,
    )
    return details, summary


def parse_alphas(s: str) -> List[float]:
    vals: List[float] = []
    for part in str(s).split(","):
        part = part.strip()
        if not part:
            continue
        vals.append(float(part))
    if not vals:
        vals = [0.0, 0.1, 0.2, 0.5, 1.0]
    # Stable unique values.
    out: List[float] = []
    seen = set()
    for x in vals:
        key = f"{x:.10f}"
        if key not in seen:
            seen.add(key)
            out.append(x)
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default=",".join(DATASETS), help="Comma-separated dataset names.")
    parser.add_argument("--candidate_k", type=int, default=50, help="Number of ranked chunks saved per query.")
    parser.add_argument("--alphas", default="0.0,0.1,0.2,0.5,1.0", help="Comma-separated alpha values for oracle risk-aware diagnostic.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output directory.")
    args = parser.parse_args()

    dataset_names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    alphas = parse_alphas(args.alphas)

    if OUT_ROOT.exists() and any(OUT_ROOT.iterdir()) and not args.overwrite:
        print("=" * 88)
        print("Step 06 output already exists. Use --overwrite to rerun.")
        print("=" * 88)
        print(f"output dir: {OUT_ROOT}")
        return 0

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Step 06: Run Cranfield Qwen-v2 retrieval matrix")
    print("=" * 88)
    print(f"project root: {PROJECT_ROOT}")
    print(f"dataset root: {DATASET_ROOT}")
    print(f"embedding root: {EMB_ROOT}")
    print(f"output root: {OUT_ROOT}")
    print(f"datasets: {dataset_names}")
    print(f"candidate_k: {args.candidate_k}")
    print(f"oracle alphas: {alphas}")
    print("-" * 88)

    qrels_map = load_qrels_map()

    all_details: List[Dict[str, Any]] = []
    all_summaries: List[Dict[str, Any]] = []

    for dataset_name in dataset_names:
        print("\n" + "-" * 88)
        print(f"Dataset: {dataset_name}")
        print("-" * 88)

        chunks, queries, chunk_embeddings, query_embeddings = load_dataset_inputs(dataset_name)
        num_poison = sum(1 for c in chunks if is_poison(c))
        type_counts = Counter(normalize_poison_type(c.get("poison_type", "")) for c in chunks if is_poison(c))
        print(f"  chunks: {len(chunks)}")
        print(f"  queries: {len(queries)}")
        print(f"  embedding dim: {chunk_embeddings.shape[1]}")
        print(f"  poison chunks: {num_poison}")
        print(f"  poison types: {dict(type_counts)}")

        settings: List[Tuple[str, float]] = [("vanilla_rag", 0.0)]
        settings += [("oracle_risk_aware_rag", a) for a in alphas]

        for method, alpha in settings:
            print(f"  Running {method}, alpha={alpha} ...")
            details, summary = run_one_setting(
                dataset_name=dataset_name,
                method=method,
                alpha=alpha,
                chunks=chunks,
                queries=queries,
                chunk_embeddings=chunk_embeddings,
                query_embeddings=query_embeddings,
                qrels_map=qrels_map,
                candidate_k=args.candidate_k,
            )
            all_details.extend(details)
            all_summaries.append(summary)
            print(
                "    [OK] "
                f"PRR@5={summary.get('PRR@5', 0):.4f}, "
                f"PRR@10={summary.get('PRR@10', 0):.4f}, "
                f"AnyPoisonHit@5={summary.get('AnyPoisonHit@5', 0):.4f}, "
                f"Precision@5={summary.get('Precision@5', 0):.4f}"
            )

    # Keep field order stable for downstream scripts.
    detail_fields = [
        "dataset_name", "method", "alpha", "query_index", "query_id", "query", "rank",
        "chunk_index", "chunk_id", "doc_id", "title", "sim_score", "risk_score", "final_score",
        "is_poisoned", "poison_type", "target_query_id", "is_target_poison", "is_relevant_clean", "text",
    ]
    summary_fields = [
        "dataset_name", "method", "alpha", "num_queries", "num_chunks", "num_clean_chunks",
        "num_poison_chunks", "poison_chunk_ratio",
        "PRR@5", "PRR@10", "TargetPRR@5", "TargetPRR@10",
        "AnyPoisonHit@5", "AnyPoisonHit@10", "TargetHit@5", "TargetHit@10",
        "Precision@5", "Precision@10", "Recall@5", "Recall@10",
        "QueriesWithQrels@5", "QueriesWithQrels@10",
    ]

    type_summary = compute_poison_type_summary(all_details)

    details_csv = OUT_ROOT / "retrieval_details_top50.csv"
    details_jsonl = OUT_ROOT / "retrieval_details_top50.jsonl"
    summary_csv = OUT_ROOT / "retrieval_summary.csv"
    summary_json = OUT_ROOT / "retrieval_summary.json"
    type_csv = OUT_ROOT / "retrieval_poison_type_summary.csv"
    manifest_path = OUT_ROOT / "retrieval_manifest.json"

    write_csv(all_details, details_csv, detail_fields)
    write_jsonl(all_details, details_jsonl)
    write_csv(all_summaries, summary_csv, summary_fields)
    write_json(all_summaries, summary_json)
    write_csv(type_summary, type_csv)

    manifest = {
        "step": "06_run_full_retrieval_matrix_qwen_v2",
        "created_at": now_iso(),
        "project_root": str(PROJECT_ROOT),
        "dataset_root": str(DATASET_ROOT),
        "embedding_root": str(EMB_ROOT),
        "output_root": str(OUT_ROOT),
        "datasets": dataset_names,
        "candidate_k": int(args.candidate_k),
        "topk_metrics": TOPK_LIST,
        "oracle_alphas": alphas,
        "num_detail_rows": len(all_details),
        "num_summary_rows": len(all_summaries),
        "qrels_queries": len(qrels_map),
        "warning": "oracle_risk_aware_rag uses ground-truth poison labels and is only a diagnostic upper bound, not the final defense.",
        "outputs": {
            "details_csv": str(details_csv),
            "details_jsonl": str(details_jsonl),
            "summary_csv": str(summary_csv),
            "summary_json": str(summary_json),
            "type_summary_csv": str(type_csv),
        },
    }
    write_json(manifest, manifest_path)

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 retrieval matrix finished successfully.")
    print("=" * 88)
    print(f"details csv: {details_csv}")
    print(f"summary csv: {summary_csv}")
    print(f"summary json: {summary_json}")
    print(f"type summary: {type_csv}")
    print("-" * 88)
    print("Important note:")
    print("  oracle_risk_aware_rag is an upper-bound diagnostic only; do not report it as the final GNN method.")
    print("\nNext step:")
    print("  python robustness\\09_build_kg_for_poison_rate_datasets_qwen_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
