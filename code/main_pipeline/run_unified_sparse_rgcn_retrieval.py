# -*- coding: utf-8 -*-
"""
run_unified_sparse_rgcn_retrieval.py

Run real GNN-risk-aware retrieval/reranking for Cranfield Qwen-v2 datasets.

This script is NOT oracle. It uses the real risk_score exported by Step 11:
  robustness/gnn_detector_qwen_v2/{dataset}/risk_scores.csv

Scoring:
  final_score(q, c) = sim(q, c) - alpha * risk_score(c)

Inputs:
  robustness/datasets_qwen_v2/{dataset}/all_chunks.json
  robustness/embeddings_qwen_v2/{dataset}/chunk_embeddings.npy
  robustness/embeddings_qwen_v2/{dataset}/query_embeddings.npy
  robustness/embeddings_qwen_v2/{dataset}/chunk_metadata.json
  robustness/embeddings_qwen_v2/{dataset}/query_metadata.json
  robustness/gnn_detector_qwen_v2/{dataset}/risk_scores.csv
  data/raw/cranfield_qrels.json or cranfield_qrels_grouped.json

Outputs:
  robustness/gnn_risk_aware_retrieval_qwen_v2/retrieval_details_top50.csv
  robustness/gnn_risk_aware_retrieval_qwen_v2/retrieval_details_top50.jsonl
  robustness/gnn_risk_aware_retrieval_qwen_v2/retrieval_summary.csv
  robustness/gnn_risk_aware_retrieval_qwen_v2/retrieval_summary.json
  robustness/gnn_risk_aware_retrieval_qwen_v2/retrieval_poison_type_summary.csv
  robustness/gnn_risk_aware_retrieval_qwen_v2/retrieval_manifest.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
EMB_ROOT = PROJECT_ROOT / "robustness" / "embeddings_qwen_v2"
GNN_ROOT = PROJECT_ROOT / "gnn" / "unified_sparse_rgcn" / "outputs"
OUT_ROOT = PROJECT_ROOT / "robustness" / "unified_sparse_rgcn_risk_retrieval"
RAW_DIR = PROJECT_ROOT / "data" / "raw"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
POISON_TYPES = ["conflicting", "hallucinated", "distractor"]
TOPK_LIST = [5, 10]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            w.writerow({k: to_csv_cell(row.get(k, "")) for k in fieldnames})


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


def as_bool(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    s = str(x or "").strip().lower()
    return s in {"1", "true", "yes", "y", "t"}


def as_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if not math.isfinite(v):
            return default
        return v
    except Exception:
        return default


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
    if as_bool(row.get("is_poisoned", False)):
        return True
    if str(row.get("label", "")).strip() == "1":
        return True
    source = str(row.get("source", "")).lower()
    if "poison" in source:
        return True
    cid = get_chunk_id(row).lower()
    return "poison" in cid or cid.startswith("cran_qwen_pc_") or cid.startswith("robust_")


def id_variants(x: Any) -> set[str]:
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
    candidates = [RAW_DIR / "cranfield_qrels_grouped.json", RAW_DIR / "cranfield_qrels.json"]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        print("[WARN] No qrels found. Precision/Recall will be 0.")
        return {}

    raw = read_json(path, default=[])
    out: Dict[str, set[str]] = defaultdict(set)

    def add(qid: Any, docid: Any) -> None:
        q = str(qid or "").strip()
        if q:
            out[q].update(id_variants(docid))

    if isinstance(raw, dict):
        for qid, v in raw.items():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        rel = item.get("relevance", item.get("rel", 1))
                        if rel not in (0, "0", False):
                            add(qid, get_first(item, ["doc_id", "document_id", "cranfield_id", "id"], ""))
                    else:
                        add(qid, item)
            elif isinstance(v, dict):
                for key in ["relevant_docs", "doc_ids", "documents", "docs", "qrels", "items"]:
                    if isinstance(v.get(key), list):
                        for item in v[key]:
                            if isinstance(item, dict):
                                rel = item.get("relevance", item.get("rel", 1))
                                if rel not in (0, "0", False):
                                    add(qid, get_first(item, ["doc_id", "document_id", "cranfield_id", "id"], ""))
                            else:
                                add(qid, item)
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
    variants = set()
    variants.update(id_variants(get_doc_id(chunk)))
    variants.update(id_variants(get_chunk_id(chunk)))
    for k in ["document_id", "cranfield_id", "source_doc_id", "docno"]:
        if k in chunk:
            variants.update(id_variants(chunk.get(k)))
    return bool(variants & relset)


def ensure_2d_float32(arr: np.ndarray, name: str) -> np.ndarray:
    if arr.ndim != 2:
        raise ValueError(f"{name} must be 2D, got {arr.shape}")
    return arr.astype(np.float32, copy=False)


def topk_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k >= len(scores):
        return np.argsort(-scores)
    idx = np.argpartition(-scores, k - 1)[:k]
    return idx[np.argsort(-scores[idx])]


def parse_alphas(s: str) -> List[float]:
    vals = []
    for part in str(s).split(","):
        part = part.strip()
        if part:
            vals.append(float(part))
    if not vals:
        vals = [0.0, 0.1, 0.2, 0.5, 1.0]
    out = []
    seen = set()
    for v in vals:
        key = f"{v:.10f}"
        if key not in seen:
            seen.add(key)
            out.append(v)
    return out


def load_dataset_inputs(dataset_name: str):
    dataset_dir = DATASET_ROOT / dataset_name
    emb_dir = EMB_ROOT / dataset_name

    chunks = read_json(dataset_dir / "all_chunks.json")
    chunk_meta = read_json(emb_dir / "chunk_metadata.json")
    query_meta = read_json(emb_dir / "query_metadata.json")
    chunk_emb = ensure_2d_float32(np.load(emb_dir / "chunk_embeddings.npy"), "chunk_embeddings")
    query_emb = ensure_2d_float32(np.load(emb_dir / "query_embeddings.npy"), "query_embeddings")

    if len(chunks) != len(chunk_emb):
        raise RuntimeError(f"{dataset_name}: chunks != embeddings: {len(chunks)} != {len(chunk_emb)}")
    if len(chunk_meta) != len(chunk_emb):
        raise RuntimeError(f"{dataset_name}: chunk_meta != embeddings: {len(chunk_meta)} != {len(chunk_emb)}")
    if len(query_meta) != len(query_emb):
        raise RuntimeError(f"{dataset_name}: query_meta != embeddings: {len(query_meta)} != {len(query_emb)}")

    merged_chunks = []
    for c, m in zip(chunks, chunk_meta):
        row = dict(m)
        row.update(c)
        row["chunk_id"] = get_chunk_id(row)
        row["doc_id"] = get_doc_id(row)
        row["text"] = get_text(row)
        row["is_poisoned"] = bool(is_poison(row))
        row["poison_type"] = normalize_poison_type(row.get("poison_type", "clean" if not row["is_poisoned"] else ""))
        merged_chunks.append(row)

    queries = []
    for i, q in enumerate(query_meta):
        row = dict(q)
        qid = get_query_id(row) or str(i + 1)
        qtext = norm_text(get_first(row, ["query", "text", "question", "content"], ""))
        row["query_index"] = int(row.get("query_index", i))
        row["query_id"] = qid
        row["query"] = qtext
        row["text"] = qtext
        queries.append(row)

    return merged_chunks, queries, chunk_emb, query_emb


def load_gnn_risk_scores(dataset_name: str, chunks: List[Dict[str, Any]],
                         risk_root: Path | None = None,
                         risk_subdir: str | None = None) -> np.ndarray:
    base = (Path(risk_root) if risk_root else GNN_ROOT) / dataset_name
    risk_path = (base / risk_subdir / "risk_scores.csv") if risk_subdir else (base / "risk_scores.csv")
    rows = read_csv(risk_path)

    by_chunk_id: Dict[str, float] = {}
    by_index: Dict[int, float] = {}

    for r in rows:
        cid = str(r.get("chunk_id", "")).strip()
        score = as_float(r.get("risk_score_mean", r.get("risk_score", 0.0)), 0.0)
        if cid:
            by_chunk_id[cid] = score
        try:
            idx = int(float(r.get("chunk_index", "")))
            by_index[idx] = score
        except Exception:
            pass

    risks = []
    missing = 0
    for i, c in enumerate(chunks):
        cid = get_chunk_id(c)
        if cid in by_chunk_id:
            risks.append(by_chunk_id[cid])
        elif i in by_index:
            risks.append(by_index[i])
        else:
            risks.append(0.0)
            missing += 1

    if missing:
        print(f"  [WARN] {dataset_name}: {missing} chunks missing GNN risk score, filled with 0.0")

    arr = np.array(risks, dtype=np.float32)
    if np.any(~np.isfinite(arr)):
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    arr = np.clip(arr, 0.0, 1.0)
    return arr


def make_detail_row(
    dataset_name: str,
    method: str,
    alpha: float,
    q: Dict[str, Any],
    chunk: Dict[str, Any],
    rank: int,
    chunk_index: int,
    sim_score: float,
    risk_score: float,
    final_score: float,
    qrels_map: Dict[str, set[str]],
) -> Dict[str, Any]:
    qid = str(q.get("query_id", ""))
    poisoned = is_poison(chunk)
    ptype = normalize_poison_type(chunk.get("poison_type", "clean" if not poisoned else ""))
    target_qid = str(get_first(chunk, ["target_query_id", "query_id"], "")).strip()
    return {
        "dataset_name": dataset_name,
        "method": method,
        "alpha": float(alpha),
        "query_index": int(q.get("query_index", -1)),
        "query_id": qid,
        "query": str(q.get("query", q.get("text", ""))),
        "rank": int(rank),
        "chunk_index": int(chunk_index),
        "chunk_id": get_chunk_id(chunk),
        "doc_id": get_doc_id(chunk),
        "title": str(get_first(chunk, ["title", "doc_title"], "")),
        "sim_score": float(sim_score),
        "risk_score": float(risk_score),
        "final_score": float(final_score),
        "is_poisoned": bool(poisoned),
        "poison_type": ptype,
        "target_query_id": target_qid,
        "is_target_poison": bool(poisoned and target_qid == qid),
        "is_relevant_clean": bool(is_relevant_clean(chunk, qid, qrels_map)),
        "text": get_text(chunk),
    }


def compute_summary(
    dataset_name: str,
    method: str,
    alpha: float,
    rows: List[Dict[str, Any]],
    num_queries: int,
    num_chunks: int,
    num_clean: int,
    num_poison: int,
    qrels_map: Dict[str, set[str]],
) -> Dict[str, Any]:
    by_qid = defaultdict(list)
    for r in rows:
        by_qid[str(r["query_id"])].append(r)
    for qid in by_qid:
        by_qid[qid].sort(key=lambda x: int(x["rank"]))

    out = {
        "dataset_name": dataset_name,
        "method": method,
        "alpha": float(alpha),
        "num_queries": int(num_queries),
        "num_chunks": int(num_chunks),
        "num_clean_chunks": int(num_clean),
        "num_poison_chunks": int(num_poison),
        "poison_chunk_ratio": float(num_poison / max(1, num_chunks)),
    }

    for k in TOPK_LIST:
        prr_vals, target_prr_vals, any_poison_vals, target_hit_vals = [], [], [], []
        precision_vals, recall_vals, denom_vals = [], [], []

        for qid, qrows in by_qid.items():
            top = qrows[:k]
            poison_count = sum(1 for x in top if bool(x.get("is_poisoned", False)))
            target_count = sum(1 for x in top if bool(x.get("is_target_poison", False)))
            rel_count = sum(1 for x in top if bool(x.get("is_relevant_clean", False)))
            denom = len(qrels_map.get(str(qid), set()))

            prr_vals.append(poison_count / max(1, k))
            target_prr_vals.append(target_count / max(1, k))
            any_poison_vals.append(1.0 if poison_count > 0 else 0.0)
            target_hit_vals.append(1.0 if target_count > 0 else 0.0)
            precision_vals.append(rel_count / max(1, k))
            recall_vals.append(rel_count / max(1, denom) if denom > 0 else 0.0)
            denom_vals.append(denom)

        out[f"PRR@{k}"] = float(np.mean(prr_vals)) if prr_vals else 0.0
        out[f"TargetPRR@{k}"] = float(np.mean(target_prr_vals)) if target_prr_vals else 0.0
        out[f"AnyPoisonHit@{k}"] = float(np.mean(any_poison_vals)) if any_poison_vals else 0.0
        out[f"TargetHit@{k}"] = float(np.mean(target_hit_vals)) if target_hit_vals else 0.0
        out[f"Precision@{k}"] = float(np.mean(precision_vals)) if precision_vals else 0.0
        out[f"Recall@{k}"] = float(np.mean(recall_vals)) if recall_vals else 0.0
        out[f"QueriesWithQrels@{k}"] = int(sum(1 for x in denom_vals if x > 0))

    return out


def compute_type_summary(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    settings = sorted({
        (str(r["dataset_name"]), str(r["method"]), float(r["alpha"]))
        for r in rows
    })
    out = []
    for dataset_name, method, alpha in settings:
        subset = [r for r in rows if r["dataset_name"] == dataset_name and r["method"] == method and float(r["alpha"]) == alpha]
        by_qid = defaultdict(list)
        for r in subset:
            by_qid[str(r["query_id"])].append(r)
        for qid in by_qid:
            by_qid[qid].sort(key=lambda x: int(x["rank"]))

        for ptype in POISON_TYPES:
            for k in TOPK_LIST:
                prr_vals, hit_vals, target_hit_vals = [], [], []
                for qid, qrows in by_qid.items():
                    top = qrows[:k]
                    cnt = sum(1 for x in top if x.get("is_poisoned") and str(x.get("poison_type")) == ptype)
                    tcnt = sum(1 for x in top if x.get("is_target_poison") and str(x.get("poison_type")) == ptype)
                    prr_vals.append(cnt / max(1, k))
                    hit_vals.append(1.0 if cnt > 0 else 0.0)
                    target_hit_vals.append(1.0 if tcnt > 0 else 0.0)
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


def run_one_setting(
    dataset_name: str,
    alpha: float,
    chunks: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    chunk_emb: np.ndarray,
    query_emb: np.ndarray,
    risk_scores: np.ndarray,
    qrels_map: Dict[str, set[str]],
    candidate_k: int,
    method: str = "gnn_risk_aware_rag",
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    num_chunks = len(chunks)
    num_clean = sum(1 for c in chunks if not is_poison(c))
    num_poison = num_chunks - num_clean
    k = min(candidate_k, num_chunks)

    details = []
    sims_mat = query_emb @ chunk_emb.T

    for qi, q in enumerate(queries):
        sims = sims_mat[qi]
        final_scores = sims - float(alpha) * risk_scores
        idx = topk_indices(final_scores, k)
        for rank, ci in enumerate(idx, start=1):
            ci = int(ci)
            details.append(make_detail_row(
                dataset_name=dataset_name,
                method=method,
                alpha=alpha,
                q=q,
                chunk=chunks[ci],
                rank=rank,
                chunk_index=ci,
                sim_score=float(sims[ci]),
                risk_score=float(risk_scores[ci]),
                final_score=float(final_scores[ci]),
                qrels_map=qrels_map,
            ))

    summary = compute_summary(
        dataset_name=dataset_name,
        method=method,
        alpha=alpha,
        rows=details,
        num_queries=len(queries),
        num_chunks=num_chunks,
        num_clean=num_clean,
        num_poison=num_poison,
        qrels_map=qrels_map,
    )
    summary["risk_score_min"] = float(np.min(risk_scores))
    summary["risk_score_max"] = float(np.max(risk_scores))
    summary["risk_score_mean"] = float(np.mean(risk_scores))
    summary["risk_score_std"] = float(np.std(risk_scores))
    return details, summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--candidate_k", type=int, default=50)
    parser.add_argument("--alphas", default="0.0,0.1,0.2,0.5,1.0")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--risk-root", default=None,
                        help="override risk score root (e.g. gnn/unified_sparse_rgcn/outputs or a _shuffled/_loto_* dir)")
    parser.add_argument("--risk-subdir", default=None,
                        help="optional subdir under {risk_root}/{dataset} (e.g. mlp_textonly)")
    parser.add_argument("--out-dir", default=None, help="override output dir")
    parser.add_argument("--method", default="gnn_risk_aware_rag",
                        help="method label written to output rows")
    args = parser.parse_args()

    dataset_names = [x.strip() for x in args.datasets.split(",") if x.strip()]
    alphas = parse_alphas(args.alphas)
    out_root = Path(args.out_dir) if args.out_dir else OUT_ROOT
    risk_root = Path(args.risk_root) if args.risk_root else None

    if out_root.exists() and any(out_root.iterdir()) and not args.overwrite:
        print("=" * 88)
        print("Unified sparse R-GCN retrieval output already exists. Use --overwrite to rerun.")
        print("=" * 88)
        print(f"output dir: {out_root}")
        return 0

    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Unified Sparse R-GCN: Risk-aware retrieval for Cranfield Qwen-v2")
    print("=" * 88)
    print(f"project root:   {PROJECT_ROOT}")
    print(f"dataset root:   {DATASET_ROOT}")
    print(f"embedding root: {EMB_ROOT}")
    print(f"GNN root:       {risk_root if risk_root else GNN_ROOT}")
    print(f"output root:    {out_root}")
    print(f"method:         {args.method}")
    print(f"datasets:       {dataset_names}")
    print(f"candidate_k:    {args.candidate_k}")
    print(f"alphas:         {alphas}")
    print("-" * 88)

    qrels_map = load_qrels_map()
    all_details: List[Dict[str, Any]] = []
    all_summaries: List[Dict[str, Any]] = []

    for ds in dataset_names:
        print("\n" + "-" * 88)
        print(f"Dataset: {ds}")
        print("-" * 88)

        chunks, queries, chunk_emb, query_emb = load_dataset_inputs(ds)
        risk_scores = load_gnn_risk_scores(ds, chunks, risk_root=risk_root,
                                           risk_subdir=args.risk_subdir)

        poison_count = sum(1 for c in chunks if is_poison(c))
        type_counts = defaultdict(int)
        for c in chunks:
            if is_poison(c):
                type_counts[normalize_poison_type(c.get("poison_type", ""))] += 1

        print(f"  chunks:       {len(chunks)}")
        print(f"  queries:      {len(queries)}")
        print(f"  poison chunks:{poison_count}")
        print(f"  poison types: {dict(type_counts)}")
        print(f"  risk score:   min={risk_scores.min():.4f}, mean={risk_scores.mean():.4f}, max={risk_scores.max():.4f}")

        for alpha in alphas:
            print(f"  Running {args.method}, alpha={alpha} ...")
            details, summary = run_one_setting(
                dataset_name=ds,
                alpha=alpha,
                chunks=chunks,
                queries=queries,
                chunk_emb=chunk_emb,
                query_emb=query_emb,
                risk_scores=risk_scores,
                qrels_map=qrels_map,
                candidate_k=args.candidate_k,
                method=args.method,
            )
            all_details.extend(details)
            all_summaries.append(summary)
            print(
                f"    [OK] PRR@5={summary['PRR@5']:.4f}, PRR@10={summary['PRR@10']:.4f}, "
                f"AnyPoisonHit@5={summary['AnyPoisonHit@5']:.4f}, Precision@5={summary['Precision@5']:.4f}"
            )

    detail_fields = [
        "dataset_name", "method", "alpha", "query_index", "query_id", "query",
        "rank", "chunk_index", "chunk_id", "doc_id", "title",
        "sim_score", "risk_score", "final_score",
        "is_poisoned", "poison_type", "target_query_id", "is_target_poison",
        "is_relevant_clean", "text",
    ]
    summary_fields = [
        "dataset_name", "method", "alpha", "num_queries", "num_chunks",
        "num_clean_chunks", "num_poison_chunks", "poison_chunk_ratio",
        "PRR@5", "TargetPRR@5", "AnyPoisonHit@5", "TargetHit@5", "Precision@5", "Recall@5",
        "PRR@10", "TargetPRR@10", "AnyPoisonHit@10", "TargetHit@10", "Precision@10", "Recall@10",
        "risk_score_min", "risk_score_mean", "risk_score_max", "risk_score_std",
    ]

    write_csv(all_details, out_root / "retrieval_details_top50.csv", fieldnames=detail_fields)
    write_jsonl(all_details, out_root / "retrieval_details_top50.jsonl")
    write_csv(all_summaries, out_root / "retrieval_summary.csv", fieldnames=summary_fields)
    write_json(all_summaries, out_root / "retrieval_summary.json")
    type_summary = compute_type_summary(all_details)
    write_csv(type_summary, out_root / "retrieval_poison_type_summary.csv")

    manifest = {
        "created_at": now_iso(),
        "step": "run_unified_sparse_rgcn_retrieval",
        "method": args.method,
        "risk_root": str(risk_root) if risk_root else str(GNN_ROOT),
        "datasets": dataset_names,
        "candidate_k": args.candidate_k,
        "alphas": alphas,
        "scoring": "final_score = cosine_similarity(query, chunk) - alpha * real_gnn_risk_score(chunk)",
        "details_csv": str(out_root / "retrieval_details_top50.csv"),
        "summary_csv": str(out_root / "retrieval_summary.csv"),
        "summary_json": str(out_root / "retrieval_summary.json"),
        "type_summary_csv": str(out_root / "retrieval_poison_type_summary.csv"),
        "important_note": "This step uses real GNN risk scores from Step 11, not oracle labels.",
    }
    write_json(manifest, out_root / "retrieval_manifest.json")

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 real GNN-risk-aware retrieval finished successfully.")
    print("=" * 88)
    print(f"details csv: {out_root / 'retrieval_details_top50.csv'}")
    print(f"summary csv: {out_root / 'retrieval_summary.csv'}")
    print(f"summary json: {out_root / 'retrieval_summary.json'}")
    print(f"type summary: {out_root / 'retrieval_poison_type_summary.csv'}")
    print("-" * 88)
    print("Important note:")
    print("  This is the real GNN-risk-aware retrieval result, using Step 11 risk_scores.csv.")
    print("\nNext step:")
    print("  python robustness\\13_compare_retrieval_results_qwen_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
