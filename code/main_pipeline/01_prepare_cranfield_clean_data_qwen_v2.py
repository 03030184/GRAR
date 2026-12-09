#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01_prepare_cranfield_clean_data_qwen_v2.py

Prepare Cranfield clean data from scratch for the Qwen-v2 pipeline.

Save to:
    E:\GraphRAG_Cranfield_Qwen_v2\robustness\01_prepare_cranfield_clean_data_qwen_v2.py

Run:
    cd E:\GraphRAG_Cranfield_Qwen_v2
    conda activate graphrag
    python robustness\01_prepare_cranfield_clean_data_qwen_v2.py

Input priority:
1) If data/raw/cranfield_docs.json, cranfield_queries.json, cranfield_qrels.json exist, read them.
2) Otherwise use ir_datasets.load("cranfield") to create raw files.

If ir_datasets is missing:
    pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ir_datasets
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"

RAW_DOCS = RAW_DIR / "cranfield_docs.json"
RAW_QUERIES = RAW_DIR / "cranfield_queries.json"
RAW_QRELS = RAW_DIR / "cranfield_qrels.json"

OUT_DOCUMENTS = CLEAN_DIR / "clean_documents.json"
OUT_CHUNKS = CLEAN_DIR / "clean_chunks.json"
OUT_QUERIES = CLEAN_DIR / "clean_queries.json"
OUT_QRELS = CLEAN_DIR / "clean_qrels.json"
OUT_PRIMARY = CLEAN_DIR / "query_primary_chunks.json"
OUT_SUMMARY_JSON = CLEAN_DIR / "dataset_summary.json"
OUT_SUMMARY_CSV = CLEAN_DIR / "dataset_summary.csv"


def ensure_dirs() -> None:
    dirs = [
        "data/raw", "data/clean", "config", "neo4j", "gnn", "retrieval", "llm",
        "robustness",
        "robustness/datasets_qwen_v2",
        "robustness/embeddings_qwen_v2",
        "robustness/kg_qwen_v2",
        "robustness/graphrag_qwen_v2",
        "robustness/kg_gnn_risk_qwen_v2",
        "robustness/real_gnn_graphrag_qwen_v2",
        "robustness/answer_generation_qwen_v2",
        "robustness/answer_judge_qwen_v2",
        "robustness/answer_generation_vanilla_graphrag_qwen_v2",
        "robustness/answer_judge_vanilla_graphrag_qwen_v2",
        "robustness/answer_generation_real_gnn_qwen_v2",
        "robustness/answer_judge_real_gnn_qwen_v2",
        "results",
        "results/paper_tables_qwen_v2",
        "results/paper_figures_qwen_v2",
    ]
    for d in dirs:
        (PROJECT_ROOT / d).mkdir(parents=True, exist_ok=True)


def norm_text(x: Any) -> str:
    if x is None:
        return ""
    s = str(x).replace("\r", " ").replace("\n", " ")
    return re.sub(r"\s+", " ", s).strip()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def provider_id(doc_id: str, n: int = 64) -> str:
    h = hashlib.sha256(f"cranfield_provider::{doc_id}".encode("utf-8")).hexdigest()
    idx = int(h[:8], 16) % n
    return f"PSEUDO_CRAN_{idx:03d}_{h[:12]}"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(obj: Any, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def load_raw_from_files() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    return read_json(RAW_DOCS), read_json(RAW_QUERIES), read_json(RAW_QRELS)


def build_raw_from_ir_datasets() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    try:
        import ir_datasets  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "Cannot import ir_datasets and raw Cranfield json files are missing. "
            "Install it with: pip install -i https://pypi.tuna.tsinghua.edu.cn/simple ir_datasets"
        ) from e

    ds = ir_datasets.load("cranfield")

    docs: List[Dict[str, Any]] = []
    for d in ds.docs_iter():
        doc_id = norm_text(getattr(d, "doc_id", ""))
        title = norm_text(getattr(d, "title", ""))
        text = norm_text(getattr(d, "text", ""))
        author = norm_text(getattr(d, "author", ""))
        bib = norm_text(getattr(d, "bib", ""))
        if not text:
            text = norm_text(" ".join([str(v) for v in d if v is not None]))
        docs.append({
            "doc_id": doc_id,
            "title": title,
            "text": text,
            "author": author,
            "bib": bib,
            "dataset": "cranfield",
            "source": "ir_datasets:cranfield",
        })

    queries: List[Dict[str, Any]] = []
    for q in ds.queries_iter():
        qid = norm_text(getattr(q, "query_id", ""))
        qtext = norm_text(getattr(q, "text", "")) or norm_text(getattr(q, "query", ""))
        queries.append({
            "query_id": qid,
            "query": qtext,
            "dataset": "cranfield",
            "source": "ir_datasets:cranfield",
        })

    qrels: List[Dict[str, Any]] = []
    for r in ds.qrels_iter():
        qid = norm_text(getattr(r, "query_id", ""))
        did = norm_text(getattr(r, "doc_id", ""))
        try:
            rel = int(getattr(r, "relevance", 1))
        except Exception:
            rel = 1
        qrels.append({
            "query_id": qid,
            "doc_id": did,
            "relevance": rel,
            "dataset": "cranfield",
            "source": "ir_datasets:cranfield",
        })

    write_json(docs, RAW_DOCS)
    write_json(queries, RAW_QUERIES)
    write_json(qrels, RAW_QRELS)
    return docs, queries, qrels


def load_or_build_raw(force: bool = False):
    if force:
        for p in [RAW_DOCS, RAW_QUERIES, RAW_QRELS]:
            if p.exists():
                p.unlink()
    if RAW_DOCS.exists() and RAW_QUERIES.exists() and RAW_QRELS.exists():
        print("[LOAD] Existing raw Cranfield json files.")
        return load_raw_from_files()
    print("[BUILD] Raw files not found. Trying ir_datasets.load('cranfield') ...")
    return build_raw_from_ir_datasets()


def sort_id_key(x: str):
    return int(x) if str(x).isdigit() else str(x)


def clean_documents(raw_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out, seen = [], set()
    for d in raw_docs:
        did = norm_text(d.get("doc_id"))
        if not did or did in seen:
            continue
        seen.add(did)
        title = norm_text(d.get("title"))
        text = norm_text(d.get("text"))
        full_text = norm_text((title + ". " + text) if title else text)
        out.append({
            "doc_id": did,
            "title": title,
            "text": text,
            "full_text": full_text,
            "author": norm_text(d.get("author")),
            "bib": norm_text(d.get("bib")),
            "dataset": "cranfield",
            "source": d.get("source", "cranfield"),
            "provider_id": provider_id(did),
            "label": 0,
            "is_poisoned": False,
            "text_hash": sha256_text(full_text),
        })
    out.sort(key=lambda r: sort_id_key(r["doc_id"]))
    return out


def clean_queries(raw_queries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out, seen = [], set()
    for q in raw_queries:
        qid = norm_text(q.get("query_id"))
        qtext = norm_text(q.get("query")) or norm_text(q.get("text"))
        if not qid or not qtext or qid in seen:
            continue
        seen.add(qid)
        out.append({
            "query_id": qid,
            "query": qtext,
            "dataset": "cranfield",
            "source": q.get("source", "cranfield"),
        })
    out.sort(key=lambda r: sort_id_key(r["query_id"]))
    return out


def clean_qrels(raw_qrels: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out, seen = [], set()
    for r in raw_qrels:
        qid = norm_text(r.get("query_id"))
        did = norm_text(r.get("doc_id"))
        if not qid or not did:
            continue
        try:
            rel = int(r.get("relevance", 1))
        except Exception:
            rel = 1
        key = (qid, did)
        if key in seen:
            continue
        seen.add(key)
        out.append({
            "query_id": qid,
            "doc_id": did,
            "relevance": rel,
            "dataset": "cranfield",
        })
    out.sort(key=lambda r: (sort_id_key(r["query_id"]), -int(r["relevance"]), sort_id_key(r["doc_id"])))
    return out


def make_word_chunks(words: List[str], max_words: int, stride: int, min_tail: int) -> List[List[str]]:
    if len(words) <= max_words:
        return [words]
    parts = []
    start = 0
    while start < len(words):
        end = min(start + max_words, len(words))
        part = words[start:end]
        if len(part) < min_tail and parts:
            break
        parts.append(part)
        if end >= len(words):
            break
        start += stride
    return parts


def clean_chunks(docs: List[Dict[str, Any]], max_words: int, stride: int, min_tail: int) -> List[Dict[str, Any]]:
    chunks = []
    for i, d in enumerate(docs, start=1):
        did = str(d["doc_id"])
        text = norm_text(d.get("full_text") or d.get("text") or d.get("title"))
        words = text.split()
        if not words:
            continue
        for j, part in enumerate(make_word_chunks(words, max_words, stride, min_tail)):
            ctext = " ".join(part).strip()
            cid = f"cran_c_{i:04d}_{j:03d}"
            chunks.append({
                "chunk_id": cid,
                "doc_id": did,
                "document_id": did,
                "title": d.get("title", ""),
                "text": ctext,
                "provider_id": d.get("provider_id") or provider_id(did),
                "dataset": "cranfield",
                "source": "cranfield_clean",
                "chunk_index": j,
                "num_words": len(part),
                "text_hash": sha256_text(ctext),
                "label": 0,
                "is_poisoned": False,
                "poison_type": None,
                "target_query_id": None,
                "source_chunk_id": None,
            })
    return chunks


def primary_chunks(queries, qrels, chunks) -> List[Dict[str, Any]]:
    query_map = {str(q["query_id"]): q for q in queries}

    doc_to_chunks: Dict[str, List[Dict[str, Any]]] = {}
    for c in chunks:
        doc_to_chunks.setdefault(str(c["doc_id"]), []).append(c)
    for did in doc_to_chunks:
        doc_to_chunks[did].sort(key=lambda c: int(c["chunk_index"]))

    qrels_by_q: Dict[str, List[Dict[str, Any]]] = {}
    for r in qrels:
        qrels_by_q.setdefault(str(r["query_id"]), []).append(r)
    for qid in qrels_by_q:
        qrels_by_q[qid].sort(key=lambda r: (-int(r["relevance"]), sort_id_key(r["doc_id"])))

    rows = []
    for qid in sorted(qrels_by_q.keys(), key=sort_id_key):
        rels = qrels_by_q[qid]
        primary_doc_id = None
        primary_chunk_id = None
        for r in rels:
            did = str(r["doc_id"])
            if did in doc_to_chunks and doc_to_chunks[did]:
                primary_doc_id = did
                primary_chunk_id = doc_to_chunks[did][0]["chunk_id"]
                break
        if primary_doc_id is None:
            continue
        rows.append({
            "query_id": qid,
            "query": query_map.get(qid, {}).get("query", ""),
            "primary_doc_id": primary_doc_id,
            "primary_chunk_id": primary_chunk_id,
            "num_relevant_docs": len(rels),
            "max_relevance": max(int(r["relevance"]) for r in rels),
            "all_relevant_doc_ids": [str(r["doc_id"]) for r in rels],
        })
    return rows


def write_summary(docs, chunks, queries, qrels, primary, args):
    words = [int(c.get("num_words", 0)) for c in chunks]
    summary = {
        "dataset": "cranfield",
        "project_root": str(PROJECT_ROOT),
        "num_documents": len(docs),
        "num_chunks": len(chunks),
        "num_queries": len(queries),
        "num_qrels": len(qrels),
        "num_queries_with_primary_chunk": len(primary),
        "chunk_max_words": args.max_words,
        "chunk_stride": args.stride,
        "chunk_min_tail_words": args.min_tail_words,
        "avg_chunk_words": sum(words) / len(words) if words else 0,
        "min_chunk_words": min(words) if words else 0,
        "max_chunk_words": max(words) if words else 0,
        "clean_documents": str(OUT_DOCUMENTS),
        "clean_chunks": str(OUT_CHUNKS),
        "clean_queries": str(OUT_QUERIES),
        "clean_qrels": str(OUT_QRELS),
        "query_primary_chunks": str(OUT_PRIMARY),
    }
    write_json(summary, OUT_SUMMARY_JSON)

    with OUT_SUMMARY_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["key", "value"])
        w.writeheader()
        for k, v in summary.items():
            w.writerow({"key": k, "value": v})
    return summary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--max_words", type=int, default=220)
    p.add_argument("--stride", type=int, default=180)
    p.add_argument("--min_tail_words", type=int, default=50)
    p.add_argument("--force_rebuild_raw", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 88)
    print("Step 01: Prepare Cranfield clean data for Qwen-v2 pipeline")
    print("=" * 88)
    print(f"project root: {PROJECT_ROOT}")
    print(f"raw dir:      {RAW_DIR}")
    print(f"clean dir:    {CLEAN_DIR}")
    print(f"chunk config: max_words={args.max_words}, stride={args.stride}, min_tail={args.min_tail_words}")
    print("-" * 88)

    ensure_dirs()

    raw_docs, raw_queries, raw_qrels = load_or_build_raw(force=args.force_rebuild_raw)
    docs = clean_documents(raw_docs)
    queries = clean_queries(raw_queries)
    qrels = clean_qrels(raw_qrels)
    chunks = clean_chunks(docs, args.max_words, args.stride, args.min_tail_words)
    primary = primary_chunks(queries, qrels, chunks)

    write_json(docs, OUT_DOCUMENTS)
    write_json(chunks, OUT_CHUNKS)
    write_json(queries, OUT_QUERIES)
    write_json(qrels, OUT_QRELS)
    write_json(primary, OUT_PRIMARY)

    summary = write_summary(docs, chunks, queries, qrels, primary, args)

    print("=" * 88)
    print("Cranfield clean data preparation finished.")
    print("=" * 88)
    print(f"documents: {summary['num_documents']}")
    print(f"chunks:    {summary['num_chunks']}")
    print(f"queries:   {summary['num_queries']}")
    print(f"qrels:     {summary['num_qrels']}")
    print(f"primary:   {summary['num_queries_with_primary_chunk']}")
    print("-" * 88)
    print(f"clean documents: {OUT_DOCUMENTS}")
    print(f"clean chunks:    {OUT_CHUNKS}")
    print(f"clean queries:   {OUT_QUERIES}")
    print(f"clean qrels:     {OUT_QRELS}")
    print(f"primary chunks:  {OUT_PRIMARY}")
    print(f"summary json:    {OUT_SUMMARY_JSON}")
    print(f"summary csv:     {OUT_SUMMARY_CSV}")
    print("=" * 88)


if __name__ == "__main__":
    main()
