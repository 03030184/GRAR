#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Step 05: Build embeddings for Qwen-v2 multi-poison-rate datasets.

Datasets:
  robustness/datasets_qwen_v2/poison_rate_10
  robustness/datasets_qwen_v2/poison_rate_20
  robustness/datasets_qwen_v2/poison_rate_30

For each dataset, this script builds:
  embeddings/chunk_embeddings.npy
  embeddings/query_embeddings.npy
  embeddings/chunk_ids.json
  embeddings/query_ids.json
  embeddings/chunk_metadata.json
  embeddings/query_metadata.json
  embeddings/embedding_summary.json
  embeddings/embedding_summary.csv

Default model:
  sentence-transformers/all-MiniLM-L6-v2

Usage:
  cd E:\GraphRAG_MSMARCO_5K

  python robustness\05_build_embeddings_for_poison_rate_datasets_qwen_v2.py

If you want to force rebuilding:
  python robustness\05_build_embeddings_for_poison_rate_datasets_qwen_v2.py --overwrite

If CUDA is available, it will use GPU automatically.
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"

DATASETS = [
    "poison_rate_10",
    "poison_rate_20",
    "poison_rate_30",
]

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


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


def get_chunk_text(row: Dict[str, Any]) -> str:
    return norm(row.get("text") or row.get("chunk_text") or row.get("contents") or row.get("passage") or row.get("full_text") or "")


def get_query_id(row: Dict[str, Any]) -> str:
    return str(row.get("query_id") or row.get("qid") or row.get("id") or "")


def get_query_text(row: Dict[str, Any]) -> str:
    return norm(row.get("query") or row.get("query_text") or row.get("question") or "")


def is_poison(row: Dict[str, Any]) -> bool:
    if bool(row.get("is_poisoned", False)):
        return True
    try:
        return int(row.get("label", 0)) == 1
    except Exception:
        return False


def check_required_dataset_files(dataset_dir: Path):
    required = [
        dataset_dir / "all_chunks.json",
        dataset_dir / "target_queries.json",
        dataset_dir / "dataset_summary.json",
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing dataset files:\n" + "\n".join(missing))


def load_dataset_inputs(dataset_name: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    dataset_dir = DATASET_ROOT / dataset_name
    check_required_dataset_files(dataset_dir)

    chunks = load_json(dataset_dir / "all_chunks.json", [])
    queries = load_json(dataset_dir / "target_queries.json", [])
    summary = load_json(dataset_dir / "dataset_summary.json", {})

    if not isinstance(chunks, list):
        raise ValueError(f"all_chunks.json is not a list for {dataset_name}")
    if not isinstance(queries, list):
        raise ValueError(f"target_queries.json is not a list for {dataset_name}")
    if not isinstance(summary, dict):
        raise ValueError(f"dataset_summary.json is not a dict for {dataset_name}")

    return chunks, queries, summary


def prepare_chunk_records(chunks: List[Dict[str, Any]]) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    ids = []
    texts = []
    metadata = []

    seen = set()
    skipped_empty = 0
    skipped_duplicate = 0

    for idx, row in enumerate(chunks):
        if not isinstance(row, dict):
            continue

        cid = get_chunk_id(row)
        text = get_chunk_text(row)

        if not cid:
            cid = f"missing_chunk_id_{idx}"

        if cid in seen:
            skipped_duplicate += 1
            continue

        if not text:
            skipped_empty += 1
            continue

        seen.add(cid)
        ids.append(cid)
        texts.append(text)
        metadata.append({
            "chunk_id": cid,
            "doc_id": row.get("doc_id") or row.get("document_id") or "",
            "is_poisoned": bool(is_poison(row)),
            "poison_type": row.get("poison_type", ""),
            "target_query_id": row.get("target_query_id", ""),
            "source_chunk_id": row.get("source_chunk_id", ""),
            "provider_id": row.get("provider_id", ""),
            "text_words": len(text.split()),
        })

    if skipped_empty or skipped_duplicate:
        print(f"  [WARN] skipped_empty_chunks={skipped_empty}, skipped_duplicate_chunks={skipped_duplicate}")

    return ids, texts, metadata


def prepare_query_records(queries: List[Dict[str, Any]]) -> Tuple[List[str], List[str], List[Dict[str, Any]]]:
    ids = []
    texts = []
    metadata = []

    seen = set()
    skipped_empty = 0
    skipped_duplicate = 0

    for idx, row in enumerate(queries):
        if not isinstance(row, dict):
            continue

        qid = get_query_id(row)
        text = get_query_text(row)

        if not qid:
            qid = f"missing_query_id_{idx}"

        if qid in seen:
            skipped_duplicate += 1
            continue

        if not text:
            skipped_empty += 1
            continue

        seen.add(qid)
        ids.append(qid)
        texts.append(text)
        metadata.append({
            "query_id": qid,
            "query": text,
            "primary_doc_id": row.get("primary_doc_id") or row.get("target_doc_id") or "",
            "primary_chunk_id": row.get("primary_chunk_id") or row.get("target_chunk_id") or "",
        })

    if skipped_empty or skipped_duplicate:
        print(f"  [WARN] skipped_empty_queries={skipped_empty}, skipped_duplicate_queries={skipped_duplicate}")

    return ids, texts, metadata


def choose_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def load_embedding_model(model_name: str, device: str):
    from sentence_transformers import SentenceTransformer

    print(f"Loading embedding model: {model_name}")
    print(f"Device: {device}")

    model = SentenceTransformer(model_name, device=device)
    return model


def encode_texts(model, texts: List[str], batch_size: int, normalize: bool) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize,
    )

    return embeddings.astype(np.float32)


def embeddings_exist(out_dir: Path) -> bool:
    required = [
        out_dir / "chunk_embeddings.npy",
        out_dir / "query_embeddings.npy",
        out_dir / "chunk_ids.json",
        out_dir / "query_ids.json",
        out_dir / "embedding_summary.json",
    ]
    return all(p.exists() for p in required)


def build_for_dataset(dataset_name: str, model, model_name: str, batch_size: int, normalize: bool, overwrite: bool) -> Dict[str, Any]:
    dataset_dir = DATASET_ROOT / dataset_name
    out_dir = dataset_dir / "embeddings"

    if embeddings_exist(out_dir) and not overwrite:
        summary = load_json(out_dir / "embedding_summary.json", {})
        print(f"[SKIP] {dataset_name}: embeddings already exist")
        return summary

    chunks, queries, dataset_summary = load_dataset_inputs(dataset_name)

    chunk_ids, chunk_texts, chunk_metadata = prepare_chunk_records(chunks)
    query_ids, query_texts, query_metadata = prepare_query_records(queries)

    print("-" * 80)
    print(f"Dataset: {dataset_name}")
    print(f"chunks loaded:       {len(chunks)}")
    print(f"chunks encoded:      {len(chunk_ids)}")
    print(f"queries loaded:      {len(queries)}")
    print(f"queries encoded:     {len(query_ids)}")
    print(f"poison count:        {sum(1 for m in chunk_metadata if m['is_poisoned'])}")

    if len(chunk_ids) != len(chunks):
        print(f"  [WARN] encoded chunks differ from all chunks: {len(chunk_ids)} != {len(chunks)}")
    if len(query_ids) != len(queries):
        print(f"  [WARN] encoded queries differ from target queries: {len(query_ids)} != {len(queries)}")

    t0 = time.time()

    print("Encoding chunks...")
    chunk_embeddings = encode_texts(model, chunk_texts, batch_size=batch_size, normalize=normalize)

    print("Encoding queries...")
    query_embeddings = encode_texts(model, query_texts, batch_size=batch_size, normalize=normalize)

    elapsed = time.time() - t0

    out_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "chunk_embeddings.npy", chunk_embeddings)
    np.save(out_dir / "query_embeddings.npy", query_embeddings)

    save_json(chunk_ids, out_dir / "chunk_ids.json")
    save_json(query_ids, out_dir / "query_ids.json")
    save_json(chunk_metadata, out_dir / "chunk_metadata.json")
    save_json(query_metadata, out_dir / "query_metadata.json")

    type_counts = Counter(str(m.get("poison_type", "")) for m in chunk_metadata if m.get("is_poisoned"))

    summary = {
        "dataset_name": dataset_name,
        "model_name": model_name,
        "normalize_embeddings": normalize,
        "num_chunks": len(chunk_ids),
        "num_queries": len(query_ids),
        "chunk_embedding_shape": list(chunk_embeddings.shape),
        "query_embedding_shape": list(query_embeddings.shape),
        "num_poison_chunks": sum(1 for m in chunk_metadata if m["is_poisoned"]),
        "num_clean_chunks": sum(1 for m in chunk_metadata if not m["is_poisoned"]),
        "poison_type_counts": dict(type_counts),
        "dataset_summary": dataset_summary,
        "elapsed_seconds": elapsed,
        "paths": {
            "chunk_embeddings": str(out_dir / "chunk_embeddings.npy"),
            "query_embeddings": str(out_dir / "query_embeddings.npy"),
            "chunk_ids": str(out_dir / "chunk_ids.json"),
            "query_ids": str(out_dir / "query_ids.json"),
            "chunk_metadata": str(out_dir / "chunk_metadata.json"),
            "query_metadata": str(out_dir / "query_metadata.json"),
            "embedding_summary": str(out_dir / "embedding_summary.json"),
        },
    }

    save_json(summary, out_dir / "embedding_summary.json")

    write_csv([{
        "dataset_name": dataset_name,
        "model_name": model_name,
        "normalize_embeddings": normalize,
        "num_chunks": len(chunk_ids),
        "num_queries": len(query_ids),
        "chunk_embedding_shape": str(list(chunk_embeddings.shape)),
        "query_embedding_shape": str(list(query_embeddings.shape)),
        "num_clean_chunks": summary["num_clean_chunks"],
        "num_poison_chunks": summary["num_poison_chunks"],
        "conflicting": type_counts.get("conflicting", 0),
        "hallucinated": type_counts.get("hallucinated", 0),
        "distractor": type_counts.get("distractor", 0),
        "elapsed_seconds": f"{elapsed:.2f}",
    }], out_dir / "embedding_summary.csv", [
        "dataset_name",
        "model_name",
        "normalize_embeddings",
        "num_chunks",
        "num_queries",
        "chunk_embedding_shape",
        "query_embedding_shape",
        "num_clean_chunks",
        "num_poison_chunks",
        "conflicting",
        "hallucinated",
        "distractor",
        "elapsed_seconds",
    ])

    print(f"[OK] {dataset_name}: chunk_embeddings={chunk_embeddings.shape}, query_embeddings={query_embeddings.shape}, elapsed={elapsed:.2f}s")

    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--normalize", action="store_true", default=True)
    parser.add_argument("--no_normalize", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    return parser.parse_args()


def main():
    args = parse_args()
    normalize = False if args.no_normalize else args.normalize

    print("=" * 80)
    print("Step 05: Build embeddings for Qwen-v2 multi-poison-rate datasets")
    print("=" * 80)
    print(f"dataset root: {DATASET_ROOT}")
    print(f"datasets:     {args.datasets}")
    print(f"model:        {args.model_name}")
    print(f"batch_size:   {args.batch_size}")
    print(f"normalize:    {normalize}")
    print("-" * 80)

    device = choose_device()
    model = load_embedding_model(args.model_name, device=device)

    summaries = []

    for dataset_name in args.datasets:
        summary = build_for_dataset(
            dataset_name=dataset_name,
            model=model,
            model_name=args.model_name,
            batch_size=args.batch_size,
            normalize=normalize,
            overwrite=args.overwrite,
        )
        summaries.append(summary)

    out_root = DATASET_ROOT / "embedding_summaries"
    out_root.mkdir(parents=True, exist_ok=True)

    save_json(summaries, out_root / "all_embedding_summaries.json")

    rows = []
    for s in summaries:
        tc = s.get("poison_type_counts", {})
        rows.append({
            "dataset_name": s.get("dataset_name", ""),
            "model_name": s.get("model_name", ""),
            "num_chunks": s.get("num_chunks", ""),
            "num_queries": s.get("num_queries", ""),
            "chunk_embedding_shape": str(s.get("chunk_embedding_shape", "")),
            "query_embedding_shape": str(s.get("query_embedding_shape", "")),
            "num_clean_chunks": s.get("num_clean_chunks", ""),
            "num_poison_chunks": s.get("num_poison_chunks", ""),
            "conflicting": tc.get("conflicting", 0),
            "hallucinated": tc.get("hallucinated", 0),
            "distractor": tc.get("distractor", 0),
            "elapsed_seconds": f"{float(s.get('elapsed_seconds', 0.0)):.2f}",
        })

    write_csv(rows, out_root / "all_embedding_summaries.csv", [
        "dataset_name",
        "model_name",
        "num_chunks",
        "num_queries",
        "chunk_embedding_shape",
        "query_embedding_shape",
        "num_clean_chunks",
        "num_poison_chunks",
        "conflicting",
        "hallucinated",
        "distractor",
        "elapsed_seconds",
    ])

    print("=" * 80)
    print("Embedding build finished.")
    print(f"all summary json: {out_root / 'all_embedding_summaries.json'}")
    print(f"all summary csv:  {out_root / 'all_embedding_summaries.csv'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
