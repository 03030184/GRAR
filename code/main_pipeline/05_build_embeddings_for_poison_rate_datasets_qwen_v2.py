#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
05_build_embeddings_for_poison_rate_datasets_qwen_v2.py

Step 05: Build embeddings for Cranfield Qwen-v2 multi-poison-rate datasets.

Input directories:
  E:\GraphRAG_Cranfield_Qwen_v2\robustness\datasets_qwen_v2\poison_rate_10
  E:\GraphRAG_Cranfield_Qwen_v2\robustness\datasets_qwen_v2\poison_rate_20
  E:\GraphRAG_Cranfield_Qwen_v2\robustness\datasets_qwen_v2\poison_rate_30

For each dataset, this script reads:
  - all_chunks.json
  - queries.json or cranfield_queries.json
  - dataset_summary.json

Main outputs:
  E:\GraphRAG_Cranfield_Qwen_v2\robustness\embeddings_qwen_v2\<dataset>\
    chunk_embeddings.npy
    query_embeddings.npy
    chunk_metadata.json
    query_metadata.json
    embedding_summary.json

Compatibility aliases are also written inside each dataset directory:
  robustness\datasets_qwen_v2\<dataset>\embeddings\...

Usage:
  cd E:\GraphRAG_Cranfield_Qwen_v2
  python robustness\05_build_embeddings_for_poison_rate_datasets_qwen_v2.py

Optional:
  python robustness\05_build_embeddings_for_poison_rate_datasets_qwen_v2.py --overwrite
  python robustness\05_build_embeddings_for_poison_rate_datasets_qwen_v2.py --device cuda
  python robustness\05_build_embeddings_for_poison_rate_datasets_qwen_v2.py --local_files_only

Notes:
  - Default embedding model: sentence-transformers/all-MiniLM-L6-v2
  - Embeddings are L2-normalized by default, so dot product equals cosine similarity.
  - Poison labels are saved only in metadata for evaluation and downstream controlled experiments;
    they must not be used as retrieval features.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
OUT_ROOT = PROJECT_ROOT / "robustness" / "embeddings_qwen_v2"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# --------------------------------------------------------------------------------------
# Basic utilities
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


def normalize_poison_type(x: Any) -> str:
    t = norm_text(x).lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "": "clean",
        "none": "clean",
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
# Query and qrels parsing
# --------------------------------------------------------------------------------------

def load_queries(dataset_dir: Path) -> List[Dict[str, Any]]:
    candidate_paths = [
        dataset_dir / "queries.json",
        dataset_dir / "cranfield_queries.json",
        PROJECT_ROOT / "data" / "raw" / "cranfield_queries.json",
    ]
    path = next((p for p in candidate_paths if p.exists()), None)
    if path is None:
        raise FileNotFoundError("Missing queries file. Tried: " + ", ".join(str(p) for p in candidate_paths))

    raw = read_json(path)
    if isinstance(raw, dict):
        for key in ["queries", "data", "records", "items"]:
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
        else:
            # Dict keyed by query id.
            raw = [{"query_id": k, "query": v} for k, v in raw.items()]

    if not isinstance(raw, list):
        raise ValueError(f"queries should be list/dict, got {type(raw)} from {path}")

    queries: List[Dict[str, Any]] = []
    seen = set()
    for i, r in enumerate(raw):
        if isinstance(r, str):
            qid = str(i + 1)
            text = r
            extra: Dict[str, Any] = {}
        elif isinstance(r, dict):
            qid = str(get_first(r, ["query_id", "qid", "id", "number"], i + 1)).strip()
            text = str(get_first(r, ["query", "question", "text", "content", "title"], ""))
            extra = dict(r)
        else:
            continue
        text = norm_text(text)
        if not qid or not text or qid in seen:
            continue
        seen.add(qid)
        queries.append({
            "query_index": len(queries),
            "query_id": qid,
            "query": text,
            "text": text,
            "source_file": str(path),
            **{k: v for k, v in extra.items() if k not in {"query_index", "query", "text"}},
        })
    if not queries:
        raise RuntimeError(f"No valid queries loaded from {path}")
    return queries


def load_qrels_map(dataset_dir: Path) -> Dict[str, List[str]]:
    candidate_paths = [
        dataset_dir / "cranfield_qrels_grouped.json",
        PROJECT_ROOT / "data" / "raw" / "cranfield_qrels_grouped.json",
        dataset_dir / "cranfield_qrels.json",
        PROJECT_ROOT / "data" / "raw" / "cranfield_qrels.json",
    ]
    path = next((p for p in candidate_paths if p.exists()), None)
    if path is None:
        return {}

    raw = read_json(path, default=[])
    out: Dict[str, List[str]] = {}

    if isinstance(raw, dict):
        # Common grouped forms: {qid: [doc_ids]} or {qid: {relevant_docs: [...]}}
        for qid, v in raw.items():
            qid_s = str(qid).strip()
            docs: List[str] = []
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        did = str(get_first(item, ["doc_id", "document_id", "docno", "id"], "")).strip()
                    else:
                        did = str(item).strip()
                    if did:
                        docs.append(did)
            elif isinstance(v, dict):
                vv = get_first(v, ["relevant_docs", "doc_ids", "documents", "qrels"], [])
                if isinstance(vv, list):
                    for item in vv:
                        if isinstance(item, dict):
                            did = str(get_first(item, ["doc_id", "document_id", "docno", "id"], "")).strip()
                        else:
                            did = str(item).strip()
                        if did:
                            docs.append(did)
            if qid_s and docs:
                out[qid_s] = sorted(set(docs))
    elif isinstance(raw, list):
        for r in raw:
            if not isinstance(r, dict):
                continue
            qid = str(get_first(r, ["query_id", "qid", "query", "id"], "")).strip()
            did = str(get_first(r, ["doc_id", "document_id", "docno", "doc", "cranfield_id"], "")).strip()
            if qid and did:
                out.setdefault(qid, []).append(did)
        out = {k: sorted(set(v)) for k, v in out.items()}

    return out


# --------------------------------------------------------------------------------------
# Metadata construction
# --------------------------------------------------------------------------------------

def build_chunk_metadata(chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    metadata: List[Dict[str, Any]] = []
    seen = set()
    for idx, row in enumerate(chunks):
        if not isinstance(row, dict):
            continue
        cid = get_chunk_id(row)
        if not cid:
            raise ValueError(f"Chunk at index {idx} missing chunk_id")
        if cid in seen:
            raise ValueError(f"Duplicate chunk_id: {cid}")
        seen.add(cid)

        text = norm_text(get_first(row, ["text", "full_text", "content", "passage", "chunk_text"], ""))
        label = 1 if is_poison(row) else 0
        ptype = normalize_poison_type(row.get("poison_type", "clean" if label == 0 else ""))
        if label == 0:
            ptype = "clean"

        metadata.append({
            "row_index": idx,
            "chunk_id": cid,
            "doc_id": get_doc_id(row),
            "title": str(get_first(row, ["title", "doc_title"], "")),
            "text": text,
            "num_chars": len(text),
            "num_words": int(row.get("num_words") or len(text.split())),
            "is_poisoned": bool(label),
            "label": label,
            "poison_type": ptype,
            "target_query_id": str(get_first(row, ["target_query_id", "query_id"], "")),
            "source_chunk_id": str(get_first(row, ["source_chunk_id", "primary_chunk_id"], "")),
            "primary_chunk_id": str(get_first(row, ["primary_chunk_id", "source_chunk_id"], "")),
            "provider_id": str(get_first(row, ["provider_id"], "")),
            "source": str(get_first(row, ["source"], "")),
            "content_hash": str(get_first(row, ["content_hash"], "")),
        })
    if not metadata:
        raise RuntimeError("No valid chunk metadata built.")
    return metadata


def build_query_metadata(queries: List[Dict[str, Any]], qrels_map: Dict[str, List[str]]) -> List[Dict[str, Any]]:
    metadata: List[Dict[str, Any]] = []
    seen = set()
    for idx, q in enumerate(queries):
        qid = str(get_first(q, ["query_id", "qid", "id"], idx + 1)).strip()
        text = norm_text(get_first(q, ["query", "question", "text", "content"], ""))
        if not qid or not text or qid in seen:
            continue
        seen.add(qid)
        relevant_docs = qrels_map.get(qid, [])
        metadata.append({
            "row_index": len(metadata),
            "query_id": qid,
            "query": text,
            "text": text,
            "num_chars": len(text),
            "num_words": len(text.split()),
            "relevant_doc_ids": relevant_docs,
            "num_relevant_docs": len(relevant_docs),
        })
    if not metadata:
        raise RuntimeError("No valid query metadata built.")
    return metadata


# --------------------------------------------------------------------------------------
# Embedding model
# --------------------------------------------------------------------------------------

def import_sentence_transformer():
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        return SentenceTransformer
    except Exception as e:
        print("[ERROR] Could not import sentence_transformers.")
        print("Install it in your graphrag environment, preferably with Tsinghua mirror:")
        print("  pip install -i https://pypi.tuna.tsinghua.edu.cn/simple sentence-transformers")
        raise e


def load_model(model_name: str, device: str, local_files_only: bool, trust_remote_code: bool = False):
    SentenceTransformer = import_sentence_transformer()
    kwargs: Dict[str, Any] = {"device": device}
    # Newer sentence-transformers supports local_files_only. Older versions may not.
    if local_files_only:
        kwargs["local_files_only"] = True
    if trust_remote_code:
        kwargs["trust_remote_code"] = True
    try:
        return SentenceTransformer(model_name, **kwargs)
    except TypeError:
        # Compatibility with older sentence-transformers.
        kwargs.pop("local_files_only", None)
        kwargs.pop("trust_remote_code", None)
        return SentenceTransformer(model_name, **kwargs)


def infer_device(requested: str) -> str:
    requested = requested.strip().lower()
    if requested != "auto":
        return requested
    try:
        import torch  # type: ignore
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def encode_texts(model: Any, texts: List[str], batch_size: int, normalize_embeddings: bool) -> np.ndarray:
    emb = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=normalize_embeddings,
    )
    arr = np.asarray(emb, dtype=np.float32)
    if arr.ndim != 2:
        raise RuntimeError(f"Embedding array should be 2D, got shape={arr.shape}")
    return arr


# --------------------------------------------------------------------------------------
# Output helpers
# --------------------------------------------------------------------------------------

def output_paths(dataset_name: str) -> Dict[str, Path]:
    out_dir = OUT_ROOT / dataset_name
    alias_dir = DATASET_ROOT / dataset_name / "embeddings"
    return {
        "out_dir": out_dir,
        "alias_dir": alias_dir,
        "chunk_embeddings": out_dir / "chunk_embeddings.npy",
        "query_embeddings": out_dir / "query_embeddings.npy",
        "chunk_metadata": out_dir / "chunk_metadata.json",
        "query_metadata": out_dir / "query_metadata.json",
        "chunk_metadata_csv": out_dir / "chunk_metadata.csv",
        "query_metadata_csv": out_dir / "query_metadata.csv",
        "summary": out_dir / "embedding_summary.json",
    }


def copy_embedding_outputs_to_alias(paths: Dict[str, Path], overwrite: bool) -> None:
    alias_dir = paths["alias_dir"]
    if alias_dir.exists() and overwrite:
        shutil.rmtree(alias_dir)
    alias_dir.mkdir(parents=True, exist_ok=True)

    for key in ["chunk_embeddings", "query_embeddings", "chunk_metadata", "query_metadata", "chunk_metadata_csv", "query_metadata_csv", "summary"]:
        src = paths[key]
        if src.exists():
            shutil.copy2(src, alias_dir / src.name)


def should_skip(paths: Dict[str, Path], overwrite: bool) -> bool:
    required = [paths["chunk_embeddings"], paths["query_embeddings"], paths["chunk_metadata"], paths["query_metadata"], paths["summary"]]
    return (not overwrite) and all(p.exists() for p in required)


# --------------------------------------------------------------------------------------
# Build one dataset
# --------------------------------------------------------------------------------------

def build_dataset_embeddings(dataset_name: str, model: Any, args: argparse.Namespace) -> Dict[str, Any]:
    dataset_dir = DATASET_ROOT / dataset_name
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Missing dataset directory: {dataset_dir}. Run Step 03 first.")

    all_chunks_path = dataset_dir / "all_chunks.json"
    dataset_summary_path = dataset_dir / "dataset_summary.json"
    if not all_chunks_path.exists():
        raise FileNotFoundError(f"Missing all_chunks.json: {all_chunks_path}")

    paths = output_paths(dataset_name)
    if should_skip(paths, args.overwrite):
        print(f"  [SKIP] embeddings already exist: {paths['out_dir']}  use --overwrite to rebuild")
        return read_json(paths["summary"])

    if paths["out_dir"].exists() and args.overwrite:
        shutil.rmtree(paths["out_dir"])
    paths["out_dir"].mkdir(parents=True, exist_ok=True)

    chunks_raw = read_json(all_chunks_path)
    if not isinstance(chunks_raw, list):
        raise ValueError(f"all_chunks should be a list, got {type(chunks_raw)} from {all_chunks_path}")

    dataset_summary = read_json(dataset_summary_path, default={})
    queries_raw = load_queries(dataset_dir)
    qrels_map = load_qrels_map(dataset_dir)

    chunk_metadata = build_chunk_metadata(chunks_raw)
    query_metadata = build_query_metadata(queries_raw, qrels_map)

    chunk_texts = [m["text"] for m in chunk_metadata]
    query_texts = [m["query"] for m in query_metadata]

    if any(not t for t in chunk_texts):
        empty = [m["chunk_id"] for m in chunk_metadata if not m["text"]][:10]
        raise RuntimeError(f"Empty chunk text detected, examples={empty}")

    print(f"  chunks:             {len(chunk_metadata)}")
    print(f"  queries:            {len(query_metadata)}")
    print(f"  poison count:        {sum(1 for m in chunk_metadata if m['is_poisoned'])}")
    print(f"  clean count:         {sum(1 for m in chunk_metadata if not m['is_poisoned'])}")
    print(f"  output dir:          {paths['out_dir']}")

    print("  Encoding chunks...")
    chunk_embeddings = encode_texts(model, chunk_texts, args.batch_size, args.normalize_embeddings)
    print("  Encoding queries...")
    query_embeddings = encode_texts(model, query_texts, args.batch_size, args.normalize_embeddings)

    np.save(paths["chunk_embeddings"], chunk_embeddings)
    np.save(paths["query_embeddings"], query_embeddings)
    write_json(chunk_metadata, paths["chunk_metadata"])
    write_json(query_metadata, paths["query_metadata"])

    chunk_fields = [
        "row_index", "chunk_id", "doc_id", "title", "num_chars", "num_words",
        "is_poisoned", "label", "poison_type", "target_query_id", "source_chunk_id",
        "primary_chunk_id", "provider_id", "source", "content_hash",
    ]
    query_fields = ["row_index", "query_id", "query", "num_chars", "num_words", "num_relevant_docs", "relevant_doc_ids"]
    write_csv(chunk_metadata, paths["chunk_metadata_csv"], chunk_fields)
    write_csv(query_metadata, paths["query_metadata_csv"], query_fields)

    type_counts = Counter(str(m.get("poison_type", "")) for m in chunk_metadata if m.get("is_poisoned"))
    summary = {
        "dataset_name": dataset_name,
        "created_at": now_iso(),
        "model_name": args.model,
        "device": args.device_resolved,
        "batch_size": args.batch_size,
        "normalize_embeddings": args.normalize_embeddings,
        "local_files_only": args.local_files_only,
        "num_chunks": len(chunk_metadata),
        "num_queries": len(query_metadata),
        "embedding_dim": int(chunk_embeddings.shape[1]),
        "chunk_embeddings_shape": list(chunk_embeddings.shape),
        "query_embeddings_shape": list(query_embeddings.shape),
        "num_clean_chunks": sum(1 for m in chunk_metadata if not m["is_poisoned"]),
        "num_poison_chunks": sum(1 for m in chunk_metadata if m["is_poisoned"]),
        "poison_type_counts": dict(type_counts),
        "dataset_summary": dataset_summary,
        "all_chunks_path": str(all_chunks_path),
        "chunk_embeddings_path": str(paths["chunk_embeddings"]),
        "query_embeddings_path": str(paths["query_embeddings"]),
        "chunk_metadata_path": str(paths["chunk_metadata"]),
        "query_metadata_path": str(paths["query_metadata"]),
        "alias_dir": str(paths["alias_dir"]),
    }
    write_json(summary, paths["summary"])

    copy_embedding_outputs_to_alias(paths, args.overwrite)

    # Write a tiny pointer in dataset dir for convenience.
    write_json({
        "dataset_name": dataset_name,
        "embedding_dir": str(paths["out_dir"]),
        "alias_embedding_dir": str(paths["alias_dir"]),
        "chunk_embeddings_path": str(paths["chunk_embeddings"]),
        "query_embeddings_path": str(paths["query_embeddings"]),
        "summary_path": str(paths["summary"]),
    }, dataset_dir / "embedding_manifest.json")

    return summary


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Build embeddings for Cranfield Qwen-v2 multi-poison-rate datasets.")
    ap.add_argument("--datasets", nargs="*", default=DATASETS, help="Dataset names to process.")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="SentenceTransformer model name or local model path.")
    ap.add_argument("--device", default="auto", help="auto, cuda, cuda:0, or cpu.")
    ap.add_argument("--batch_size", type=int, default=64, help="Encoding batch size.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing embedding outputs.")
    ap.add_argument("--local_files_only", action="store_true", help="Load model from local cache only.")
    ap.add_argument("--trust_remote_code", action="store_true", help="Pass trust_remote_code=True to SentenceTransformer if supported.")
    ap.add_argument("--hf_endpoint", default="", help="Optional HuggingFace endpoint/mirror, e.g. https://hf-mirror.com")
    ap.add_argument("--no_normalize", action="store_true", help="Do not L2-normalize embeddings.")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    args.normalize_embeddings = not args.no_normalize

    if args.hf_endpoint:
        os.environ["HF_ENDPOINT"] = args.hf_endpoint

    args.device_resolved = infer_device(args.device)

    print("=" * 88)
    print("Step 05: Build embeddings for Cranfield Qwen-v2 multi-poison-rate datasets")
    print("=" * 88)
    print(f"project root:      {PROJECT_ROOT}")
    print(f"dataset root:      {DATASET_ROOT}")
    print(f"embedding out root:{OUT_ROOT}")
    print(f"datasets:          {args.datasets}")
    print(f"model:             {args.model}")
    print(f"device:            {args.device_resolved}")
    print(f"batch size:        {args.batch_size}")
    print(f"normalize:         {args.normalize_embeddings}")
    print(f"overwrite:         {args.overwrite}")
    print(f"local files only:  {args.local_files_only}")
    if args.hf_endpoint:
        print(f"HF_ENDPOINT:       {args.hf_endpoint}")
    print("-" * 88)

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Missing dataset root: {DATASET_ROOT}. Run Step 03 and Step 04 first.")

    print("Loading embedding model...")
    model = load_model(args.model, args.device_resolved, args.local_files_only, args.trust_remote_code)

    # Ensure max sequence length is visible in logs when available.
    max_seq_length = getattr(model, "max_seq_length", None)
    if max_seq_length is not None:
        print(f"model max_seq_length: {max_seq_length}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    summaries: List[Dict[str, Any]] = []
    for dataset_name in args.datasets:
        print("\n" + "-" * 88)
        print(f"Building embeddings for {dataset_name}")
        print("-" * 88)
        summary = build_dataset_embeddings(dataset_name, model, args)
        summaries.append(summary)
        print(
            f"  [OK] {dataset_name}: chunks={summary['num_chunks']}, queries={summary['num_queries']}, "
            f"dim={summary['embedding_dim']}, poison={summary['num_poison_chunks']}, "
            f"types={summary['poison_type_counts']}"
        )

    write_json(summaries, OUT_ROOT / "embedding_summary_all.json")
    write_csv(
        summaries,
        OUT_ROOT / "embedding_summary_all.csv",
        [
            "dataset_name", "model_name", "device", "num_chunks", "num_queries", "embedding_dim",
            "num_clean_chunks", "num_poison_chunks", "poison_type_counts",
            "chunk_embeddings_path", "query_embeddings_path", "chunk_metadata_path", "query_metadata_path",
        ],
    )

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 embeddings built successfully.")
    print("=" * 88)
    for s in summaries:
        print(
            f"{s['dataset_name']}: chunks={s['num_chunks']}, queries={s['num_queries']}, "
            f"dim={s['embedding_dim']}, clean={s['num_clean_chunks']}, poison={s['num_poison_chunks']}"
        )
    print("-" * 88)
    print(f"summary json: {OUT_ROOT / 'embedding_summary_all.json'}")
    print(f"summary csv:  {OUT_ROOT / 'embedding_summary_all.csv'}")
    print("\nNext step:")
    print("  python robustness\\06_run_full_retrieval_matrix_qwen_v2.py")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[INTERRUPTED] User stopped the process.")
        raise SystemExit(130)
