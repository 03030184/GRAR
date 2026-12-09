from __future__ import annotations

import hashlib
import importlib.metadata
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download


PROJECT_ROOT = Path(__file__).resolve().parents[4]
REVISION_ROOT = PROJECT_ROOT / "revisions" / "major_revision"
V2_ROOT = REVISION_ROOT / "GRAR_V2"
NF_ROOT = (
    REVISION_ROOT
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "datasets"
    / "nfcorpus_v1"
)
OUTPUT_ROOT = (
    REVISION_ROOT
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "experiments"
    / "nfcorpus_stage7_clean_dev_v1"
)
ARTIFACT_ROOT = OUTPUT_ROOT / "artifacts"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
BATCH_SIZE = 64

if str(V2_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(V2_ROOT / "src"))

from grar_v2.features import LocalSentenceTransformerProvider
from grar_v2.hashing import sha256_text


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def model_tree_hash(snapshot_root: Path) -> str:
    digest = hashlib.sha256()
    files = [
        path
        for path in sorted(snapshot_root.rglob("*"))
        if path.is_file()
        and ".no_exist" not in path.parts
        and not path.name.endswith(".lock")
    ]
    for path in files:
        relative = path.relative_to(snapshot_root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest().upper()


def main() -> int:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started = time.perf_counter()
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

    chunks = read_jsonl(NF_ROOT / "grar" / "chunks.jsonl")
    query_rows = read_jsonl(NF_ROOT / "beir" / "queries" / "dev.jsonl")
    if len(chunks) != 6798:
        raise RuntimeError(f"expected 6798 chunks, got {len(chunks)}")
    if len(query_rows) != 324:
        raise RuntimeError(f"expected 324 Dev Queries, got {len(query_rows)}")
    chunk_ids = [str(row["chunk_id"]) for row in chunks]
    query_ids = [str(row["_id"]) for row in query_rows]
    if len(set(chunk_ids)) != len(chunk_ids):
        raise RuntimeError("duplicate NFCorpus chunk IDs")
    if len(set(query_ids)) != len(query_ids):
        raise RuntimeError("duplicate NFCorpus Dev Query IDs")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    provider = LocalSentenceTransformerProvider(
        MODEL_NAME,
        device=device,
        batch_size=BATCH_SIZE,
    )
    if provider.dimension != 384:
        raise RuntimeError(f"unexpected embedding dimension: {provider.dimension}")

    snapshot_path = Path(
        snapshot_download(
            repo_id=MODEL_NAME,
            local_files_only=True,
        )
    )
    snapshot_commit = snapshot_path.name
    model_hash = model_tree_hash(snapshot_path)

    chunk_texts = [str(row["text"]) for row in chunks]
    query_texts = [str(row["text"]) for row in query_rows]
    chunk_started = time.perf_counter()
    chunk_vectors = provider.embed_texts(chunk_texts).astype(np.float32)
    if device == "cuda":
        torch.cuda.synchronize()
    chunk_seconds = time.perf_counter() - chunk_started
    query_started = time.perf_counter()
    query_vectors = provider.embed_texts(query_texts).astype(np.float32)
    if device == "cuda":
        torch.cuda.synchronize()
    query_seconds = time.perf_counter() - query_started

    if chunk_vectors.shape != (len(chunks), 384):
        raise RuntimeError(f"chunk embedding shape mismatch: {chunk_vectors.shape}")
    if query_vectors.shape != (len(query_rows), 384):
        raise RuntimeError(f"query embedding shape mismatch: {query_vectors.shape}")
    if not np.isfinite(chunk_vectors).all() or not np.isfinite(query_vectors).all():
        raise RuntimeError("non-finite embedding values")
    chunk_norms = np.linalg.norm(chunk_vectors, axis=1)
    query_norms = np.linalg.norm(query_vectors, axis=1)
    if not np.allclose(chunk_norms, 1.0, atol=1e-5):
        raise RuntimeError("chunk embeddings are not normalized")
    if not np.allclose(query_norms, 1.0, atol=1e-5):
        raise RuntimeError("query embeddings are not normalized")

    cache_path = ARTIFACT_ROOT / "nfcorpus_clean_embeddings.npz"
    np.savez_compressed(
        cache_path,
        chunk_keys=np.asarray(chunk_ids, dtype=np.str_),
        chunk_vectors=chunk_vectors,
        query_keys=np.asarray(query_ids, dtype=np.str_),
        query_vectors=query_vectors,
    )

    manifest = {
        "status": "COMPLETED",
        "started_utc": started_utc,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "nfcorpus_v1",
        "encoder": {
            "model_name": MODEL_NAME,
            "local_files_only": True,
            "snapshot_path": str(snapshot_path),
            "snapshot_commit": snapshot_commit,
            "model_tree_sha256": model_hash,
            "dimension": provider.dimension,
            "max_seq_length": int(provider.model.max_seq_length),
            "tokenizer_model_max_length": int(
                provider.model.tokenizer.model_max_length
            ),
            "normalize_embeddings": True,
            "feature_text_normalization": "collapse_whitespace_and_strip",
            "truncation_policy": "default_sentence_transformers_truncation",
            "batch_size": BATCH_SIZE,
            "device": device,
        },
        "versions": {
            "sentence_transformers": importlib.metadata.version(
                "sentence-transformers"
            ),
            "transformers": importlib.metadata.version("transformers"),
            "torch": torch.__version__,
            "numpy": np.__version__,
        },
        "counts": {
            "chunks": len(chunks),
            "dev_queries": len(query_rows),
            "chunk_vectors": int(chunk_vectors.shape[0]),
            "query_vectors": int(query_vectors.shape[0]),
        },
        "cache": {
            "path": str(cache_path),
            "sha256": sha256_file(cache_path),
            "chunk_key_set_sha256": sha256_text(
                json.dumps(chunk_ids, separators=(",", ":"))
            ),
            "query_key_set_sha256": sha256_text(
                json.dumps(query_ids, separators=(",", ":"))
            ),
        },
        "runtime_seconds": {
            "chunks": chunk_seconds,
            "queries": query_seconds,
            "total": time.perf_counter() - started,
        },
        "peak_gpu_bytes": (
            int(torch.cuda.max_memory_allocated()) if device == "cuda" else 0
        ),
        "qrels_read": False,
        "external_api_calls": 0,
    }
    atomic_json(
        OUTPUT_ROOT / "NFCORPUS_CLEAN_EMBEDDING_MANIFEST.json",
        manifest,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
