from __future__ import annotations

import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[4]
REVISION_ROOT = PROJECT_ROOT / "revisions" / "major_revision"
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
EMBEDDING_PATH = OUTPUT_ROOT / "artifacts" / "nfcorpus_clean_embeddings.npz"
TOP_K = 20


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


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> int:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started = time.perf_counter()
    chunks = read_jsonl(NF_ROOT / "grar" / "chunks.jsonl")
    queries = read_jsonl(NF_ROOT / "beir" / "queries" / "dev.jsonl")
    chunk_by_id = {str(row["chunk_id"]): row for row in chunks}
    query_by_id = {str(row["_id"]): row for row in queries}

    data = np.load(EMBEDDING_PATH, allow_pickle=False)
    chunk_keys = np.asarray(data["chunk_keys"]).copy()
    chunk_vectors = np.asarray(data["chunk_vectors"]).copy()
    query_keys = np.asarray(data["query_keys"]).copy()
    query_vectors = np.asarray(data["query_vectors"]).copy()
    if set(chunk_keys.tolist()) != set(chunk_by_id):
        raise RuntimeError("embedding/chunk ID mismatch")
    if set(query_keys.tolist()) != set(query_by_id):
        raise RuntimeError("embedding/Dev Query ID mismatch")
    query_index = {
        str(key): index for index, key in enumerate(query_keys.tolist())
    }

    retrieval_started = time.perf_counter()
    result_rows = []
    document_rankings = []
    for qid in sorted(query_by_id):
        vector = query_vectors[query_index[qid]]
        scores = chunk_vectors @ vector
        order = sorted(
            range(len(chunk_keys)),
            key=lambda index: (
                -float(scores[index]),
                str(chunk_keys[index]),
            ),
        )[:TOP_K]
        chunk_ranking = []
        for rank, index in enumerate(order, start=1):
            chunk_id = str(chunk_keys[index])
            chunk = chunk_by_id[chunk_id]
            score = float(scores[index])
            chunk_ranking.append(
                {
                    "query_id": qid,
                    "chunk_id": chunk_id,
                    "parent_doc_id": str(chunk["doc_id"]),
                    "retrieval_score": score,
                    "retrieval_rank": rank,
                }
            )
            result_rows.append(chunk_ranking[-1])

        by_document = {}
        for item in chunk_ranking:
            doc_id = item["parent_doc_id"]
            previous = by_document.get(doc_id)
            if previous is None or (
                item["retrieval_score"],
                item["chunk_id"],
            ) > (
                previous["retrieval_score"],
                previous["chunk_id"],
            ):
                by_document[doc_id] = item
        ordered_documents = sorted(
            by_document.values(),
            key=lambda item: (
                -item["retrieval_score"],
                item["parent_doc_id"],
            ),
        )
        document_rankings.append(
            {
                "query_id": qid,
                "ranked_documents": [
                    {
                        "doc_id": item["parent_doc_id"],
                        "best_chunk_id": item["chunk_id"],
                        "retrieval_score": item["retrieval_score"],
                        "document_rank": rank,
                    }
                    for rank, item in enumerate(ordered_documents, start=1)
                ],
            }
        )

    if len(result_rows) != len(query_by_id) * TOP_K:
        raise RuntimeError("unexpected chunk result row count")
    fields = [
        "query_id",
        "chunk_id",
        "parent_doc_id",
        "retrieval_score",
        "retrieval_rank",
    ]
    csv_path = OUTPUT_ROOT / "NFCORPUS_DENSE_CLEAN_RESULTS.csv"
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(result_rows)
    temporary.replace(csv_path)

    document_path = OUTPUT_ROOT / "artifacts" / "nfcorpus_dense_document_rankings.jsonl"
    atomic_text(
        document_path,
        "".join(
            json.dumps(row, sort_keys=True) + "\n"
            for row in document_rankings
        ),
    )
    runtime = time.perf_counter() - retrieval_started
    summary = {
        "status": "COMPLETED",
        "started_utc": started_utc,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "queries": len(query_by_id),
        "chunks": len(chunk_by_id),
        "top_k_chunks": TOP_K,
        "chunk_result_rows": len(result_rows),
        "document_ranking_rows": len(document_rankings),
        "document_rank_min": min(
            len(row["ranked_documents"]) for row in document_rankings
        ),
        "document_rank_max": max(
            len(row["ranked_documents"]) for row in document_rankings
        ),
        "retrieval_seconds": runtime,
        "queries_per_second": len(query_by_id) / runtime,
        "embedding_cache": {
            "path": str(EMBEDDING_PATH),
            "sha256": sha256_file(EMBEDDING_PATH),
        },
        "output_hashes": {
            "chunk_results": sha256_file(csv_path),
            "document_rankings": sha256_file(document_path),
        },
        "qrels_read": False,
        "external_api_calls": 0,
    }
    atomic_json(
        OUTPUT_ROOT / "artifacts" / "nfcorpus_dense_retrieval_manifest.json",
        summary,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
