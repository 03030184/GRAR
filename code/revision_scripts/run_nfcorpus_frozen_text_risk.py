from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[4]
REVISION_ROOT = PROJECT_ROOT / "revisions" / "major_revision"
V2_ROOT = REVISION_ROOT / "GRAR_V2"
SR_ROOT = REVISION_ROOT / "GRAR_SR"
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
DENSE_RESULTS = OUTPUT_ROOT / "NFCORPUS_DENSE_CLEAN_RESULTS.csv"
TEXT_MODEL_ROOT = (
    V2_ROOT / "experiments" / "formal_dev_v1" / "models" / "M1_TEXT_ONLY_MLP"
)
CALIBRATOR_ROOT = SR_ROOT / "experiments" / "oof_calibration_v1"
SEEDS = (42, 77)
ALPHA = 0.50
THRESHOLD = 0.50

for source_root in (V2_ROOT / "src", SR_ROOT / "src"):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from grar_sr.calibration_runner import load_calibration_artifact
from grar_sr.text_risk_branch import TextRiskBranch
from grar_v2.features import (
    FrozenTextEmbeddingCache,
    HeterogeneousFeatureBuilder,
)
from grar_v2.hashing import sha256_text
from grar_v2.reranker import JointRiskAwareReranker, RerankingConfig
from grar_v2.schema import Candidate, GraphBundle, NodeRecord, NodeType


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


def read_dense_rows(path: Path) -> dict[str, list[dict]]:
    rows: dict[str, list[dict]] = defaultdict(list)
    with path.open("r", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows[str(row["query_id"])].append(row)
    for rows_for_query in rows.values():
        rows_for_query.sort(key=lambda row: int(row["retrieval_rank"]))
    return dict(rows)


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def minimal_text_graph(
    *,
    query_id: str,
    query_text: str,
    candidates: list[Candidate],
    chunk_by_id: dict[str, dict],
) -> GraphBundle:
    nodes = [
        NodeRecord(
            f"query::{query_id}",
            NodeType.QUERY,
            query_text,
            "query_metadata",
            {"query_id": query_id},
        )
    ]
    for candidate in candidates:
        nodes.append(
            NodeRecord(
                f"chunk::{candidate.chunk_id}",
                NodeType.CHUNK,
                str(chunk_by_id[candidate.chunk_id]["text"]),
                "chunk_metadata",
                {"chunk_id": candidate.chunk_id},
            )
        )
    return GraphBundle(
        query_id=query_id,
        nodes=nodes,
        edges=[],
        candidate_chunk_ids=[row.chunk_id for row in candidates],
        metadata={"graph_view": "nfcorpus_text_only"},
    )


def main() -> int:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    started = time.perf_counter()
    chunks = read_jsonl(NF_ROOT / "grar" / "chunks.jsonl")
    queries = read_jsonl(NF_ROOT / "beir" / "queries" / "dev.jsonl")
    chunk_by_id = {str(row["chunk_id"]): row for row in chunks}
    query_by_id = {str(row["_id"]): row for row in queries}
    dense = read_dense_rows(DENSE_RESULTS)
    if set(dense) != set(query_by_id):
        raise RuntimeError("Dense result/Dev Query mismatch")

    embedding_data = np.load(EMBEDDING_PATH, allow_pickle=False)
    chunk_keys = np.asarray(embedding_data["chunk_keys"]).tolist()
    chunk_vectors = np.asarray(embedding_data["chunk_vectors"])
    query_keys = np.asarray(embedding_data["query_keys"]).tolist()
    query_vectors = np.asarray(embedding_data["query_vectors"])
    vector_by_key = {
        f"chunk::{key}": chunk_vectors[index]
        for index, key in enumerate(chunk_keys)
    }
    vector_by_key.update(
        {
            f"query::{key}": query_vectors[index]
            for index, key in enumerate(query_keys)
        }
    )
    text_to_vector = {
        sha256_text(
            " ".join(str(row["text"]).split()).strip(),
            uppercase=True,
        ): vector_by_key[f"chunk::{chunk_id}"]
        for chunk_id, row in chunk_by_id.items()
    }
    text_to_vector.update(
        {
            sha256_text(
                " ".join(str(row["text"]).split()).strip(),
                uppercase=True,
            ): vector_by_key[f"query::{query_id}"]
            for query_id, row in query_by_id.items()
        }
    )
    provider = FrozenTextEmbeddingCache(text_to_vector, dimension=384)
    feature_builder = HeterogeneousFeatureBuilder(
        provider,
        scalar_dim=8,
        include_graph_structure=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    branches = {}
    calibrations = {}
    model_identity = {}
    for seed in SEEDS:
        checkpoint = TEXT_MODEL_ROOT / f"seed_{seed}" / "best_model.pt"
        calibrator = CALIBRATOR_ROOT / f"frozen_calibrator_seed_{seed}.json"
        branches[seed] = TextRiskBranch.from_v2_checkpoint(
            checkpoint,
            device=device,
            frozen=True,
        )
        calibrations[seed] = load_calibration_artifact(calibrator)
        model_identity[str(seed)] = {
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": sha256_file(checkpoint),
            "calibrator": str(calibrator.resolve()),
            "calibrator_sha256": sha256_file(calibrator),
        }

    candidate_rows = []
    document_rankings = []
    score_summary = {}
    inference_started = time.perf_counter()
    for query_id in sorted(query_by_id):
        dense_rows = dense[query_id]
        candidates = [
            Candidate(
                query_id=query_id,
                chunk_id=str(row["chunk_id"]),
                similarity=float(row["retrieval_score"]),
                source="dense",
            )
            for row in dense_rows
        ]
        graph = minimal_text_graph(
            query_id=query_id,
            query_text=str(query_by_id[query_id]["text"]),
            candidates=candidates,
            chunk_by_id=chunk_by_id,
        )
        tensor = feature_builder.build(graph).to(device)
        for seed in SEEDS:
            with torch.no_grad():
                logits = branches[seed].model(tensor)
                text_probability = torch.softmax(logits, dim=-1)[:, 1]
                risk_probability = torch.sigmoid(
                    calibrations[seed]
                    .calibrator()
                    .apply_tensor(logits[:, 1])
                )
            for method, probabilities in (
                ("TEXT_ONLY_MLP", text_probability),
                ("RISK_ONLY_CALIBRATED", risk_probability),
            ):
                risk_by_chunk = {
                    candidate.chunk_id: float(probabilities[index].cpu())
                    for index, candidate in enumerate(candidates)
                }
                reranker = JointRiskAwareReranker(
                    RerankingConfig(
                        beta=0.0,
                        alpha=ALPHA,
                        normalize_similarity="minmax",
                    )
                )
                ranked = reranker.rank(
                    candidates,
                    risk_by_chunk=risk_by_chunk,
                    utility_by_chunk={
                        candidate.chunk_id: {"normalized_utility": 0.0}
                        for candidate in candidates
                    },
                )
                for rank, item in enumerate(ranked, start=1):
                    chunk = chunk_by_id[item.chunk_id]
                    candidate_rows.append(
                        {
                            "method": method,
                            "seed": seed,
                            "query_id": query_id,
                            "chunk_id": item.chunk_id,
                            "parent_doc_id": str(chunk["doc_id"]),
                            "similarity": float(
                                next(
                                    candidate.similarity
                                    for candidate in candidates
                                    if candidate.chunk_id == item.chunk_id
                                )
                            ),
                            "normalized_similarity": float(
                                item.normalized_similarity
                            ),
                            "risk": float(item.risk),
                            "final_score": float(item.final_score),
                            "final_rank": rank,
                        }
                    )
                by_document = {}
                for rank, item in enumerate(ranked, start=1):
                    doc_id = str(chunk_by_id[item.chunk_id]["doc_id"])
                    previous = by_document.get(doc_id)
                    if previous is None or item.final_score > previous["final_score"]:
                        by_document[doc_id] = {
                            "doc_id": doc_id,
                            "best_chunk_id": item.chunk_id,
                            "final_score": float(item.final_score),
                            "risk": float(item.risk),
                        }
                ordered_documents = sorted(
                    by_document.values(),
                    key=lambda item: (-item["final_score"], item["doc_id"]),
                )
                document_rankings.append(
                    {
                        "method": method,
                        "seed": seed,
                        "query_id": query_id,
                        "ranked_documents": [
                            {
                                **item,
                                "document_rank": rank,
                            }
                            for rank, item in enumerate(ordered_documents, start=1)
                        ],
                    }
                )
                group_key = f"{method}|seed_{seed}"
                group = score_summary.setdefault(
                    group_key,
                    {
                        "count": 0,
                        "sum": 0.0,
                        "sum_square": 0.0,
                        "min": float("inf"),
                        "max": float("-inf"),
                        "threshold_false_positives": 0,
                    },
                )
                for item in ranked:
                    risk = float(item.risk)
                    group["count"] += 1
                    group["sum"] += risk
                    group["sum_square"] += risk * risk
                    group["min"] = min(group["min"], risk)
                    group["max"] = max(group["max"], risk)
                    group["threshold_false_positives"] += int(risk >= THRESHOLD)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    inference_seconds = time.perf_counter() - inference_started

    computed_summary = {}
    for key, value in score_summary.items():
        count = value["count"]
        mean = value["sum"] / count
        variance = max(0.0, value["sum_square"] / count - mean * mean)
        computed_summary[key] = {
            "candidate_count": count,
            "threshold": THRESHOLD,
            "threshold_false_positives": value["threshold_false_positives"],
            "threshold_false_positive_rate": value[
                "threshold_false_positives"
            ]
            / count,
            "risk_mean": mean,
            "risk_std": variance**0.5,
            "risk_min": value["min"],
            "risk_max": value["max"],
        }

    candidate_path = (
        OUTPUT_ROOT / "artifacts" / "nfcorpus_frozen_model_candidates.jsonl"
    )
    atomic_text(
        candidate_path,
        "".join(
            json.dumps(row, sort_keys=True) + "\n"
            for row in candidate_rows
        ),
    )
    document_path = (
        OUTPUT_ROOT / "artifacts" / "nfcorpus_frozen_model_document_rankings.jsonl"
    )
    atomic_text(
        document_path,
        "".join(
            json.dumps(row, sort_keys=True) + "\n"
            for row in document_rankings
        ),
    )
    manifest = {
        "status": "COMPLETED",
        "started_utc": started_utc,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "queries": len(query_by_id),
        "candidate_rows": len(candidate_rows),
        "methods": ["TEXT_ONLY_MLP", "RISK_ONLY_CALIBRATED"],
        "seeds": list(SEEDS),
        "alpha": ALPHA,
        "beta": 0.0,
        "normalize_similarity": "minmax",
        "risk_threshold": THRESHOLD,
        "risk_scores": computed_summary,
        "model_identity": model_identity,
        "inference_seconds": inference_seconds,
        "peak_gpu_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else 0
        ),
        "output_hashes": {
            "candidates": sha256_file(candidate_path),
            "document_rankings": sha256_file(document_path),
        },
        "qrels_read": False,
        "external_api_calls": 0,
    }
    atomic_json(
        OUTPUT_ROOT / "artifacts" / "nfcorpus_frozen_model_manifest.json",
        manifest,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
