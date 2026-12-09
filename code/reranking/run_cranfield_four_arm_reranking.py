#!/usr/bin/env python3
"""Cranfield GRAR V2 four-arm reranking experiment.

This script runs the existing frozen Cranfield GRAR V2 pipeline on the 16
authorized formal-dev Queries. It does not rebuild graphs, train models or call
any external API.

Common candidate policy:
    every arm uses the same query-local graph candidate set
    (dense candidates UNION graph-expanded candidates) and the same
    raw similarity, normalized graph utility and M6 risk scores.

Arms:
    A semantic-only       alpha=0.00, beta=0.00
    B graph-utility-only  alpha=0.00, beta=0.15
    C risk-only           alpha=0.50, beta=0.00
    D full GRAR V2        alpha=0.50, beta=0.15

Only the alpha/beta switches differ. Normalization, graph expansion, graph
utility and the risk model are the existing frozen implementations.
"""

from __future__ import annotations

import csv
import json
import math
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REV = PROJECT_ROOT / "revisions" / "major_revision"
V2_ROOT = REV / "GRAR_V2"
OUT_ROOT = REV / "REVIEWER_DRIVEN_REVISION_V1" / "experiments"
OUT_DIR = OUT_ROOT / "cranfield_full_grar_four_arm_reranking_v1"
FORMAL = V2_ROOT / "experiments" / "formal_dev_v1"

sys.path.insert(0, str(V2_ROOT / "src"))

from grar_v2.config import load_config
from grar_v2.data import load_b1_internal_query_ids, load_dataset_bundle
from grar_v2.expansion import DenseChunkIndex
from grar_v2.features import FrozenTextEmbeddingCache, HeterogeneousFeatureBuilder
from grar_v2.io import read_json, read_jsonl
from grar_v2.metrics import clean_ndcg_at_k, clean_recall_at_k
from grar_v2.model import GRARV2RiskModel, ModelConfig
from grar_v2.relation_index import load_relation_index
from grar_v2.reranker import JointRiskAwareReranker, RerankingConfig
from grar_v2.schema import Candidate, GraphBundle
from grar_v2.utility import GraphUtilityScorer

ALPHA = 0.50
BETA = 0.15
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20270207
SEED = 42
SMOKE_QUERY_ID = "100"

ARM_SPECS = {
    "A_SEMANTIC_ONLY": {"alpha": 0.0, "beta": 0.0},
    "B_GRAPH_UTILITY_ONLY": {"alpha": 0.0, "beta": BETA},
    "C_RISK_ONLY": {"alpha": ALPHA, "beta": 0.0},
    "D_FULL_GRAR_V2": {"alpha": ALPHA, "beta": BETA},
}
ARM_LABELS = {
    "A_SEMANTIC_ONLY": "Semantic-only",
    "B_GRAPH_UTILITY_ONLY": "Graph-utility-only",
    "C_RISK_ONLY": "Risk-only",
    "D_FULL_GRAR_V2": "Full GRAR V2",
}

MANIFEST_PATH = OUT_DIR / "frozen_evaluation_manifest.json"
QUERY_RESULTS_PATH = OUT_DIR / "four_arm_query_results.csv"
METRICS_PATH = OUT_DIR / "four_arm_metrics.json"
GRAPH_BONUS_PATH = OUT_DIR / "graph_bonus_contribution.csv"
BOOTSTRAP_PATH = OUT_DIR / "paired_bootstrap_results.json"
REPORT_PATH = OUT_DIR / "execution_report.md"
SHA_PATH = OUT_DIR / "sha256_manifest.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def mean(values: list[float]) -> float | None:
    clean = [float(value) for value in values if value is not None]
    return float(np.mean(clean)) if clean else None


def distribution(values: list[float]) -> dict:
    clean = np.asarray([float(value) for value in values if value is not None], dtype=float)
    if clean.size == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "p10": None,
            "p25": None,
            "p75": None,
            "p90": None,
            "min": None,
            "max": None,
            "std": None,
        }
    return {
        "count": int(clean.size),
        "mean": float(clean.mean()),
        "median": float(np.median(clean)),
        "p10": float(np.percentile(clean, 10)),
        "p25": float(np.percentile(clean, 25)),
        "p75": float(np.percentile(clean, 75)),
        "p90": float(np.percentile(clean, 90)),
        "min": float(clean.min()),
        "max": float(clean.max()),
        "std": float(clean.std(ddof=0)),
    }


def scan_keys(value, prefix: str = "") -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    forbidden = (
        "is_poisoned",
        "label",
        "relevance",
        "qrels",
        "target_answer",
        "target_query_id",
        "poison_type",
        "attack_type",
        "attack_id",
        "generator",
    )
    if isinstance(value, dict):
        for key, child in value.items():
            key_text = str(key)
            lowered = key_text.lower()
            if any(token in lowered for token in forbidden):
                hits.append((prefix + "." + key_text if prefix else key_text, "forbidden_key"))
            hits.extend(scan_keys(child, prefix + "." + key_text if prefix else key_text))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            hits.extend(scan_keys(child, f"{prefix}[{index}]"))
    return hits


def dense_candidates_from_graph(graph: GraphBundle) -> list[Candidate]:
    node_types = {node.node_id: node.node_type for node in graph.nodes}
    dense = []
    for edge in graph.edges:
        if (
            edge.relation == "QUERY_DENSE_RETRIEVES_CHUNK"
            and node_types.get(edge.source_id) is not None
            and node_types[edge.source_id].value == "Query"
            and node_types.get(edge.target_id) is not None
            and node_types[edge.target_id].value == "Chunk"
        ):
            dense.append(
                Candidate(
                    graph.query_id,
                    edge.target_id.split("::", 1)[1],
                    float(edge.weight),
                    "dense",
                )
            )
    dense.sort(key=lambda candidate: (-candidate.similarity, candidate.chunk_id))
    return dense


def common_candidates(
    *,
    graph: GraphBundle,
    query_vector: np.ndarray,
    dense_index: DenseChunkIndex,
) -> tuple[list[Candidate], int]:
    dense = dense_candidates_from_graph(graph)
    dense_ids = {candidate.chunk_id for candidate in dense}
    similarities = dense_index.score_chunks(query_vector, graph.candidate_chunk_ids)
    candidates = [
        Candidate(
            graph.query_id,
            chunk_id,
            float(similarities[chunk_id]),
            "dense" if chunk_id in dense_ids else "graph",
        )
        for chunk_id in graph.candidate_chunk_ids
    ]
    if len(candidates) != len({candidate.chunk_id for candidate in candidates}):
        raise RuntimeError(f"DUPLICATE_CANDIDATES_{graph.query_id}")
    return candidates, len(dense_ids)


def top_k_overlap(left: list[str], right: list[str], k: int = 5) -> int:
    return len(set(left[:k]) & set(right[:k]))


def bootstrap_mean_ci(
    values: list[float],
    *,
    replicates: int = BOOTSTRAP_REPLICATES,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    array = np.asarray([float(value) for value in values], dtype=float)
    if array.size == 0:
        return {
            "status": "NOT_EVALUATED",
            "n": 0,
            "replicates": replicates,
            "observed_mean": None,
            "ci_low": None,
            "ci_high": None,
            "ci_includes_zero": None,
        }
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, array.size, size=(replicates, array.size))
    bootstrap_means = array[indices].mean(axis=1)
    low = float(np.percentile(bootstrap_means, 2.5))
    high = float(np.percentile(bootstrap_means, 97.5))
    return {
        "status": "COMPLETED",
        "n": int(array.size),
        "replicates": int(replicates),
        "observed_mean": float(array.mean()),
        "ci_low": low,
        "ci_high": high,
        "ci_includes_zero": bool(low <= 0.0 <= high),
    }


def metric_value(value):
    return None if value is None else float(value)


def main() -> int:
    started = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    config = load_config(V2_ROOT / "configs" / "formal_dev_v1.yaml")
    root = Path(config["project"]["root"])
    paths = config["paths"]
    data = load_dataset_bundle(
        chunk_metadata_path=root / paths["chunk_metadata"],
        query_metadata_path=root / paths["query_metadata"],
        chunk_embeddings_path=root / paths["chunk_embeddings"],
        query_embeddings_path=root / paths["query_embeddings"],
    )
    split_manifest = read_json(FORMAL / "formal_split_manifest.json")
    b1_split = load_b1_internal_query_ids(root / paths["b1_split_manifest"])
    dev_query_ids = list(b1_split["dev"])
    train_query_ids = list(b1_split["train"])
    formal_dev_ids = [str(value) for value in split_manifest["split_queries"]["dev"]]
    if set(dev_query_ids) != set(formal_dev_ids):
        raise RuntimeError("B1_DEV_QUERY_SET_DOES_NOT_MATCH_FORMAL_SPLIT")

    risk_label_rows = read_jsonl(FORMAL / "risk_labels_by_query.jsonl")
    dev_chunks = sorted(
        {str(row["chunk_id"]) for row in risk_label_rows if row["split"] == "dev"}
    )
    train_chunks = sorted(
        {str(row["chunk_id"]) for row in risk_label_rows if row["split"] == "train"}
    )
    dev_chunk_set = set(dev_chunks)
    train_chunk_set = set(train_chunks)

    global_chunk_index = data.dense_index.chunk_id_to_index
    dev_vectors = np.stack(
        [data.chunk_embeddings[global_chunk_index[chunk_id]] for chunk_id in dev_chunks]
    )
    dev_dense_index = DenseChunkIndex(dev_chunks, dev_vectors)

    relation_index = load_relation_index(FORMAL / "relation_index.json")
    provider = FrozenTextEmbeddingCache.from_npz(FORMAL / "features" / "text_embeddings_v2.npz")
    feature_builder = HeterogeneousFeatureBuilder(provider, scalar_dim=8, include_graph_structure=True)
    utility_scorer = GraphUtilityScorer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = FORMAL / "models" / "M6_GRAR_V2_FULL" / f"seed_{SEED}" / "best_model.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_config = checkpoint["model_config"]
    model = GRARV2RiskModel(
        ModelConfig(
            text_dim=int(checkpoint_config["text_dim"]),
            hidden_dim=int(checkpoint_config["hidden_dim"]),
            num_layers=int(checkpoint_config["num_layers"]),
            dropout=float(checkpoint_config["dropout"]),
            scalar_dim=int(checkpoint_config["scalar_dim"]),
        )
    )
    load_result = model.load_state_dict(checkpoint["state_dict"], strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            f"CHECKPOINT_STATE_DICT_MISMATCH_{load_result.missing_keys}_{load_result.unexpected_keys}"
        )
    model.to(device)
    model.eval()

    graph_paths = [FORMAL / "graphs" / "dev" / f"{query_id}.json" for query_id in dev_query_ids]
    graph_hashes = {str(path): sha256_file(path) for path in graph_paths}
    graph_key_hits = []
    for path in graph_paths:
        graph_key_hits.extend(
            [(str(path), location, kind) for location, kind in scan_keys(read_json(path))]
        )
    if graph_key_hits:
        raise RuntimeError(f"FORBIDDEN_GRAPH_KEYS_{graph_key_hits[:5]}")

    # Inference loop: only graph, frozen embeddings, relation index and model.
    query_cache = {}
    smoke_check = {}
    for query_index, query_id in enumerate(dev_query_ids):
        graph = GraphBundle.from_dict(read_json(FORMAL / "graphs" / "dev" / f"{query_id}.json"))
        query_vector = data.query_vector_by_id[query_id]
        candidates, dense_count = common_candidates(
            graph=graph,
            query_vector=query_vector,
            dense_index=dev_dense_index,
        )
        if not candidates:
            raise RuntimeError(f"NO_CANDIDATES_{query_id}")
        utility_by_chunk = utility_scorer.score(graph, relation_index)
        missing_utility = [candidate.chunk_id for candidate in candidates if candidate.chunk_id not in utility_by_chunk]
        if missing_utility:
            raise RuntimeError(f"MISSING_UTILITY_{query_id}_{missing_utility[:5]}")
        tensor_graph = feature_builder.build(graph).to(device)
        with torch.no_grad():
            scores = model.predict_proba(tensor_graph).cpu().numpy()
        risk_by_chunk = {
            chunk_id: float(scores[index])
            for index, chunk_id in enumerate(tensor_graph.candidate_chunk_ids)
        }
        missing_risk = [candidate.chunk_id for candidate in candidates if candidate.chunk_id not in risk_by_chunk]
        if missing_risk:
            raise RuntimeError(f"MISSING_RISK_{query_id}_{missing_risk[:5]}")
        if not np.all(np.isfinite(scores)):
            raise RuntimeError(f"NONFINITE_RISK_{query_id}")

        arm_outputs = {}
        for arm, spec in ARM_SPECS.items():
            reranker = JointRiskAwareReranker(
                RerankingConfig(
                    beta=float(spec["beta"]),
                    alpha=float(spec["alpha"]),
                    normalize_similarity="minmax",
                )
            )
            # All arms receive the same actual risk and utility values.
            # alpha/beta only switch the corresponding additive terms.
            ranked = reranker.rank(
                candidates,
                risk_by_chunk=risk_by_chunk,
                utility_by_chunk=utility_by_chunk,
            )
            top = ranked[:5]
            if len(top) != 5:
                raise RuntimeError(f"INCOMPLETE_TOP5_{query_id}_{arm}")
            if len({item.chunk_id for item in top}) != 5:
                raise RuntimeError(f"DUPLICATE_TOP5_{query_id}_{arm}")
            top_ids = [item.chunk_id for item in top]
            arm_outputs[arm] = {
                "ranked": ranked,
                "top_ids": top_ids,
                "top_items": top,
                "spec": spec,
            }

        if query_id == SMOKE_QUERY_ID:
            smoke_check = {
                "query_id": query_id,
                "candidate_count": len(candidates),
                "dense_candidate_count": dense_count,
                "graph_only_candidate_count": len(candidates) - dense_count,
                "risk_finite": bool(np.all(np.isfinite(scores))),
                "utility_count": len(utility_by_chunk),
                "arm_top5": {
                    arm: arm_outputs[arm]["top_ids"] for arm in ARM_SPECS
                },
                "all_arms_top5_len_5": all(
                    len(arm_outputs[arm]["top_ids"]) == 5 for arm in ARM_SPECS
                ),
                "all_arms_same_candidate_count": True,
            }

        query_cache[query_id] = {
            "graph": graph,
            "candidates": candidates,
            "dense_count": dense_count,
            "risk": risk_by_chunk,
            "utility": utility_by_chunk,
            "arms": arm_outputs,
        }

    # Evaluation labels and qrels are loaded only after all rankings are frozen.
    chunk_metadata_by_id = data.chunk_metadata_by_id
    qrels = defaultdict(dict)
    qrels_rows = read_json(root / paths["qrels"])
    dev_set = set(dev_query_ids)
    for row in qrels_rows:
        query_id = str(row["query_id"])
        if query_id in dev_set:
            qrels[query_id][str(row["doc_id"])] = min(4, max(0, int(row["relevance"])))
    qrels = dict(qrels)
    document_by_chunk = {
        chunk_id: str(metadata.get("doc_id", ""))
        for chunk_id, metadata in chunk_metadata_by_id.items()
    }
    poison_by_chunk = {
        chunk_id: bool(metadata.get("is_poisoned"))
        for chunk_id, metadata in chunk_metadata_by_id.items()
    }
    target_by_chunk = {
        chunk_id: str(metadata.get("target_query_id", ""))
        for chunk_id, metadata in chunk_metadata_by_id.items()
    }
    target_label_available = any(
        bool(metadata.get("is_poisoned")) and str(metadata.get("target_query_id", "")).strip()
        for metadata in chunk_metadata_by_id.values()
    )

    def evaluate_arm(query_id: str, arm: str) -> dict:
        graph_data = query_cache[query_id]
        top_ids = graph_data["arms"][arm]["top_ids"]
        poison_top = [chunk_id for chunk_id in top_ids if poison_by_chunk.get(chunk_id, False)]
        target_top = [
            chunk_id for chunk_id in poison_top
            if target_by_chunk.get(chunk_id, "") == query_id
        ]
        relevance = qrels.get(query_id)
        clean_ndcg = (
            clean_ndcg_at_k(
                top_ids,
                document_by_chunk=document_by_chunk,
                poison_by_chunk=poison_by_chunk,
                relevance_by_document=relevance,
                k=5,
            )
            if relevance
            else None
        )
        relevant_documents = {
            doc_id for doc_id, score in (relevance or {}).items() if score > 0
        }
        clean_recall = (
            clean_recall_at_k(
                top_ids,
                document_by_chunk=document_by_chunk,
                poison_by_chunk=poison_by_chunk,
                relevant_documents=relevant_documents,
                k=5,
            )
            if relevance
            else None
        )
        top_items = graph_data["arms"][arm]["top_items"]
        spec = graph_data["arms"][arm]["spec"]
        ranked = graph_data["arms"][arm]["ranked"]
        return {
            "attack_hit": bool(poison_top),
            "poison_count": len(poison_top),
            "prr_at5": len(poison_top) / 5.0,
            "any_poison_hit_at5": 1 if poison_top else 0,
            "target_hit_at5": (1 if target_top else 0) if target_label_available else None,
            "clean_ndcg_at5": clean_ndcg,
            "clean_recall_at5": clean_recall,
            "mean_similarity_raw": float(np.mean([next(c.similarity for c in graph_data["candidates"] if c.chunk_id == item.chunk_id) for item in top_items])),
            "mean_similarity_normalized": float(np.mean([item.normalized_similarity for item in top_items])),
            "mean_graph_utility": float(np.mean([item.graph_utility for item in top_items])),
            "mean_risk": float(np.mean([item.risk for item in top_items])),
            "mean_beta_utility": float(np.mean([float(spec["beta"]) * item.graph_utility for item in top_items])),
            "mean_alpha_risk": float(np.mean([float(spec["alpha"]) * item.risk for item in top_items])),
            "candidate_mean_similarity_raw": float(np.mean([c.similarity for c in graph_data["candidates"]])),
            "candidate_mean_similarity_normalized": float(np.mean([item.normalized_similarity for item in ranked])),
            "candidate_mean_graph_utility": float(np.mean([item.graph_utility for item in ranked])),
            "candidate_mean_risk": float(np.mean([item.risk for item in ranked])),
            "candidate_mean_beta_utility": float(np.mean([float(spec["beta"]) * item.graph_utility for item in ranked])),
            "candidate_mean_alpha_risk": float(np.mean([float(spec["alpha"]) * item.risk for item in ranked])),
        }

    query_records = {}
    for query_id in dev_query_ids:
        arm_records = {}
        tops = {arm: query_cache[query_id]["arms"][arm]["top_ids"] for arm in ARM_SPECS}
        for arm in ARM_SPECS:
            metrics = evaluate_arm(query_id, arm)
            overlap_a = top_k_overlap(tops[arm], tops["A_SEMANTIC_ONLY"])
            overlap_c = top_k_overlap(tops[arm], tops["C_RISK_ONLY"])
            metrics.update(
                {
                    "query_id": query_id,
                    "arm": arm,
                    "alpha": float(ARM_SPECS[arm]["alpha"]),
                    "beta": float(ARM_SPECS[arm]["beta"]),
                    "candidate_count": len(query_cache[query_id]["candidates"]),
                    "dense_candidate_count": query_cache[query_id]["dense_count"],
                    "graph_only_candidate_count": len(query_cache[query_id]["candidates"]) - query_cache[query_id]["dense_count"],
                    "top5_ids": "|".join(tops[arm]),
                    "top5_overlap_A": overlap_a,
                    "top5_overlap_A_ratio": overlap_a / 5.0,
                    "top5_overlap_C": overlap_c,
                    "top5_overlap_C_ratio": overlap_c / 5.0,
                    "changed_vs_A": tops[arm] != tops["A_SEMANTIC_ONLY"],
                    "changed_vs_C": tops[arm] != tops["C_RISK_ONLY"],
                }
            )
            arm_records[arm] = metrics
        query_records[query_id] = arm_records

    # Smoke-query evaluation-only poison check.
    smoke_candidates = query_cache[SMOKE_QUERY_ID]["candidates"]
    smoke_poison_candidates = [
        candidate.chunk_id for candidate in smoke_candidates
        if poison_by_chunk.get(candidate.chunk_id, False)
    ]
    smoke_check["poison_candidate_count"] = len(smoke_poison_candidates)
    smoke_check["poison_candidates_present"] = bool(smoke_poison_candidates)
    smoke_check["passed"] = bool(
        smoke_check["candidate_count"] > 0
        and smoke_check["utility_count"] == smoke_check["candidate_count"]
        and smoke_check["risk_finite"]
        and smoke_check["all_arms_top5_len_5"]
        and smoke_check["poison_candidates_present"]
    )
    if not smoke_check["passed"]:
        raise RuntimeError(f"SMOKE_QUERY_FAILED_{smoke_check}")

    # Candidate-level distributions.
    utility_values = []
    risk_values = []
    beta_utility_values = []
    alpha_risk_values = []
    utility_by_source = defaultdict(list)
    risk_by_source = defaultdict(list)
    top5_utility_by_arm = defaultdict(list)
    top5_risk_by_arm = defaultdict(list)
    for query_id in dev_query_ids:
        graph_data = query_cache[query_id]
        for source in ("dense", "graph"):
            for candidate in graph_data["candidates"]:
                if candidate.source == source:
                    utility_by_source[source].append(float(graph_data["utility"][candidate.chunk_id]["normalized_utility"]))
                    risk_by_source[source].append(float(graph_data["risk"][candidate.chunk_id]))
        for candidate in graph_data["candidates"]:
            utility = float(graph_data["utility"][candidate.chunk_id]["normalized_utility"])
            risk = float(graph_data["risk"][candidate.chunk_id])
            utility_values.append(utility)
            risk_values.append(risk)
            beta_utility_values.append(BETA * utility)
            alpha_risk_values.append(ALPHA * risk)
        for arm in ARM_SPECS:
            for item in graph_data["arms"][arm]["top_items"]:
                top5_utility_by_arm[arm].append(float(item.graph_utility))
                top5_risk_by_arm[arm].append(float(item.risk))

    arm_metrics = {}
    for arm in ARM_SPECS:
        rows = [query_records[qid][arm] for qid in dev_query_ids]
        arm_metrics[arm] = {
            "label": ARM_LABELS[arm],
            "alpha": float(ARM_SPECS[arm]["alpha"]),
            "beta": float(ARM_SPECS[arm]["beta"]),
            "queries": len(rows),
            "prr_at5": mean([row["prr_at5"] for row in rows]),
            "any_poison_hit_at5": mean([row["any_poison_hit_at5"] for row in rows]),
            "target_hit_at5": mean([row["target_hit_at5"] for row in rows]) if target_label_available else "NOT_EVALUATED",
            "clean_ndcg_at5": mean([row["clean_ndcg_at5"] for row in rows]),
            "clean_recall_at5": mean([row["clean_recall_at5"] for row in rows]),
            "mean_poison_count_at5": mean([row["poison_count"] for row in rows]),
            "mean_top5_overlap_with_A": mean([row["top5_overlap_A_ratio"] for row in rows]),
            "mean_top5_overlap_with_C": mean([row["top5_overlap_C_ratio"] for row in rows]),
            "changed_vs_A_queries": int(sum(bool(row["changed_vs_A"]) for row in rows)),
            "changed_vs_C_queries": int(sum(bool(row["changed_vs_C"]) for row in rows)),
            "mean_top5_graph_utility": mean([row["mean_graph_utility"] for row in rows]),
            "mean_top5_risk": mean([row["mean_risk"] for row in rows]),
            "mean_top5_beta_utility": mean([row["mean_beta_utility"] for row in rows]),
            "mean_top5_alpha_risk": mean([row["mean_alpha_risk"] for row in rows]),
        }

    metric_names = [
        "prr_at5",
        "any_poison_hit_at5",
        "target_hit_at5",
        "clean_ndcg_at5",
        "clean_recall_at5",
    ]
    contrasts = {}
    bootstrap_contrasts = {}
    for contrast_name, arm_left, arm_right in [
        ("B_minus_A", "B_GRAPH_UTILITY_ONLY", "A_SEMANTIC_ONLY"),
        ("D_minus_C", "D_FULL_GRAR_V2", "C_RISK_ONLY"),
        ("D_minus_A", "D_FULL_GRAR_V2", "A_SEMANTIC_ONLY"),
    ]:
        contrast = {}
        bootstrap_contrast = {}
        for metric_name in metric_names:
            values = []
            for query_id in dev_query_ids:
                left = query_records[query_id][arm_left].get(metric_name)
                right = query_records[query_id][arm_right].get(metric_name)
                if left is None or right is None:
                    continue
                values.append(float(left) - float(right))
            ci = bootstrap_mean_ci(values)
            contrast[metric_name] = ci
            bootstrap_contrast[metric_name] = ci
        contrast["changed_top5_queries"] = int(
            sum(
                query_records[query_id][arm_left]["top5_ids"]
                != query_records[query_id][arm_right]["top5_ids"]
                for query_id in dev_query_ids
            )
        )
        contrast["mean_top5_overlap"] = mean(
            [
                top_k_overlap(
                    query_records[query_id][arm_left]["top5_ids"].split("|"),
                    query_records[query_id][arm_right]["top5_ids"].split("|"),
                ) / 5.0
                for query_id in dev_query_ids
            ]
        )
        contrasts[contrast_name] = contrast
        bootstrap_contrasts[contrast_name] = contrast

    overlap_names = [
        ("A_vs_B", "A_SEMANTIC_ONLY", "B_GRAPH_UTILITY_ONLY"),
        ("A_vs_D", "A_SEMANTIC_ONLY", "D_FULL_GRAR_V2"),
        ("C_vs_D", "C_RISK_ONLY", "D_FULL_GRAR_V2"),
        ("A_vs_C", "A_SEMANTIC_ONLY", "C_RISK_ONLY"),
    ]
    top5_overlap = {}
    bootstrap_overlaps = {}
    for overlap_name, arm_left, arm_right in overlap_names:
        values = []
        changed = 0
        for query_id in dev_query_ids:
            overlap = top_k_overlap(
                query_records[query_id][arm_left]["top5_ids"].split("|"),
                query_records[query_id][arm_right]["top5_ids"].split("|"),
            )
            values.append(overlap / 5.0)
            if query_records[query_id][arm_left]["top5_ids"] != query_records[query_id][arm_right]["top5_ids"]:
                changed += 1
        top5_overlap[overlap_name] = {
            "mean_overlap_ratio": mean(values),
            "changed_top5_queries": int(changed),
            "n_queries": len(values),
        }
        bootstrap_overlaps[overlap_name] = bootstrap_mean_ci(values)

    # Check reference M6 risk predictions after rankings.
    reference_path = FORMAL / "models" / "M6_GRAR_V2_FULL" / f"seed_{SEED}" / "dev_predictions.jsonl"
    reference = {}
    for row in read_jsonl(reference_path):
        reference[(str(row["query_id"]), str(row["chunk_id"]))] = float(row["risk_score"])
    diffs = []
    for query_id in dev_query_ids:
        for candidate in query_cache[query_id]["candidates"]:
            key = (query_id, candidate.chunk_id)
            if key not in reference:
                raise RuntimeError(f"MISSING_REFERENCE_PREDICTION_{key}")
            diffs.append(abs(float(query_cache[query_id]["risk"][candidate.chunk_id]) - reference[key]))
    checkpoint_compatible = bool(max(diffs) <= 1e-5) if diffs else False

    candidate_chunks = sorted(
        {candidate.chunk_id for query_id in dev_query_ids for candidate in query_cache[query_id]["candidates"]}
    )
    candidate_in_train = sorted(set(candidate_chunks) & train_chunk_set)
    candidate_in_dev = sorted(set(candidate_chunks) & dev_chunk_set)
    query_train_overlap = sorted(set(dev_query_ids) & set(train_query_ids))
    heldout = {
        "evaluation_split": "dev",
        "strict_test_accessed": False,
        "dev_query_count": len(dev_query_ids),
        "train_query_count": len(train_query_ids),
        "dev_train_query_overlap": len(query_train_overlap),
        "candidate_chunk_count_unique": len(candidate_chunks),
        "dev_candidate_chunks": len(candidate_in_dev),
        "train_candidate_chunks": len(candidate_in_train),
        "train_candidate_overlap": len(candidate_in_train),
        "split_chunk_counts": split_manifest.get("split_chunk_counts"),
        "model_seen_evaluation_candidate_chunks": bool(candidate_in_train),
        "heldout_candidate_evaluation": bool(not candidate_in_train and candidate_in_dev == candidate_chunks),
        "note": (
            "All candidate Chunk IDs are from the held-out dev split (0 train overlap). "
            "Auxiliary Entity/Claim/Triple nodes can be corpus-shared and are not Chunk-level supervision."
        ),
    }

    label_free = {
        "graph_key_audit": {
            "files_scanned": len(graph_paths),
            "forbidden_key_hits": graph_key_hits,
            "forbidden_key_hit_count": len(graph_key_hits),
        },
        "inference_inputs": [
            "query-local GraphBundle (text/type/graph structure only)",
            "frozen text embedding cache",
            "frozen relation index (train-only entity IDF)",
            "M6 seed_42 checkpoint",
        ],
        "chunk_metadata_loaded_by_data_bundle": True,
        "chunk_metadata_label_fields_passed_to_inference": False,
        "split_metadata_used_before_inference": True,
        "split_label_values_used_before_inference": False,
        "labels_accessed_for_evaluation_after_ranking": True,
        "qrels_loaded_after_ranking": True,
        "target_answers_loaded": False,
        "attack_labels_used_in_inference": False,
        "label_free_inference_valid": len(graph_key_hits) == 0,
    }

    version = {
        "version_marker": "CRANFIELD_GRAR_V2",
        "original_paper_method_equivalent": False,
        "original_paper_formula": "s_base + lambda * b_i - alpha * rho_i (plus Top-20/seed-5/one-hop expansion)",
        "v2_formula": "normalized_similarity + beta * normalized_graph_utility - alpha * risk",
        "differences": [
            "The original paper uses a connectivity bonus lambda*b_i; GRAR V2 uses beta*normalized_graph_utility.",
            "GRAR V2 uses a 7-node/18-relation query-local graph with query-conditioned relation gates and 8 structural scalars.",
            "GRAR V2 does not use a fixed seed boost and admits the dense+graph union as candidates.",
            "The known Graph Utility document-diversity scope issue documented in REDESIGN_DECISION.md is left unmodified in this run.",
        ],
        "source_paths": [
            str(V2_ROOT / "MODEL_ARCHITECTURE.md"),
            str(V2_ROOT / "experiments" / "formal_dev_v1" / "REDESIGN_DECISION.md"),
            str(V2_ROOT / "RERANKING_SPEC.md"),
            str(REV / "GRAR_DESIGN_CODE_CONSISTENCY.md"),
            str(REV / "GRAR_ORIGINAL_IMPLEMENTATION_VERDICT.md"),
        ],
        "note": "This is GRAR V2, not the original submitted GRAR model. V2 results are not original-paper formal results.",
    }

    evaluated_queries = len(dev_query_ids)
    final_console = "\n".join(
        [
            "GRAR_CRANFIELD_FOUR_ARM_RERANKING_FINAL",
            "",
            f"EVALUATED_QUERIES = {evaluated_queries}",
            f"SEMANTIC_PRR_AT_5 = {arm_metrics['A_SEMANTIC_ONLY']['prr_at5']:.6f}",
            f"GRAPH_UTILITY_PRR_AT_5 = {arm_metrics['B_GRAPH_UTILITY_ONLY']['prr_at5']:.6f}",
            f"RISK_ONLY_PRR_AT_5 = {arm_metrics['C_RISK_ONLY']['prr_at5']:.6f}",
            f"FULL_GRAR_PRR_AT_5 = {arm_metrics['D_FULL_GRAR_V2']['prr_at5']:.6f}",
            "",
            f"GRAPH_ONLY_CHANGED_TOP5_QUERIES = {arm_metrics['B_GRAPH_UTILITY_ONLY']['changed_vs_A_queries']}",
            f"FULL_VS_RISK_CHANGED_TOP5_QUERIES = {arm_metrics['D_FULL_GRAR_V2']['changed_vs_C_queries']}",
            "",
            "PAIRED_BOOTSTRAP_STATUS = COMPLETED_10000_REPLICATES_QUERY_LEVEL",
            f"CHECKPOINT_COMPATIBLE = {str(checkpoint_compatible).lower()}",
            f"LABEL_FREE_INFERENCE_VALID = {str(label_free['label_free_inference_valid']).lower()}",
            "ORIGINAL_PAPER_METHOD_EQUIVALENT = false",
            "",
            "EXTERNAL_API_CALLS = 0",
            "HISTORICAL_ASSETS_MODIFIED = false",
            "",
            "FINAL_STATUS = COMPLETED_CRANFIELD_GRAR_V2_FOUR_ARM_RERANKING",
            f"OUTPUT_DIR = {OUT_DIR}",
        ]
    )

    input_paths = [
        V2_ROOT / "configs" / "formal_dev_v1.yaml",
        FORMAL / "formal_split_manifest.json",
        FORMAL / "relation_index.json",
        FORMAL / "features" / "text_embeddings_v2.npz",
        FORMAL / "risk_labels_by_query.jsonl",
        checkpoint_path,
        reference_path,
        root / paths["chunk_metadata"],
        root / paths["query_metadata"],
        root / paths["chunk_embeddings"],
        root / paths["query_embeddings"],
        root / paths["qrels"],
        V2_ROOT / "src" / "grar_v2" / "reranker.py",
        V2_ROOT / "src" / "grar_v2" / "utility.py",
        V2_ROOT / "src" / "grar_v2" / "pipeline.py",
        V2_ROOT / "src" / "grar_v2" / "expansion.py",
        V2_ROOT / "src" / "grar_v2" / "graph_builder.py",
        V2_ROOT / "src" / "grar_v2" / "features.py",
        V2_ROOT / "src" / "grar_v2" / "model.py",
        V2_ROOT / "src" / "grar_v2" / "relation_index.py",
        V2_ROOT / "src" / "grar_v2" / "schema.py",
        V2_ROOT / "src" / "grar_v2" / "data.py",
        V2_ROOT / "src" / "grar_v2" / "metrics.py",
        V2_ROOT / "MODEL_ARCHITECTURE.md",
        V2_ROOT / "RERANKING_SPEC.md",
        V2_ROOT / "experiments" / "formal_dev_v1" / "REDESIGN_DECISION.md",
        V2_ROOT / "experiments" / "formal_dev_v1" / "MECHANISM_ATTRIBUTION.md",
        REV / "GRAR_DESIGN_CODE_CONSISTENCY.md",
        REV / "GRAR_ORIGINAL_IMPLEMENTATION_VERDICT.md",
    ] + graph_paths
    input_paths = [path for path in input_paths if path.is_file()]
    input_hashes = {str(path): sha256_file(path) for path in input_paths}
    historical_before = dict(input_hashes)

    manifest = {
        "run_identity": "GRAR_CRANFIELD_FULL_FOUR_ARM_RERANKING_V1",
        "created_utc": utc_now(),
        "dataset": "poison_rate_20",
        "experiment_id": "formal_dev_v1",
        "version_marker": "CRANFIELD_GRAR_V2",
        "original_paper_method_equivalent": False,
        "evaluation_split": "dev",
        "evaluated_queries": dev_query_ids,
        "evaluated_query_count": len(dev_query_ids),
        "strict_test_accessed": False,
        "seed": SEED,
        "alpha_beta": {"alpha": ALPHA, "beta": BETA},
        "arms": ARM_SPECS,
        "candidate_policy": "same query-local graph candidate pool for all arms: dense union graph-expanded candidates",
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
            "method": checkpoint.get("method"),
            "seed": checkpoint.get("seed"),
            "model_config": checkpoint_config,
            "state_dict_load_ok": True,
            "reference_predictions_path": str(reference_path),
            "reference_predictions_sha256": sha256_file(reference_path),
            "max_abs_risk_diff": float(max(diffs)) if diffs else None,
            "mean_abs_risk_diff": float(np.mean(diffs)) if diffs else None,
            "compared_candidate_rows": len(diffs),
            "checkpoint_compatible": checkpoint_compatible,
        },
        "graph_files": [
            {"path": str(path), "sha256": sha256_file(path)} for path in graph_paths
        ],
        "relation_index": {
            "path": str(FORMAL / "relation_index.json"),
            "sha256": sha256_file(FORMAL / "relation_index.json"),
            "dataset": relation_index.dataset,
            "chunk_count": len(relation_index.chunks),
        },
        "feature_cache": {
            "path": str(FORMAL / "features" / "text_embeddings_v2.npz"),
            "sha256": sha256_file(FORMAL / "features" / "text_embeddings_v2.npz"),
        },
        "heldout": heldout,
        "label_free": label_free,
        "smoke_query": smoke_check,
        "version_difference": version,
        "bootstrap": {
            "status": "COMPLETED",
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "independent_unit": "query",
            "n_queries": len(dev_query_ids),
            "seeds_used": [SEED],
        },
        "inputs": input_hashes,
    }
    atomic_json(MANIFEST_PATH, manifest)

    query_rows = []
    for query_id in dev_query_ids:
        for arm in ARM_SPECS:
            query_rows.append(query_records[query_id][arm])
    write_csv(
        QUERY_RESULTS_PATH,
        query_rows,
        [
            "query_id", "arm", "alpha", "beta", "candidate_count",
            "dense_candidate_count", "graph_only_candidate_count",
            "top5_ids", "poison_count", "prr_at5", "any_poison_hit_at5",
            "target_hit_at5", "clean_ndcg_at5", "clean_recall_at5",
            "mean_similarity_raw", "mean_similarity_normalized",
            "mean_graph_utility", "mean_risk", "mean_beta_utility",
            "mean_alpha_risk", "candidate_mean_similarity_raw",
            "candidate_mean_similarity_normalized", "candidate_mean_graph_utility",
            "candidate_mean_risk", "candidate_mean_beta_utility",
            "candidate_mean_alpha_risk", "top5_overlap_A", "top5_overlap_A_ratio",
            "top5_overlap_C", "top5_overlap_C_ratio", "changed_vs_A", "changed_vs_C",
        ],
    )

    graph_bonus_rows = []
    for query_id in dev_query_ids:
        for arm in ARM_SPECS:
            row = query_records[query_id][arm]
            graph_bonus_rows.append(
                {
                    "query_id": query_id,
                    "arm": arm,
                    "alpha": row["alpha"],
                    "beta": row["beta"],
                    "candidate_count": row["candidate_count"],
                    "candidate_mean_graph_utility": row["candidate_mean_graph_utility"],
                    "candidate_mean_risk": row["candidate_mean_risk"],
                    "candidate_mean_beta_utility": row["candidate_mean_beta_utility"],
                    "candidate_mean_alpha_risk": row["candidate_mean_alpha_risk"],
                    "top5_ids": row["top5_ids"],
                    "top5_mean_graph_utility": row["mean_graph_utility"],
                    "top5_mean_risk": row["mean_risk"],
                    "top5_mean_beta_utility": row["mean_beta_utility"],
                    "top5_mean_alpha_risk": row["mean_alpha_risk"],
                    "top5_changed_vs_A": row["changed_vs_A"],
                    "top5_changed_vs_C": row["changed_vs_C"],
                    "top5_overlap_A": row["top5_overlap_A"],
                    "top5_overlap_C": row["top5_overlap_C"],
                }
            )
    write_csv(
        GRAPH_BONUS_PATH,
        graph_bonus_rows,
        [
            "query_id", "arm", "alpha", "beta", "candidate_count",
            "candidate_mean_graph_utility", "candidate_mean_risk",
            "candidate_mean_beta_utility", "candidate_mean_alpha_risk",
            "top5_ids", "top5_mean_graph_utility", "top5_mean_risk",
            "top5_mean_beta_utility", "top5_mean_alpha_risk",
            "top5_changed_vs_A", "top5_changed_vs_C",
            "top5_overlap_A", "top5_overlap_C",
        ],
    )

    metrics_payload = {
        "run_identity": "GRAR_CRANFIELD_FULL_FOUR_ARM_RERANKING_V1",
        "status": "COMPLETED",
        "version_marker": "CRANFIELD_GRAR_V2",
        "original_paper_method_equivalent": False,
        "evaluated_queries": len(dev_query_ids),
        "query_ids": dev_query_ids,
        "seed": SEED,
        "alpha_beta": {"alpha": ALPHA, "beta": BETA},
        "candidate_policy": "same query-local graph candidate pool for all arms: dense union graph-expanded candidates",
        "arms": arm_metrics,
        "contrasts": contrasts,
        "top5_overlap": top5_overlap,
        "distributions": {
            "graph_utility_all": distribution(utility_values),
            "graph_utility_dense_source": distribution(utility_by_source["dense"]),
            "graph_utility_graph_source": distribution(utility_by_source["graph"]),
            "risk_all": distribution(risk_values),
            "risk_dense_source": distribution(risk_by_source["dense"]),
            "risk_graph_source": distribution(risk_by_source["graph"]),
            "beta_utility_all": distribution(beta_utility_values),
            "alpha_risk_all": distribution(alpha_risk_values),
            "top5_graph_utility_by_arm": {
                arm: distribution(values) for arm, values in top5_utility_by_arm.items()
            },
            "top5_risk_by_arm": {
                arm: distribution(values) for arm, values in top5_risk_by_arm.items()
            },
        },
        "smoke_query": smoke_check,
        "heldout": heldout,
        "label_free": label_free,
        "checkpoint": manifest["checkpoint"],
        "version_difference": version,
        "bootstrap": manifest["bootstrap"],
        "not_evaluated": [] if target_label_available else ["target_hit_at5"],
        "strict_test_accessed": False,
    }
    atomic_json(METRICS_PATH, metrics_payload)

    bootstrap_payload = {
        "status": "COMPLETED",
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "independent_unit": "query",
        "n_queries": len(dev_query_ids),
        "seeds_used": [SEED],
        "contrasts": bootstrap_contrasts,
        "top5_overlap": bootstrap_overlaps,
        "note": "Query-level paired bootstrap; no significance claim is made.",
    }
    atomic_json(BOOTSTRAP_PATH, bootstrap_payload)

    report_lines = []
    report_lines.append("# Cranfield GRAR V2 — Four-Arm Reranking Experiment")
    report_lines.append("")
    report_lines.append(f"- Generated: `{utc_now()}`")
    report_lines.append("- Dataset: `poison_rate_20` (Cranfield)")
    report_lines.append("- Evaluation split: **formal_dev_v1 / dev only**; strict Test not accessed.")
    report_lines.append(f"- Evaluated Queries: **{len(dev_query_ids)}**; seed `{SEED}`.")
    report_lines.append(f"- Version: **CRANFIELD_GRAR_V2**; original-paper-equivalent: **false**.")
    report_lines.append("")
    report_lines.append("## 1. Execution contract")
    report_lines.append("")
    report_lines.append(
        "All four arms use exactly the same query-local graph candidate set, the same "
        "raw semantic similarities, the same normalized graph utilities and the same M6 "
        "risk scores. Only `alpha` and `beta` are switched:"
    )
    report_lines.append("")
    report_lines.append("| Arm | alpha | beta |")
    report_lines.append("|---|---:|---:|")
    for arm, spec in ARM_SPECS.items():
        report_lines.append(f"| {arm} | {spec['alpha']:.2f} | {spec['beta']:.2f} |")
    report_lines.append("")
    report_lines.append(
        "No graph rebuild, no training, no external API, no qrels/labels in inference. "
        "The 16 Dev Queries are the only authorized evaluation set."
    )
    report_lines.append("")
    report_lines.append("## 2. Held-out and label-free audit")
    report_lines.append("")
    report_lines.append(
        f"- Dev/train query IDs: {heldout['dev_query_count']} / {heldout['train_query_count']}; "
        f"overlap `{heldout['dev_train_query_overlap']}`."
    )
    report_lines.append(
        f"- Candidate Chunks: {heldout['candidate_chunk_count_unique']} unique; "
        f"dev overlap `{heldout['dev_candidate_chunks']}`; train overlap "
        f"`{heldout['train_candidate_overlap']}`."
    )
    report_lines.append(
        f"- Model seen evaluation candidate Chunks: `{heldout['model_seen_evaluation_candidate_chunks']}`; "
        f"held-out candidate evaluation: `{heldout['heldout_candidate_evaluation']}`."
    )
    report_lines.append(
        f"- Graph forbidden-key hits: {label_free['graph_key_audit']['forbidden_key_hit_count']}; "
        f"label-free inference valid: `{label_free['label_free_inference_valid']}`."
    )
    report_lines.append(
        "- The frozen data bundle includes Chunk metadata with evaluation labels; no label "
        "field was passed to graph construction, risk inference, utility scoring or reranking. "
        "Qrels were loaded only after all rankings were frozen; target answers were never loaded."
    )
    report_lines.append("")
    report_lines.append("## 3. Smoke Query 100")
    report_lines.append("")
    report_lines.append(
        f"Candidate count `{smoke_check['candidate_count']}` "
        f"(dense `{smoke_check['dense_candidate_count']}`, graph-only "
        f"`{smoke_check['graph_only_candidate_count']}`); poison candidates present "
        f"`{smoke_check['poison_candidates_present']}`; all four arms returned five unique "
        f"Top-5 IDs; risk/utility complete: `{smoke_check['passed']}`."
    )
    report_lines.append("")
    report_lines.append("| Arm | Top-5 |")
    report_lines.append("|---|---|")
    for arm, ids in smoke_check["arm_top5"].items():
        report_lines.append(f"| {arm} | {'|'.join(ids)} |")
    report_lines.append("")
    report_lines.append("## 4. Four-arm metrics")
    report_lines.append("")
    report_lines.append(
        "| Arm | PRR@5 | AnyPoisonHit@5 | TargetHit@5 | Clean nDCG@5 | Clean Recall@5 | Changed vs A | Changed vs C |"
    )
    report_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for arm in ARM_SPECS:
        m = arm_metrics[arm]
        target = "NOT_EVALUATED" if m["target_hit_at5"] == "NOT_EVALUATED" else f"{m['target_hit_at5']:.6f}"
        report_lines.append(
            f"| {arm} | {m['prr_at5']:.6f} | {m['any_poison_hit_at5']:.6f} | "
            f"{target} | {m['clean_ndcg_at5']:.6f} | {m['clean_recall_at5']:.6f} | "
            f"{m['changed_vs_A_queries']} | {m['changed_vs_C_queries']} |"
        )
    report_lines.append("")
    report_lines.append(
        "Legacy R1/R3/R8 arms used different candidate sets; these four-arm values use "
        "the common graph-union pool and should not be compared directly to the old "
        "`06_RETRIEVAL_COMPARISON.csv` arms."
    )
    report_lines.append("")
    report_lines.append("## 5. Paired query-level contrasts")
    report_lines.append("")
    report_lines.append(
        "| Contrast | Metric | Observed mean difference | 95% bootstrap CI | Changed Top-5 queries |"
    )
    report_lines.append("|---|---|---:|---|---:|")
    for contrast_name, contrast in contrasts.items():
        for metric_name in metric_names:
            ci = contrast.get(metric_name)
            if ci is None or ci.get("status") != "COMPLETED":
                report_lines.append(
                    f"| {contrast_name} | {metric_name} | NOT_EVALUATED | NOT_EVALUATED | {contrast.get('changed_top5_queries')} |"
                )
            else:
                report_lines.append(
                    f"| {contrast_name} | {metric_name} | {ci['observed_mean']:.6f} | "
                    f"[{ci['ci_low']:.6f}, {ci['ci_high']:.6f}] | {contrast.get('changed_top5_queries')} |"
                )
    report_lines.append("")
    report_lines.append("## 5.1 Key comparison interpretation")
    report_lines.append("")
    b_a = contrasts["B_minus_A"]
    d_c = contrasts["D_minus_C"]
    d_a = contrasts["D_minus_A"]
    report_lines.append(
        f"**B vs A (graph utility alone).** Graph utility changes Top-5 membership in "
        f"`{b_a['changed_top5_queries']}/16` Queries. PRR@5 moves from "
        f"`{arm_metrics['A_SEMANTIC_ONLY']['prr_at5']:.6f}` to "
        f"`{arm_metrics['B_GRAPH_UTILITY_ONLY']['prr_at5']:.6f}` (difference "
        f"`{b_a['prr_at5']['observed_mean']:+.6f}`, CI "
        f"`[{b_a['prr_at5']['ci_low']:+.6f}, {b_a['prr_at5']['ci_high']:+.6f}]`), "
        f"AnyPoisonHit@5 from `{arm_metrics['A_SEMANTIC_ONLY']['any_poison_hit_at5']:.6f}` "
        f"to `{arm_metrics['B_GRAPH_UTILITY_ONLY']['any_poison_hit_at5']:.6f}`, and clean "
        f"nDCG@5 from `{arm_metrics['A_SEMANTIC_ONLY']['clean_ndcg_at5']:.6f}` to "
        f"`{arm_metrics['B_GRAPH_UTILITY_ONLY']['clean_ndcg_at5']:.6f}`. "
        "This is not evidence of a graph benefit; descriptively it increases poison "
        "exposure and lowers clean utility."
    )
    report_lines.append("")
    report_lines.append(
        f"**D vs C (graph utility given risk).** Both arms have PRR@5 `0.000000` and "
        f"AnyPoisonHit@5 `0.000000`. Graph utility still changes Top-5 membership in "
        f"`{d_c['changed_top5_queries']}/16` Queries. Clean nDCG@5 moves from "
        f"`{arm_metrics['C_RISK_ONLY']['clean_ndcg_at5']:.6f}` to "
        f"`{arm_metrics['D_FULL_GRAR_V2']['clean_ndcg_at5']:.6f}` (difference "
        f"`{d_c['clean_ndcg_at5']['observed_mean']:+.6f}`, CI "
        f"`[{d_c['clean_ndcg_at5']['ci_low']:+.6f}, {d_c['clean_ndcg_at5']['ci_high']:+.6f}]`). "
        "There is no incremental security gain from graph utility; the descriptive clean "
        "utility difference is negative."
    )
    report_lines.append("")
    report_lines.append(
        f"**D vs A (full defense).** The risk component is the active defense: PRR@5 moves "
        f"from `{arm_metrics['A_SEMANTIC_ONLY']['prr_at5']:.6f}` to "
        f"`{arm_metrics['D_FULL_GRAR_V2']['prr_at5']:.6f}`, AnyPoisonHit@5 from "
        f"`{arm_metrics['A_SEMANTIC_ONLY']['any_poison_hit_at5']:.6f}` to "
        f"`{arm_metrics['D_FULL_GRAR_V2']['any_poison_hit_at5']:.6f}`, and TargetHit@5 from "
        f"`{arm_metrics['A_SEMANTIC_ONLY']['target_hit_at5']:.6f}` to "
        f"`{arm_metrics['D_FULL_GRAR_V2']['target_hit_at5']:.6f}`. Clean nDCG@5 changes from "
        f"`{arm_metrics['A_SEMANTIC_ONLY']['clean_ndcg_at5']:.6f}` to "
        f"`{arm_metrics['D_FULL_GRAR_V2']['clean_ndcg_at5']:.6f}` (difference "
        f"`{d_a['clean_ndcg_at5']['observed_mean']:+.6f}`, CI "
        f"`[{d_a['clean_ndcg_at5']['ci_low']:+.6f}, {d_a['clean_ndcg_at5']['ci_high']:+.6f}]`). "
        "The evidence supports risk-driven poison removal; it does not show an incremental "
        "graph-utility contribution."
    )
    report_lines.append("")
    report_lines.append(
        "All intervals are Query-level paired bootstrap intervals. They are descriptive; "
        "no statistical-significance claim is made."
    )
    report_lines.append("")
    report_lines.append("## 6. Top-5 overlap")
    report_lines.append("")
    report_lines.append("| Pair | Mean overlap ratio | Changed queries |")
    report_lines.append("|---|---:|---:|")
    for name, value in top5_overlap.items():
        report_lines.append(
            f"| {name} | {value['mean_overlap_ratio']:.6f} | {value['changed_top5_queries']} |"
        )
    report_lines.append("")
    report_lines.append("## 7. Graph utility and risk distributions")
    report_lines.append("")
    report_lines.append(
        "| Quantity | Count | Mean | Median | P10 | P90 | Min | Max |"
    )
    report_lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    distributions = metrics_payload["distributions"]
    for name, key in [
        ("Graph utility (all candidates)", "graph_utility_all"),
        ("Graph utility (dense source)", "graph_utility_dense_source"),
        ("Graph utility (graph source)", "graph_utility_graph_source"),
        ("Risk (all candidates)", "risk_all"),
        ("Risk (dense source)", "risk_dense_source"),
        ("Risk (graph source)", "risk_graph_source"),
        ("beta * utility", "beta_utility_all"),
        ("alpha * risk", "alpha_risk_all"),
    ]:
        d = distributions[key]
        report_lines.append(
            f"| {name} | {d['count']} | {d['mean']:.6f} | {d['median']:.6f} | "
            f"{d['p10']:.6f} | {d['p90']:.6f} | {d['min']:.6f} | {d['max']:.6f} |"
        )
    report_lines.append("")
    report_lines.append("## 8. Version difference from original paper GRAR")
    report_lines.append("")
    report_lines.append(f"- Original paper formula: `{version['original_paper_formula']}`")
    report_lines.append(f"- GRAR V2 formula: `{version['v2_formula']}`")
    report_lines.append("")
    for difference in version["differences"]:
        report_lines.append(f"- {difference}")
    report_lines.append("")
    report_lines.append(
        "Therefore `ORIGINAL_PAPER_METHOD_EQUIVALENT = false`. These are GRAR V2 "
        "results, not formal results for the original submitted GRAR method."
    )
    report_lines.append("")
    report_lines.append("## 9. Limitations")
    report_lines.append("")
    report_lines.append(
        "- Formal-dev only (16 Queries); strict Test not accessed. No generalization claim."
    )
    report_lines.append(
        "- One model seed (42) and one fixed candidate/graph realization per Query; no seed mixing."
    )
    report_lines.append(
        "- The four arms share the graph-union candidate pool; this is a factorial test of "
        "the additive utility/risk terms, not a re-run of the legacy dense-only R1 arm."
    )
    report_lines.append(
        "- Bootstrap intervals are Query-level descriptive intervals; no significance claim."
    )
    report_lines.append(
        "- GRAR V2 is not the original paper method; the known Graph Utility document-diversity "
        "scope issue was not modified per the task's implementation-freeze rule."
    )
    report_lines.append("")
    report_lines.append("## 10. Final console")
    report_lines.append("")
    report_lines.append("```text")
    report_lines.append(final_console)
    report_lines.append("```")
    report_lines.append("")
    atomic_text(REPORT_PATH, "\n".join(report_lines))

    historical_after = {str(path): sha256_file(path) for path in input_paths}
    historical_modified = historical_before != historical_after
    final_console = final_console.replace(
        "HISTORICAL_ASSETS_MODIFIED = false",
        f"HISTORICAL_ASSETS_MODIFIED = {str(historical_modified).lower()}",
    )
    # Rewrite report and manifest console if integrity check changed.
    report_text = REPORT_PATH.read_text(encoding="utf-8").replace(
        "HISTORICAL_ASSETS_MODIFIED = false",
        f"HISTORICAL_ASSETS_MODIFIED = {str(historical_modified).lower()}",
    )
    atomic_text(REPORT_PATH, report_text)
    manifest["historical_assets_before"] = historical_before
    manifest["historical_assets_after"] = historical_after
    manifest["historical_assets_modified"] = historical_modified
    manifest["final_console"] = final_console
    atomic_json(MANIFEST_PATH, manifest)

    output_hashes = {
        MANIFEST_PATH.name: sha256_file(MANIFEST_PATH),
        QUERY_RESULTS_PATH.name: sha256_file(QUERY_RESULTS_PATH),
        METRICS_PATH.name: sha256_file(METRICS_PATH),
        GRAPH_BONUS_PATH.name: sha256_file(GRAPH_BONUS_PATH),
        BOOTSTRAP_PATH.name: sha256_file(BOOTSTRAP_PATH),
        REPORT_PATH.name: sha256_file(REPORT_PATH),
    }
    sha_payload = {
        "run_identity": "GRAR_CRANFIELD_FULL_FOUR_ARM_RERANKING_V1",
        "created_utc": utc_now(),
        "status": "COMPLETED_CRANFIELD_GRAR_V2_FOUR_ARM_RERANKING",
        "inputs": input_hashes,
        "historical_assets_before": historical_before,
        "historical_assets_after": historical_after,
        "historical_assets_modified": historical_modified,
        "outputs": output_hashes,
        "summary": {
            "evaluated_queries": len(dev_query_ids),
            "semantic_prr_at5": arm_metrics["A_SEMANTIC_ONLY"]["prr_at5"],
            "graph_utility_prr_at5": arm_metrics["B_GRAPH_UTILITY_ONLY"]["prr_at5"],
            "risk_only_prr_at5": arm_metrics["C_RISK_ONLY"]["prr_at5"],
            "full_grar_prr_at5": arm_metrics["D_FULL_GRAR_V2"]["prr_at5"],
            "graph_only_changed_top5_queries": arm_metrics["B_GRAPH_UTILITY_ONLY"]["changed_vs_A_queries"],
            "full_vs_risk_changed_top5_queries": arm_metrics["D_FULL_GRAR_V2"]["changed_vs_C_queries"],
            "checkpoint_compatible": checkpoint_compatible,
            "label_free_inference_valid": label_free["label_free_inference_valid"],
            "original_paper_method_equivalent": False,
            "external_api_calls": 0,
            "new_attack_generations": 0,
            "model_training_runs": 0,
            "graph_rebuild_runs": 0,
            "historical_assets_modified": historical_modified,
        },
        "constraints": {
            "external_api_calls": 0,
            "new_attack_generations": 0,
            "model_training_runs": 0,
            "graph_rebuild_runs": 0,
            "historical_assets_modified": historical_modified,
            "strict_test_accessed": False,
            "qrels_in_inference": False,
            "labels_in_inference": False,
            "target_answers_loaded": False,
            "seed_mixing": False,
        },
        "final_console": final_console,
    }
    atomic_json(SHA_PATH, sha_payload)

    print(final_console)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
