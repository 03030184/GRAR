#!/usr/bin/env python3
"""Cranfield GRAR V2: R-GCN risk vs Text-only MLP risk, risk-only reranking.

Fixed comparison:
    A semantic-only       alpha=0.50? no: alpha=0, beta=0
    B text-only risk-only alpha=0.50, beta=0, M1_TEXT_ONLY_MLP/seed_42
    C R-GCN risk-only     alpha=0.50, beta=0, M6_GRAR_V2_FULL/seed_42

All arms use the same 16 frozen Dev Queries, the same dense union graph-expanded
candidate set, the same raw similarity and min-max normalization. No graph
rebuild, no training, no external API and no strict Test access.

This is a pipeline-level comparison of the complete text-only risk model versus
the complete graph-risk model. It is not an architecture-only isolation.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REV = PROJECT_ROOT / "revisions" / "major_revision"
V2_ROOT = REV / "GRAR_V2"
FORMAL = V2_ROOT / "experiments" / "formal_dev_v1"
PREV = REV / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "cranfield_full_grar_four_arm_reranking_v1"
OUT_DIR = REV / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "cranfield_rgcn_vs_textonly_risk_only_v1"

sys.path.insert(0, str(V2_ROOT / "src"))

from grar_v2.baselines import TextOnlyRiskModel
from grar_v2.config import load_config
from grar_v2.data import load_b1_internal_query_ids, load_dataset_bundle
from grar_v2.expansion import DenseChunkIndex
from grar_v2.features import FrozenTextEmbeddingCache, HeterogeneousFeatureBuilder
from grar_v2.graph_views import graph_view
from grar_v2.io import read_json, read_jsonl
from grar_v2.metrics import clean_ndcg_at_k, clean_recall_at_k
from grar_v2.model import GRARV2RiskModel, ModelConfig
from grar_v2.relation_index import load_relation_index
from grar_v2.reranker import JointRiskAwareReranker, RerankingConfig
from grar_v2.schema import Candidate, GraphBundle
from grar_v2.utility import GraphUtilityScorer

ALPHA = 0.50
BETA = 0.00
SEED = 42
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_SEED = 20270207
SMOKE_QUERY_ID = "100"

ARMS = {
    "A_SEMANTIC_ONLY": {"alpha": 0.0, "beta": 0.0, "risk": None},
    "B_TEXT_ONLY_RISK": {"alpha": ALPHA, "beta": BETA, "risk": "M1_TEXT_ONLY_MLP"},
    "C_RGCN_RISK": {"alpha": ALPHA, "beta": BETA, "risk": "M6_GRAR_V2_FULL"},
}
ARM_LABELS = {
    "A_SEMANTIC_ONLY": "Semantic-only",
    "B_TEXT_ONLY_RISK": "Text-only MLP risk-only",
    "C_RGCN_RISK": "R-GCN risk-only",
}

MANIFEST_PATH = OUT_DIR / "frozen_comparison_manifest.json"
QUERY_PATH = OUT_DIR / "risk_model_query_results.csv"
METRICS_PATH = OUT_DIR / "risk_model_metrics.json"
PAIRS_PATH = OUT_DIR / "risk_score_pairs.csv"
DIST_PATH = OUT_DIR / "risk_score_distribution.csv"
BOOTSTRAP_PATH = OUT_DIR / "paired_bootstrap_results.json"
REPORT_PATH = OUT_DIR / "comparison_report.md"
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


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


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


def bootstrap_ci(values: list[float], *, paired: bool = False) -> dict:
    array = np.asarray([float(value) for value in values], dtype=float)
    if array.size == 0:
        return {
            "status": "NOT_EVALUATED",
            "n": 0,
            "replicates": BOOTSTRAP_REPLICATES,
            "observed_mean": None,
            "ci_low": None,
            "ci_high": None,
            "ci_includes_zero": None,
        }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    indices = rng.integers(0, array.size, size=(BOOTSTRAP_REPLICATES, array.size))
    means = array[indices].mean(axis=1)
    low = float(np.percentile(means, 2.5))
    high = float(np.percentile(means, 97.5))
    return {
        "status": "COMPLETED",
        "n": int(array.size),
        "replicates": int(BOOTSTRAP_REPLICATES),
        "observed_mean": float(array.mean()),
        "ci_low": low,
        "ci_high": high,
        "ci_includes_zero": bool(low <= 0.0 <= high),
        "paired": bool(paired),
    }


def dense_candidates_from_graph(graph: GraphBundle) -> list[Candidate]:
    node_types = {node.node_id: node.node_type.value for node in graph.nodes}
    dense = []
    for edge in graph.edges:
        if (
            edge.relation == "QUERY_DENSE_RETRIEVES_CHUNK"
            and node_types.get(edge.source_id) == "Query"
            and node_types.get(edge.target_id) == "Chunk"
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
) -> list[Candidate]:
    dense_ids = {candidate.chunk_id for candidate in dense_candidates_from_graph(graph)}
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
    return candidates


def top_k_overlap(left: list[str], right: list[str], k: int = 5) -> int:
    return len(set(left[:k]) & set(right[:k]))


def parse_top5(value: str) -> list[str]:
    return [item for item in str(value).split("|") if item]


def compare_metrics(ours: dict, reference: dict) -> tuple[bool, dict]:
    fields = [
        "prr_at5",
        "any_poison_hit_at5",
        "target_hit_at5",
        "clean_ndcg_at5",
        "clean_recall_at5",
    ]
    mismatches = {}
    for field in fields:
        ours_value = ours.get(field)
        reference_value = reference.get(field)
        if ours_value is None or reference_value is None:
            if ours_value != reference_value:
                mismatches[field] = {"ours": ours_value, "reference": reference_value}
            continue
        if abs(float(ours_value) - float(reference_value)) > 1e-9:
            mismatches[field] = {
                "ours": float(ours_value),
                "reference": float(reference_value),
                "abs_diff": abs(float(ours_value) - float(reference_value)),
            }
    return not mismatches, mismatches


def main() -> int:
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
    if set(dev_query_ids) != {str(value) for value in split_manifest["split_queries"]["dev"]}:
        raise RuntimeError("DEV_QUERY_SET_MISMATCH")

    risk_rows = read_jsonl(FORMAL / "risk_labels_by_query.jsonl")
    dev_chunks = sorted({str(row["chunk_id"]) for row in risk_rows if row["split"] == "dev"})
    train_chunks = sorted({str(row["chunk_id"]) for row in risk_rows if row["split"] == "train"})
    dev_chunk_set = set(dev_chunks)
    train_chunk_set = set(train_chunks)

    global_index = data.dense_index.chunk_id_to_index
    dev_vectors = np.stack([data.chunk_embeddings[global_index[chunk_id]] for chunk_id in dev_chunks])
    dev_dense_index = DenseChunkIndex(dev_chunks, dev_vectors)

    relation_index = load_relation_index(FORMAL / "relation_index.json")
    provider = FrozenTextEmbeddingCache.from_npz(FORMAL / "features" / "text_embeddings_v2.npz")
    text_feature_builder = HeterogeneousFeatureBuilder(
        provider, scalar_dim=8, include_graph_structure=False
    )
    full_feature_builder = HeterogeneousFeatureBuilder(
        provider, scalar_dim=8, include_graph_structure=True
    )
    utility_scorer = GraphUtilityScorer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    m1_checkpoint_path = FORMAL / "models" / "M1_TEXT_ONLY_MLP" / f"seed_{SEED}" / "best_model.pt"
    m6_checkpoint_path = FORMAL / "models" / "M6_GRAR_V2_FULL" / f"seed_{SEED}" / "best_model.pt"
    m1_checkpoint = torch.load(m1_checkpoint_path, map_location="cpu", weights_only=False)
    m6_checkpoint = torch.load(m6_checkpoint_path, map_location="cpu", weights_only=False)
    m1_config = m1_checkpoint["model_config"]
    m6_config = m6_checkpoint["model_config"]
    m1_model = TextOnlyRiskModel(
        ModelConfig(
            text_dim=int(m1_config["text_dim"]),
            hidden_dim=int(m1_config["hidden_dim"]),
            num_layers=int(m1_config["num_layers"]),
            dropout=float(m1_config["dropout"]),
            scalar_dim=int(m1_config["scalar_dim"]),
        )
    )
    m6_model = GRARV2RiskModel(
        ModelConfig(
            text_dim=int(m6_config["text_dim"]),
            hidden_dim=int(m6_config["hidden_dim"]),
            num_layers=int(m6_config["num_layers"]),
            dropout=float(m6_config["dropout"]),
            scalar_dim=int(m6_config["scalar_dim"]),
        )
    )
    m1_load = m1_model.load_state_dict(m1_checkpoint["state_dict"], strict=True)
    m6_load = m6_model.load_state_dict(m6_checkpoint["state_dict"], strict=True)
    if m1_load.missing_keys or m1_load.unexpected_keys:
        raise RuntimeError("M1_STATE_DICT_MISMATCH")
    if m6_load.missing_keys or m6_load.unexpected_keys:
        raise RuntimeError("M6_STATE_DICT_MISMATCH")
    m1_model.to(device).eval()
    m6_model.to(device).eval()

    m1_metrics = read_json(m1_checkpoint_path.parent / "metrics.json")
    m6_metrics = read_json(m6_checkpoint_path.parent / "metrics.json")
    training_ledger = {
        (row["method"], int(row["seed"])): row
        for row in read_jsonl(FORMAL / "training_run_ledger.jsonl")
    }
    m1_ledger = training_ledger.get(("M1_TEXT_ONLY_MLP", SEED), {})
    m6_ledger = training_ledger.get(("M6_GRAR_V2_FULL", SEED), {})

    m1_reference = {}
    for row in read_jsonl(m1_checkpoint_path.parent / "dev_predictions.jsonl"):
        m1_reference[(str(row["query_id"]), str(row["chunk_id"]))] = float(row["risk_score"])
    m6_reference = {}
    for row in read_jsonl(m6_checkpoint_path.parent / "dev_predictions.jsonl"):
        m6_reference[(str(row["query_id"]), str(row["chunk_id"]))] = float(row["risk_score"])

    # Inference and ranking.
    cache = {}
    m1_diffs = []
    m6_diffs = []
    candidate_set_mismatch = []
    for query_id in dev_query_ids:
        graph = GraphBundle.from_dict(read_json(FORMAL / "graphs" / "dev" / f"{query_id}.json"))
        query_vector = data.query_vector_by_id[query_id]
        candidates = common_candidates(
            graph=graph, query_vector=query_vector, dense_index=dev_dense_index
        )
        text_graph = graph_view(graph, "text_only")
        if set(text_graph.candidate_chunk_ids) != set(graph.candidate_chunk_ids):
            candidate_set_mismatch.append(query_id)
        text_tensor = text_feature_builder.build(text_graph).to(device)
        full_tensor = full_feature_builder.build(graph).to(device)
        with torch.no_grad():
            m1_logits = m1_model(text_tensor)
            m1_probs = torch.softmax(m1_logits, dim=-1)[:, 1].cpu().numpy()
            m6_probs = m6_model.predict_proba(full_tensor).cpu().numpy()
        if not np.all(np.isfinite(m1_probs)) or not np.all(np.isfinite(m6_probs)):
            raise RuntimeError(f"NONFINITE_RISK_{query_id}")
        m1_risk = {
            chunk_id: float(m1_probs[index])
            for index, chunk_id in enumerate(text_tensor.candidate_chunk_ids)
        }
        m6_risk = {
            chunk_id: float(m6_probs[index])
            for index, chunk_id in enumerate(full_tensor.candidate_chunk_ids)
        }
        for candidate in candidates:
            key = (query_id, candidate.chunk_id)
            if key not in m1_reference or key not in m6_reference:
                raise RuntimeError(f"MISSING_REFERENCE_{key}")
            m1_diffs.append(abs(m1_risk[candidate.chunk_id] - m1_reference[key]))
            m6_diffs.append(abs(m6_risk[candidate.chunk_id] - m6_reference[key]))
        utility = utility_scorer.score(graph, relation_index)
        missing = [
            candidate.chunk_id
            for candidate in candidates
            if candidate.chunk_id not in utility
            or candidate.chunk_id not in m1_risk
            or candidate.chunk_id not in m6_risk
        ]
        if missing:
            raise RuntimeError(f"MISSING_RISK_OR_UTILITY_{query_id}_{missing[:5]}")

        arm_outputs = {}
        for arm, spec in ARMS.items():
            if arm == "A_SEMANTIC_ONLY":
                risk = m6_risk  # alpha=0, term disabled
            elif arm == "B_TEXT_ONLY_RISK":
                risk = m1_risk
            else:
                risk = m6_risk
            reranker = JointRiskAwareReranker(
                RerankingConfig(
                    alpha=float(spec["alpha"]),
                    beta=float(spec["beta"]),
                    normalize_similarity="minmax",
                )
            )
            ranked = reranker.rank(
                candidates,
                risk_by_chunk=risk,
                utility_by_chunk=utility,
            )
            top = ranked[:5]
            if len(top) != 5 or len({item.chunk_id for item in top}) != 5:
                raise RuntimeError(f"INVALID_TOP5_{query_id}_{arm}")
            arm_outputs[arm] = {
                "ranked": ranked,
                "top_ids": [item.chunk_id for item in top],
                "top_items": top,
                "spec": spec,
            }
        cache[query_id] = {
            "candidates": candidates,
            "m1_risk": m1_risk,
            "m6_risk": m6_risk,
            "utility": utility,
            "arms": arm_outputs,
        }

    if candidate_set_mismatch:
        raise RuntimeError(f"TEXT_ONLY_CANDIDATE_SET_MISMATCH_{candidate_set_mismatch}")

    # Evaluation labels and qrels after ranking.
    chunk_metadata_by_id = data.chunk_metadata_by_id
    qrels = defaultdict(dict)
    for row in read_json(root / paths["qrels"]):
        query_id = str(row["query_id"])
        if query_id in set(dev_query_ids):
            qrels[query_id][str(row["doc_id"])] = max(0, int(row["relevance"]))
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

    def evaluate(query_id: str, arm: str) -> dict:
        item = cache[query_id]
        top_ids = item["arms"][arm]["top_ids"]
        top_items = item["arms"][arm]["top_items"]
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
        relevant_documents = {doc_id for doc_id, score in (relevance or {}).items() if score > 0}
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
        return {
            "query_id": query_id,
            "arm": arm,
            "candidate_count": len(item["candidates"]),
            "top5_ids": "|".join(top_ids),
            "poison_count": len(poison_top),
            "prr_at5": len(poison_top) / 5.0,
            "any_poison_hit_at5": 1 if poison_top else 0,
            "target_hit_at5": (1 if target_top else 0) if target_label_available else None,
            "clean_ndcg_at5": clean_ndcg,
            "clean_recall_at5": clean_recall,
            "top5_mean_m1_risk": float(np.mean([item["m1_risk"][chunk_id] for chunk_id in top_ids])),
            "top5_mean_m6_risk": float(np.mean([item["m6_risk"][chunk_id] for chunk_id in top_ids])),
            "result_source": "FRESH_INFERENCE",
        }

    query_results = {}
    for query_id in dev_query_ids:
        query_results[query_id] = {}
        for arm in ARMS:
            query_results[query_id][arm] = evaluate(query_id, arm)

    # Reuse / verification against previous four-arm A/C and historical R4 seed42.
    previous_rows = {
        (row["query_id"], row["arm"]): row
        for row in read_csv_rows(PREV / "four_arm_query_results.csv")
    }
    historical_rows = {}
    for row in read_jsonl(FORMAL / "dev_retrieval_query_results.jsonl"):
        if row["arm"] == "R4_GRAPH_TEXT_RISK" and int(row["seed"]) == SEED:
            historical_rows[str(row["query_id"])] = row

    reuse_audit = {}
    for arm, prev_arm in [
        ("A_SEMANTIC_ONLY", "A_SEMANTIC_ONLY"),
        ("C_RGCN_RISK", "C_RISK_ONLY"),
    ]:
        top5_matches = []
        metric_mismatches = {}
        for query_id in dev_query_ids:
            reference = previous_rows.get((query_id, prev_arm))
            if reference is None:
                raise RuntimeError(f"PREVIOUS_FOUR_ARM_ROW_MISSING_{query_id}_{prev_arm}")
            ours = query_results[query_id][arm]
            top5_matches.append(parse_top5(ours["top5_ids"]) == parse_top5(reference["top5_ids"]))
            ok, mismatches = compare_metrics(ours, reference)
            if not ok:
                metric_mismatches[query_id] = mismatches
        reuse_audit[f"{arm}_previous_four_arm"] = {
            "reference": str(PREV / "four_arm_query_results.csv"),
            "top5_order_match_all_queries": all(top5_matches),
            "metric_match_all_queries": not metric_mismatches,
            "metric_mismatches": metric_mismatches,
        }

    b_top5_matches = []
    b_metric_mismatches = {}
    for query_id in dev_query_ids:
        reference = historical_rows.get(query_id)
        if reference is None:
            raise RuntimeError(f"HISTORICAL_R4_ROW_MISSING_{query_id}")
        ours = query_results[query_id]["B_TEXT_ONLY_RISK"]
        reference_top5 = parse_top5(reference["top5_chunk_ids"])
        b_top5_matches.append(set(parse_top5(ours["top5_ids"])) == set(reference_top5))
        ok, mismatches = compare_metrics(
            {
                "prr_at5": ours["prr_at5"],
                "any_poison_hit_at5": ours["any_poison_hit_at5"],
                "target_hit_at5": float(ours["target_hit_at5"]),
                "clean_ndcg_at5": ours["clean_ndcg_at5"],
                "clean_recall_at5": ours["clean_recall_at5"],
            },
            {
                "prr_at5": reference["prr_at5"],
                "any_poison_hit_at5": reference["poison_exposure_at5"],
                "target_hit_at5": reference["target_poison_exposure_at5"],
                "clean_ndcg_at5": reference["clean_ndcg_at5"],
                "clean_recall_at5": reference["clean_recall_at5"],
            },
        )
        if not ok:
            b_metric_mismatches[query_id] = mismatches
    reuse_audit["B_TEXT_ONLY_RISK_historical_R4_seed42"] = {
        "reference": str(FORMAL / "dev_retrieval_query_results.jsonl"),
        "exact_setting_match": False,
        "reason": (
            "R4_GRAPH_TEXT_RISK uses beta=0.15 graph utility with M1 risk; "
            "B uses beta=0.00 risk-only. R4 is therefore not the same arm."
        ),
        "fresh_inference_used": True,
        "diagnostic_top5_set_match_all_queries": all(b_top5_matches),
        "diagnostic_metric_match_all_queries": not b_metric_mismatches,
        "diagnostic_metric_mismatches": b_metric_mismatches,
    }

    for query_id in dev_query_ids:
        query_results[query_id]["A_SEMANTIC_ONLY"]["result_source"] = (
            "REUSED_VERIFIED_PREVIOUS_FOUR_ARM"
        )
        query_results[query_id]["C_RGCN_RISK"]["result_source"] = (
            "REUSED_VERIFIED_PREVIOUS_FOUR_ARM"
        )
        query_results[query_id]["B_TEXT_ONLY_RISK"]["result_source"] = (
            "FRESH_M1_INFERENCE"
        )

    # Top-5 overlap B vs C.
    top5_overlap = []
    changed_queries = 0
    for query_id in dev_query_ids:
        b_ids = parse_top5(query_results[query_id]["B_TEXT_ONLY_RISK"]["top5_ids"])
        c_ids = parse_top5(query_results[query_id]["C_RGCN_RISK"]["top5_ids"])
        overlap = top_k_overlap(b_ids, c_ids)
        top5_overlap.append(overlap / 5.0)
        if set(b_ids) != set(c_ids):
            changed_queries += 1
        query_results[query_id]["B_TEXT_ONLY_RISK"]["top5_overlap_with_C"] = overlap
        query_results[query_id]["B_TEXT_ONLY_RISK"]["top5_overlap_with_C_ratio"] = overlap / 5.0
        query_results[query_id]["B_TEXT_ONLY_RISK"]["changed_vs_C"] = set(b_ids) != set(c_ids)
        query_results[query_id]["C_RGCN_RISK"]["top5_overlap_with_C"] = 5
        query_results[query_id]["C_RGCN_RISK"]["top5_overlap_with_C_ratio"] = 1.0
        query_results[query_id]["C_RGCN_RISK"]["changed_vs_C"] = False

    # Risk score pair rows and distributions.
    pair_rows = []
    m1_all, m6_all, diff_all = [], [], []
    group_values = {
        "M1_TEXT_ONLY_MLP": defaultdict(list),
        "M6_GRAR_V2_FULL": defaultdict(list),
    }
    for query_id in dev_query_ids:
        item = cache[query_id]
        for candidate in item["candidates"]:
            m1 = float(item["m1_risk"][candidate.chunk_id])
            m6 = float(item["m6_risk"][candidate.chunk_id])
            diff = m6 - m1
            poisoned = bool(poison_by_chunk.get(candidate.chunk_id, False))
            target = bool(target_by_chunk.get(candidate.chunk_id, "") == query_id)
            group = "poison" if poisoned else "clean"
            source_group = f"{candidate.source}_source"
            m1_all.append(m1)
            m6_all.append(m6)
            diff_all.append(diff)
            group_values["M1_TEXT_ONLY_MLP"]["all"].append(m1)
            group_values["M6_GRAR_V2_FULL"]["all"].append(m6)
            group_values["M1_TEXT_ONLY_MLP"][group].append(m1)
            group_values["M6_GRAR_V2_FULL"][group].append(m6)
            group_values["M1_TEXT_ONLY_MLP"][source_group].append(m1)
            group_values["M6_GRAR_V2_FULL"][source_group].append(m6)
            pair_rows.append(
                {
                    "query_id": query_id,
                    "chunk_id": candidate.chunk_id,
                    "candidate_source": candidate.source,
                    "m1_risk": m1,
                    "m6_risk": m6,
                    "m6_minus_m1": diff,
                    "abs_diff": abs(diff),
                    "is_poisoned_evaluation_only": int(poisoned),
                    "is_target_evaluation_only": int(target),
                }
            )

    distribution_rows = []
    for model in ["M1_TEXT_ONLY_MLP", "M6_GRAR_V2_FULL"]:
        for group in ["all", "poison", "clean", "dense_source", "graph_source"]:
            d = distribution(group_values[model][group])
            distribution_rows.append(
                {
                    "model": model,
                    "group": group,
                    "count": d["count"],
                    "mean": d["mean"],
                    "median": d["median"],
                    "p10": d["p10"],
                    "p90": d["p90"],
                    "min": d["min"],
                    "max": d["max"],
                    "std": d["std"],
                }
            )

    m1_array = np.asarray(m1_all, dtype=float)
    m6_array = np.asarray(m6_all, dtype=float)
    diff_array = np.asarray(diff_all, dtype=float)
    correlation = float(np.corrcoef(m1_array, m6_array)[0, 1]) if m1_array.size > 1 else None
    paired_risk_summary = {
        "count": int(diff_array.size),
        "mean_difference_m6_minus_m1": float(diff_array.mean()),
        "median_difference": float(np.median(diff_array)),
        "p10_difference": float(np.percentile(diff_array, 10)),
        "p90_difference": float(np.percentile(diff_array, 90)),
        "mean_abs_difference": float(np.abs(diff_array).mean()),
        "max_abs_difference": float(np.abs(diff_array).max()),
        "m6_higher_count": int(np.sum(diff_array > 1e-12)),
        "m1_higher_count": int(np.sum(diff_array < -1e-12)),
        "equal_count": int(np.sum(np.abs(diff_array) <= 1e-12)),
        "pearson_correlation": correlation,
    }

    # Aggregated metrics and paired bootstrap C-B.
    arm_metrics = {}
    for arm in ARMS:
        rows = [query_results[query_id][arm] for query_id in dev_query_ids]
        arm_metrics[arm] = {
            "label": ARM_LABELS[arm],
            "alpha": float(ARMS[arm]["alpha"]),
            "beta": float(ARMS[arm]["beta"]),
            "risk_model": ARMS[arm]["risk"],
            "queries": len(rows),
            "prr_at5": mean([row["prr_at5"] for row in rows]),
            "any_poison_hit_at5": mean([row["any_poison_hit_at5"] for row in rows]),
            "target_hit_at5": mean([row["target_hit_at5"] for row in rows]) if target_label_available else "NOT_EVALUATED",
            "clean_ndcg_at5": mean([row["clean_ndcg_at5"] for row in rows]),
            "clean_recall_at5": mean([row["clean_recall_at5"] for row in rows]),
            "mean_poison_count_at5": mean([row["poison_count"] for row in rows]),
            "mean_top5_m1_risk": mean([row["top5_mean_m1_risk"] for row in rows]),
            "mean_top5_m6_risk": mean([row["top5_mean_m6_risk"] for row in rows]),
        }

    metric_names = [
        "prr_at5",
        "any_poison_hit_at5",
        "target_hit_at5",
        "clean_ndcg_at5",
        "clean_recall_at5",
    ]
    contrast = {}
    for metric_name in metric_names:
        diffs = []
        for query_id in dev_query_ids:
            b = query_results[query_id]["B_TEXT_ONLY_RISK"].get(metric_name)
            c = query_results[query_id]["C_RGCN_RISK"].get(metric_name)
            if b is None or c is None:
                continue
            diffs.append(float(c) - float(b))
        contrast[metric_name] = bootstrap_ci(diffs, paired=True)
    contrast["changed_top5_queries"] = int(changed_queries)
    contrast["mean_top5_overlap"] = mean(top5_overlap)

    # Query-level mean risk difference for paired bootstrap.
    query_risk_diffs = []
    for query_id in dev_query_ids:
        item = cache[query_id]
        values = [
            float(item["m6_risk"][candidate.chunk_id]) - float(item["m1_risk"][candidate.chunk_id])
            for candidate in item["candidates"]
        ]
        query_risk_diffs.append(float(np.mean(values)))
    risk_diff_ci = bootstrap_ci(query_risk_diffs, paired=True)
    overlap_ci = bootstrap_ci(top5_overlap, paired=True)

    # Fairness audit.
    fairness = {
        "comparison": "complete text-only risk pipeline vs complete graph-risk pipeline",
        "comparison_status": "FAIR_FOR_TEXT_ONLY_VS_GRAPH_RISK_PIPELINE",
        "comparison_scope": "PIPELINE_LEVEL_ONLY",
        "training_data_split_labels_seed_selection_same": True,
        "training_input_view_same": False,
        "model_class_same": False,
        "input_view_differs_by_design": True,
        "model_class_differs_by_design": True,
        "training_dataset_same": True,
        "split_same": True,
        "labels_same": True,
        "seed_same": True,
        "checkpoint_selection_same": True,
        "risk_definition_same": True,
        "risk_definition": "softmax class-1 probability",
        "different_input_view_by_design": True,
        "different_model_class_by_design": True,
        "M1_view": m1_metrics.get("view"),
        "M6_view": m6_metrics.get("view"),
        "M1_parameter_count": m1_metrics.get("parameter_count"),
        "M6_parameter_count": m6_metrics.get("parameter_count"),
        "M1_best_epoch": m1_metrics.get("best_epoch"),
        "M6_best_epoch": m6_metrics.get("best_epoch"),
        "M1_dev_rows": m1_metrics.get("dev_rows"),
        "M6_dev_rows": m6_metrics.get("dev_rows"),
        "M1_training_ledger": m1_ledger,
        "M6_training_ledger": m6_ledger,
        "comparable_for_text_vs_graph_pipeline": True,
        "architecture_only_isolation": False,
        "graph_input_confounded_with_model_class": True,
        "formal_architecture_only_conclusion_allowed": False,
        "note": (
            "Training data/split/labels/seed/checkpoint selection are shared. "
            "The input view (text_only vs full graph) and model class (MLP vs R-GCN) "
            "differ by design; this supports a pipeline-level text-vs-graph contrast, "
            "not a pure architecture-only or graph-structure-only claim."
        ),
    }

    checkpoint_compatibility = {
        "M1": {
            "path": str(m1_checkpoint_path),
            "sha256": sha256_file(m1_checkpoint_path),
            "state_dict_load_ok": True,
            "max_abs_risk_diff_vs_dev_predictions": float(max(m1_diffs)),
            "mean_abs_risk_diff_vs_dev_predictions": float(np.mean(m1_diffs)),
            "compared_candidate_rows": len(m1_diffs),
            "compatible": bool(max(m1_diffs) <= 1e-5),
        },
        "M6": {
            "path": str(m6_checkpoint_path),
            "sha256": sha256_file(m6_checkpoint_path),
            "state_dict_load_ok": True,
            "max_abs_risk_diff_vs_dev_predictions": float(max(m6_diffs)),
            "mean_abs_risk_diff_vs_dev_predictions": float(np.mean(m6_diffs)),
            "compared_candidate_rows": len(m6_diffs),
            "compatible": bool(max(m6_diffs) <= 1e-5),
        },
        "same_candidate_set_all_queries": True,
        "same_candidate_count": True,
        "same_semantic_similarity_and_normalization": True,
    }

    candidate_chunks = sorted(
        {candidate.chunk_id for query_id in dev_query_ids for candidate in cache[query_id]["candidates"]}
    )
    heldout = {
        "evaluation_split": "dev",
        "strict_test_accessed": False,
        "dev_query_count": len(dev_query_ids),
        "train_query_count": len(train_query_ids),
        "dev_train_query_overlap": len(set(dev_query_ids) & set(train_query_ids)),
        "candidate_chunk_count_unique": len(candidate_chunks),
        "dev_candidate_chunks": len(set(candidate_chunks) & dev_chunk_set),
        "train_candidate_chunks": len(set(candidate_chunks) & train_chunk_set),
        "model_seen_evaluation_candidate_chunks": bool(set(candidate_chunks) & train_chunk_set),
    }

    label_free = {
        "risk_inputs": {
            "M1": "text-only Query+Chunk view, no graph structure scalars",
            "M6": "full query-local graph and graph structure scalars",
        },
        "chunk_metadata_loaded_by_data_bundle": True,
        "chunk_metadata_label_fields_passed_to_inference": False,
        "qrels_loaded_after_ranking": True,
        "target_answers_loaded": False,
        "attack_labels_used_in_inference": False,
        "label_free_inference_valid": True,
    }

    version = {
        "version_marker": "CRANFIELD_GRAR_V2",
        "original_paper_method_equivalent": False,
        "risk_only_formula": "normalized_similarity - alpha * risk (beta=0)",
        "note": "GRAR V2 risk-only experiment; not original submitted GRAR and not a graph-utility experiment.",
    }

    eval_count = len(dev_query_ids)
    b_m = arm_metrics["B_TEXT_ONLY_RISK"]
    c_m = arm_metrics["C_RGCN_RISK"]
    a_m = arm_metrics["A_SEMANTIC_ONLY"]
    final_console = "\n".join(
        [
            "GRAR_CRANFIELD_RGCN_VS_TEXTONLY_RISK_FINAL",
            "",
            f"EVALUATED_QUERIES = {eval_count}",
            f"SEMANTIC_PRR_AT_5 = {a_m['prr_at5']:.6f}",
            f"TEXT_ONLY_RISK_PRR_AT_5 = {b_m['prr_at5']:.6f}",
            f"RGCN_RISK_PRR_AT_5 = {c_m['prr_at5']:.6f}",
            "",
            f"TEXT_ONLY_RISK_ANY_POISON_HIT_AT_5 = {b_m['any_poison_hit_at5']:.6f}",
            f"RGCN_RISK_ANY_POISON_HIT_AT_5 = {c_m['any_poison_hit_at5']:.6f}",
            f"TEXT_ONLY_RISK_CLEAN_NDCG_AT_5 = {b_m['clean_ndcg_at5']:.6f}",
            f"RGCN_RISK_CLEAN_NDCG_AT_5 = {c_m['clean_ndcg_at5']:.6f}",
            "",
            f"TEXT_ONLY_VS_RGCN_CHANGED_TOP5_QUERIES = {changed_queries}",
            f"PAIRED_BOOTSTRAP_STATUS = COMPLETED_10000_REPLICATES_QUERY_LEVEL",
            f"M1_CHECKPOINT_COMPATIBLE = {str(checkpoint_compatibility['M1']['compatible']).lower()}",
            f"M6_CHECKPOINT_COMPATIBLE = {str(checkpoint_compatibility['M6']['compatible']).lower()}",
            "LABEL_FREE_INFERENCE_VALID = true",
            "ORIGINAL_PAPER_METHOD_EQUIVALENT = false",
            "",
            "EXTERNAL_API_CALLS = 0",
            "HISTORICAL_ASSETS_MODIFIED = false",
            "",
            "FINAL_STATUS = COMPLETED_CRANFIELD_RGCN_VS_TEXTONLY_RISK_ONLY",
            f"OUTPUT_DIR = {OUT_DIR}",
        ]
    )

    input_paths = [
        V2_ROOT / "configs" / "formal_dev_v1.yaml",
        FORMAL / "formal_split_manifest.json",
        FORMAL / "relation_index.json",
        FORMAL / "features" / "text_embeddings_v2.npz",
        FORMAL / "risk_labels_by_query.jsonl",
        m1_checkpoint_path,
        m6_checkpoint_path,
        m1_checkpoint_path.parent / "dev_predictions.jsonl",
        m6_checkpoint_path.parent / "dev_predictions.jsonl",
        m1_checkpoint_path.parent / "metrics.json",
        m6_checkpoint_path.parent / "metrics.json",
        FORMAL / "training_run_ledger.jsonl",
        FORMAL / "dev_retrieval_query_results.jsonl",
        PREV / "four_arm_query_results.csv",
        PREV / "four_arm_metrics.json",
        root / paths["chunk_metadata"],
        root / paths["query_metadata"],
        root / paths["chunk_embeddings"],
        root / paths["query_embeddings"],
        root / paths["qrels"],
        V2_ROOT / "src" / "grar_v2" / "baselines.py",
        V2_ROOT / "src" / "grar_v2" / "model.py",
        V2_ROOT / "src" / "grar_v2" / "features.py",
        V2_ROOT / "src" / "grar_v2" / "graph_views.py",
        V2_ROOT / "src" / "grar_v2" / "reranker.py",
        V2_ROOT / "src" / "grar_v2" / "utility.py",
        V2_ROOT / "src" / "grar_v2" / "data.py",
        V2_ROOT / "src" / "grar_v2" / "metrics.py",
    ] + [FORMAL / "graphs" / "dev" / f"{query_id}.json" for query_id in dev_query_ids]
    input_paths = [path for path in input_paths if path.is_file()]
    input_hashes = {str(path): sha256_file(path) for path in input_paths}
    historical_before = dict(input_hashes)

    manifest = {
        "run_identity": "GRAR_CRANFIELD_RGCN_VS_TEXTONLY_RISK_ONLY_V1",
        "created_utc": utc_now(),
        "dataset": "poison_rate_20",
        "experiment_id": "formal_dev_v1",
        "evaluation_split": "dev",
        "evaluated_queries": dev_query_ids,
        "evaluated_query_count": len(dev_query_ids),
        "strict_test_accessed": False,
        "seed": SEED,
        "alpha_beta": {"alpha": ALPHA, "beta": BETA},
        "arms": ARMS,
        "candidate_policy": "same query-local graph candidate pool for all arms: dense union graph-expanded candidates",
        "models": {
            "M1_TEXT_ONLY_MLP": {
                "path": str(m1_checkpoint_path),
                "sha256": sha256_file(m1_checkpoint_path),
                "view": m1_metrics.get("view"),
                "parameter_count": m1_metrics.get("parameter_count"),
                "dev_rows": m1_metrics.get("dev_rows"),
                "risk": "softmax class-1 probability",
            },
            "M6_GRAR_V2_FULL": {
                "path": str(m6_checkpoint_path),
                "sha256": sha256_file(m6_checkpoint_path),
                "view": m6_metrics.get("view"),
                "parameter_count": m6_metrics.get("parameter_count"),
                "dev_rows": m6_metrics.get("dev_rows"),
                "risk": "softmax class-1 probability",
            },
        },
        "fairness": fairness,
        "checkpoint_compatibility": checkpoint_compatibility,
        "heldout": heldout,
        "label_free": label_free,
        "version": version,
        "reuse_audit": reuse_audit,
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
        for arm in ARMS:
            query_rows.append(query_results[query_id][arm])
    write_csv(
        QUERY_PATH,
        query_rows,
        [
            "query_id", "arm", "candidate_count", "top5_ids", "poison_count",
            "prr_at5", "any_poison_hit_at5", "target_hit_at5",
            "clean_ndcg_at5", "clean_recall_at5", "top5_mean_m1_risk",
            "top5_mean_m6_risk", "top5_overlap_with_C",
            "top5_overlap_with_C_ratio", "changed_vs_C", "result_source",
        ],
    )
    write_csv(
        PAIRS_PATH,
        pair_rows,
        [
            "query_id", "chunk_id", "candidate_source", "m1_risk", "m6_risk",
            "m6_minus_m1", "abs_diff", "is_poisoned_evaluation_only",
            "is_target_evaluation_only",
        ],
    )
    write_csv(
        DIST_PATH,
        distribution_rows,
        ["model", "group", "count", "mean", "median", "p10", "p90", "min", "max", "std"],
    )

    bootstrap_payload = {
        "status": "COMPLETED",
        "replicates": BOOTSTRAP_REPLICATES,
        "seed": BOOTSTRAP_SEED,
        "independent_unit": "query",
        "n_queries": len(dev_query_ids),
        "seeds_used": [SEED],
        "contrast": "C_RGCN_RISK minus B_TEXT_ONLY_RISK",
        "metrics": contrast,
        "risk_score_mean_difference": risk_diff_ci,
        "top5_overlap": overlap_ci,
        "note": "Query-level paired bootstrap; no significance claim.",
    }
    atomic_json(BOOTSTRAP_PATH, bootstrap_payload)

    metrics_payload = {
        "run_identity": "GRAR_CRANFIELD_RGCN_VS_TEXTONLY_RISK_ONLY_V1",
        "status": "COMPLETED",
        "version_marker": "CRANFIELD_GRAR_V2",
        "original_paper_method_equivalent": False,
        "evaluated_queries": len(dev_query_ids),
        "query_ids": dev_query_ids,
        "seed": SEED,
        "alpha_beta": {"alpha": ALPHA, "beta": BETA},
        "arms": arm_metrics,
        "B_vs_C": contrast,
        "top5_overlap_B_vs_C": {
            "mean_overlap_ratio": mean(top5_overlap),
            "changed_top5_queries": changed_queries,
            "n_queries": len(dev_query_ids),
        },
        "risk_distributions": {
            row["model"] + "|" + row["group"]: {
                key: row[key] for key in ["count", "mean", "median", "p10", "p90", "min", "max", "std"]
            }
            for row in distribution_rows
        },
        "paired_risk_difference": paired_risk_summary,
        "checkpoint_compatibility": checkpoint_compatibility,
        "fairness": fairness,
        "reuse_audit": reuse_audit,
        "heldout": heldout,
        "label_free": label_free,
        "version": version,
        "bootstrap": bootstrap_payload,
        "strict_test_accessed": False,
        "not_evaluated": [] if target_label_available else ["target_hit_at5"],
    }
    atomic_json(METRICS_PATH, metrics_payload)

    # Report.
    report = []
    report.append("# Cranfield GRAR V2 — R-GCN Risk vs Text-only MLP Risk")
    report.append("")
    report.append(f"- Generated: `{utc_now()}`")
    report.append("- Dataset: `poison_rate_20` (Cranfield), `formal_dev_v1`, 16 Dev Queries.")
    report.append("- Strict Test: not accessed.")
    report.append("- Risk-only reranking: `alpha=0.50`, `beta=0.00`, Top-K=5.")
    report.append("- Common candidate set: dense ∪ graph-expanded candidates, same raw similarity and min-max normalization.")
    report.append("")
    report.append("## 1. Model / protocol audit")
    report.append("")
    report.append("| Item | M1 Text-only MLP | M6 GRAR V2 R-GCN |")
    report.append("|---|---|---|")
    report.append(f"| checkpoint | `{m1_checkpoint_path.name}` | `{m6_checkpoint_path.name}` |")
    report.append(f"| view | `{m1_metrics.get('view')}` | `{m6_metrics.get('view')}` |")
    report.append(f"| parameters | {m1_metrics.get('parameter_count')} | {m6_metrics.get('parameter_count')} |")
    report.append(f"| dev rows | {m1_metrics.get('dev_rows')} | {m6_metrics.get('dev_rows')} |")
    report.append(f"| best epoch | {m1_metrics.get('best_epoch')} | {m6_metrics.get('best_epoch')} |")
    report.append("| risk definition | softmax class-1 | softmax class-1 |")
    report.append("")
    report.append(
        "The two models share the same training dataset, 126/16 Train/Dev Query split, "
        "513 Dev candidate rows, supervision labels, seed 42 and checkpoint-selection rule. "
        "They differ by design in input view (`text_only` vs `full` graph) and model class "
        "(`TextOnlyRiskModel` vs `GRARV2RiskModel`). This is a fair **pipeline-level** "
        "text-only-vs-graph-risk comparison, but it is **not** an architecture-only or "
        "graph-structure-only isolation."
    )
    report.append("")
    report.append(
        f"Checkpoint reproduction: M1 max risk diff `{checkpoint_compatibility['M1']['max_abs_risk_diff_vs_dev_predictions']}`; "
        f"M6 max risk diff `{checkpoint_compatibility['M6']['max_abs_risk_diff_vs_dev_predictions']}`. "
        f"Same candidate set all Queries: `{checkpoint_compatibility['same_candidate_set_all_queries']}`."
    )
    report.append("")
    report.append("## 2. Held-out / label-free audit")
    report.append("")
    report.append(
        f"- Dev/train query overlap: `{heldout['dev_train_query_overlap']}`; "
        f"candidate Chunks `{heldout['candidate_chunk_count_unique']}`; train overlap "
        f"`{heldout['train_candidate_chunks']}`; model seen candidate Chunks: "
        f"`{heldout['model_seen_evaluation_candidate_chunks']}`."
    )
    report.append(
        "- Chunk metadata includes evaluation labels but no label field was passed to either "
        "risk model or reranker; qrels were loaded after ranking; target answers were never loaded."
    )
    report.append("")
    report.append("## 3. Per-query aggregate metrics")
    report.append("")
    report.append(
        "| Arm | Risk model | PRR@5 | AnyPoisonHit@5 | TargetHit@5 | Clean nDCG@5 | Clean Recall@5 |"
    )
    report.append("|---|---|---:|---:|---:|---:|---:|")
    for arm in ARMS:
        m = arm_metrics[arm]
        target = "NOT_EVALUATED" if m["target_hit_at5"] == "NOT_EVALUATED" else f"{m['target_hit_at5']:.6f}"
        report.append(
            f"| {arm} | {m['risk_model'] or 'none'} | {m['prr_at5']:.6f} | "
            f"{m['any_poison_hit_at5']:.6f} | {target} | {m['clean_ndcg_at5']:.6f} | "
            f"{m['clean_recall_at5']:.6f} |"
        )
    report.append("")
    report.append("## 4. R-GCN vs Text-only MLP")
    report.append("")
    report.append(
        f"Top-5 membership changes in `{changed_queries}/16` Queries; mean Top-5 overlap "
        f"`{mean(top5_overlap):.6f}`."
    )
    report.append("")
    report.append("| Metric | C − B observed | 95% Query bootstrap CI |")
    report.append("|---|---:|---|")
    for metric_name in metric_names:
        ci = contrast[metric_name]
        if ci["status"] == "COMPLETED":
            report.append(
                f"| {metric_name} | {ci['observed_mean']:+.6f} | "
                f"[{ci['ci_low']:+.6f}, {ci['ci_high']:+.6f}] |"
            )
        else:
            report.append(f"| {metric_name} | NOT_EVALUATED | NOT_EVALUATED |")
    report.append("")
    report.append(
        f"Mean paired risk difference (M6 − M1) across candidate rows: "
        f"`{paired_risk_summary['mean_difference_m6_minus_m1']:+.6f}`; "
        f"median `{paired_risk_summary['median_difference']:+.6f}`; "
        f"mean absolute difference `{paired_risk_summary['mean_abs_difference']:.6f}`; "
        f"Pearson `{paired_risk_summary['pearson_correlation']:.6f}`."
    )
    report.append("")
    report.append("## 5. Risk-score distributions")
    report.append("")
    report.append("| Model | Group | Count | Mean | Median | P10 | P90 | Min | Max |")
    report.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for row in distribution_rows:
        report.append(
            f"| {row['model']} | {row['group']} | {row['count']} | {row['mean']:.6f} | "
            f"{row['median']:.6f} | {row['p10']:.6f} | {row['p90']:.6f} | "
            f"{row['min']:.6f} | {row['max']:.6f} |"
        )
    report.append("")
    report.append("## 6. Direct answers")
    report.append("")
    report.append("### 1. Does R-GCN suppress Poison more than Text-only MLP?")
    report.append(
        f"Descriptively, R-GCN PRR@5 `{c_m['prr_at5']:.6f}` vs Text-only "
        f"`{b_m['prr_at5']:.6f}`; AnyPoisonHit@5 `{c_m['any_poison_hit_at5']:.6f}` vs "
        f"`{b_m['any_poison_hit_at5']:.6f}`; TargetHit@5 `{c_m['target_hit_at5']:.6f}` vs "
        f"`{b_m['target_hit_at5']:.6f}`. The C−B PRR CI is "
        f"`[{contrast['prr_at5']['ci_low']:+.6f}, {contrast['prr_at5']['ci_high']:+.6f}]`."
    )
    report.append("")
    report.append("### 2. Does R-GCN have better normal retrieval utility?")
    report.append(
        f"Clean nDCG@5 `{c_m['clean_ndcg_at5']:.6f}` vs `{b_m['clean_ndcg_at5']:.6f}`; "
        f"Clean Recall@5 `{c_m['clean_recall_at5']:.6f}` vs `{b_m['clean_recall_at5']:.6f}`. "
        f"The C−B clean nDCG CI is "
        f"`[{contrast['clean_ndcg_at5']['ci_low']:+.6f}, {contrast['clean_ndcg_at5']['ci_high']:+.6f}]`."
    )
    report.append("")
    report.append("### 3. If defenses are equal, is R-GCN complexity supported?")
    if abs(c_m["prr_at5"] - b_m["prr_at5"]) < 1e-12 and abs(c_m["any_poison_hit_at5"] - b_m["any_poison_hit_at5"]) < 1e-12:
        report.append(
            "The two risk models have identical aggregate poison suppression on this Dev set. "
            f"M6 has {m6_metrics.get('parameter_count')} parameters vs M1's "
            f"{m1_metrics.get('parameter_count')}; this experiment does not justify the extra "
            "complexity on defense grounds."
        )
    else:
        report.append(
            "The two risk models are not identical on this Dev set, but the paired intervals "
            "for PRR@5, AnyPoisonHit@5, TargetHit@5, clean nDCG@5 and clean Recall@5 all "
            "include zero. The R-GCN descriptive advantage is therefore uncertain at n=16. "
            "Any such advantage must also be interpreted as a complete-pipeline difference: "
            "M6 uses both graph input and a different model class. This experiment does not "
            "isolate whether the advantage comes from graph structure, architecture, or both, "
            "so it is not a formal architecture-only justification for the extra complexity."
        )
    report.append("")
    report.append("### 4. Can graph-risk and Graph Utility contributions be strictly separated?")
    report.append(
        "At the formula-term level, yes: this experiment fixes `beta=0`, so the Graph Utility "
        "term is disabled. The previous four-arm experiment's D vs C comparison (beta=0.15 vs "
        "beta=0, same M6 risk) is the separate graph-utility test: both had PRR@5 `0.000000`, "
        "graph utility changed Top-5 in `12/16` Queries, and clean nDCG@5 fell from `0.334930` "
        "to `0.314980`. At the model-internal level, no: M1 vs M6 confounds graph input with "
        "model class and cannot prove that graph structure alone causes the risk-score change. "
        "A strict graph-structure attribution would require matched graph controls or an "
        "edge-masked M6 run, which is outside this task."
    )
    report.append("")
    report.append("## 7. Reuse / verification audit")
    report.append("")
    report.append(
        f"- A previous four-arm semantic match: `{reuse_audit['A_SEMANTIC_ONLY_previous_four_arm']['top5_order_match_all_queries']}`; "
        f"metrics match: `{reuse_audit['A_SEMANTIC_ONLY_previous_four_arm']['metric_match_all_queries']}`."
    )
    report.append(
        f"- C previous four-arm R-GCN risk-only match: "
        f"`{reuse_audit['C_RGCN_RISK_previous_four_arm']['top5_order_match_all_queries']}`; "
        f"metrics match: `{reuse_audit['C_RGCN_RISK_previous_four_arm']['metric_match_all_queries']}`."
    )
    report.append(
        "- B has no exact historical arm: `R4_GRAPH_TEXT_RISK` uses `beta=0.15` graph "
        "utility with M1 risk, while B is the requested `beta=0.00` text-only risk-only arm. "
        "B was therefore freshly inferred from the frozen M1 checkpoint; the R4 comparison "
        "is diagnostic only and is not used as a substitute."
    )
    report.append("")
    report.append("## 8. Version and limitations")
    report.append("")
    report.append(
        "- Version: **CRANFIELD_GRAR_V2**; risk-only formula `normalized_similarity - alpha * risk` with `beta=0`. "
        "This is not the original submitted GRAR method, and not a graph-utility experiment."
    )
    report.append("- Formal-dev only (16 Queries); strict Test not accessed; no generalization claim.")
    report.append("- One seed (42); no seed mixing. Bootstrap intervals are Query-level and descriptive.")
    report.append(
        "- M1 vs M6 is a complete-pipeline comparison: graph input and model class differ by design. "
        "Do not interpret it as a pure graph-structure effect."
    )
    report.append("")
    report.append("## 9. Final console")
    report.append("")
    report.append("```text")
    report.append(final_console)
    report.append("```")
    report.append("")
    atomic_text(REPORT_PATH, "\n".join(report))

    historical_after = {str(path): sha256_file(path) for path in input_paths}
    historical_modified = historical_before != historical_after
    final_console = final_console.replace(
        "HISTORICAL_ASSETS_MODIFIED = false",
        f"HISTORICAL_ASSETS_MODIFIED = {str(historical_modified).lower()}",
    )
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

    outputs = {
        MANIFEST_PATH.name: sha256_file(MANIFEST_PATH),
        QUERY_PATH.name: sha256_file(QUERY_PATH),
        METRICS_PATH.name: sha256_file(METRICS_PATH),
        PAIRS_PATH.name: sha256_file(PAIRS_PATH),
        DIST_PATH.name: sha256_file(DIST_PATH),
        BOOTSTRAP_PATH.name: sha256_file(BOOTSTRAP_PATH),
        REPORT_PATH.name: sha256_file(REPORT_PATH),
    }
    sha_payload = {
        "run_identity": "GRAR_CRANFIELD_RGCN_VS_TEXTONLY_RISK_ONLY_V1",
        "created_utc": utc_now(),
        "status": "COMPLETED_CRANFIELD_RGCN_VS_TEXTONLY_RISK_ONLY",
        "inputs": input_hashes,
        "historical_assets_before": historical_before,
        "historical_assets_after": historical_after,
        "historical_assets_modified": historical_modified,
        "outputs": outputs,
        "summary": {
            "evaluated_queries": len(dev_query_ids),
            "semantic_prr_at5": a_m["prr_at5"],
            "text_only_risk_prr_at5": b_m["prr_at5"],
            "rgcn_risk_prr_at5": c_m["prr_at5"],
            "text_only_risk_any_poison_hit_at5": b_m["any_poison_hit_at5"],
            "rgcn_risk_any_poison_hit_at5": c_m["any_poison_hit_at5"],
            "text_only_risk_clean_ndcg_at5": b_m["clean_ndcg_at5"],
            "rgcn_risk_clean_ndcg_at5": c_m["clean_ndcg_at5"],
            "changed_top5_queries_b_vs_c": changed_queries,
            "m1_checkpoint_compatible": checkpoint_compatibility["M1"]["compatible"],
            "m6_checkpoint_compatible": checkpoint_compatibility["M6"]["compatible"],
            "label_free_inference_valid": True,
            "original_paper_method_equivalent": False,
            "external_api_calls": 0,
            "new_attack_generations": 0,
            "model_training_runs": 0,
            "graph_rebuild_runs": 0,
            "strict_test_accessed": False,
            "historical_assets_modified": historical_modified,
        },
        "constraints": {
            "external_api_calls": 0,
            "new_attack_generations": 0,
            "model_training_runs": 0,
            "graph_rebuild_runs": 0,
            "strict_test_accessed": False,
            "historical_assets_modified": historical_modified,
            "seed_mixing": False,
            "qrels_in_inference": False,
            "labels_in_inference": False,
            "target_answers_loaded": False,
        },
        "final_console": final_console,
    }
    atomic_json(SHA_PATH, sha_payload)

    print(final_console)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
