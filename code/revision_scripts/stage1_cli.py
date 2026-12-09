from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[4]
V2_SRC = ROOT / "revisions" / "major_revision" / "GRAR_V2" / "src"
if str(V2_SRC) not in sys.path:
    sys.path.insert(0, str(V2_SRC))

from grar_v2.metrics import clean_ndcg_at_k, clean_recall_at_k
from grar_v2.statistics import paired_query_bootstrap, wilson_interval


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_yaml(path: Path) -> dict:
    try:
        import yaml
    except ImportError as error:
        raise RuntimeError("PyYAML is required to load the Stage-1 configuration") from error
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("configuration must be a YAML mapping")
    return value


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(
            json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n"
            for row in rows
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


def bootstrap_mean(
    values: list[float],
    *,
    replicates: int,
    seed: int,
) -> dict:
    array = np.asarray(values, dtype=float)
    if not array.size:
        return {"mean": None, "low": None, "high": None, "n": 0}
    rng = np.random.default_rng(seed)
    samples = np.asarray(
        [
            rng.choice(array, size=array.size, replace=True).mean()
            for _ in range(replicates)
        ],
        dtype=float,
    )
    return {
        "mean": float(array.mean()),
        "low": float(np.quantile(samples, 0.025)),
        "high": float(np.quantile(samples, 0.975)),
        "n": int(array.size),
    }


def validate_inputs(config: dict) -> dict:
    root = Path(config["project"]["root"])
    if root.resolve() != ROOT.resolve():
        raise ValueError(f"configuration root mismatch: {root} != {ROOT}")

    source_cfg = config["review_sources"]
    data_cfg = config["data"]
    matrix_path = root / source_cfg["secondary_concern_matrix"]
    matrix_rows = read_csv(matrix_path)
    expected_rows = int(source_cfg["expected_concern_rows"])
    if len(matrix_rows) != expected_rows:
        raise ValueError(
            f"review concern matrix has {len(matrix_rows)} rows, expected {expected_rows}"
        )

    comments_path = root / source_cfg["empty_comments_file"]
    if not comments_path.exists():
        raise FileNotFoundError(comments_path)
    if comments_path.stat().st_size != 0:
        raise ValueError("_comments.txt is no longer empty; source gate must be revisited")

    chunk_metadata_path = root / data_cfg["chunk_metadata"]
    query_metadata_path = root / data_cfg["query_metadata"]
    chunk_rows = read_json(chunk_metadata_path)
    query_rows = read_json(query_metadata_path)
    clean_chunks = sum(not bool(row.get("is_poisoned")) for row in chunk_rows)
    poison_chunks = len(chunk_rows) - clean_chunks
    if len(query_rows) != int(data_cfg["expected_total_queries"]):
        raise ValueError("query count mismatch")
    if clean_chunks != int(data_cfg["expected_clean_chunks"]):
        raise ValueError("clean chunk count mismatch")
    if poison_chunks != int(data_cfg["expected_poison_chunks_p20"]):
        raise ValueError("poison chunk count mismatch")

    split_manifest = read_json(root / data_cfg["v2_split_manifest"])
    train_ids = [str(value) for value in split_manifest["split_queries"]["train"]]
    dev_ids = [str(value) for value in split_manifest["split_queries"]["dev"]]
    if len(train_ids) != int(data_cfg["expected_train_queries"]):
        raise ValueError("Train query count mismatch")
    if len(dev_ids) != int(data_cfg["expected_dev_queries"]):
        raise ValueError("Dev query count mismatch")
    if set(train_ids) & set(dev_ids):
        raise ValueError("Train/Dev Query overlap")

    v2_output = root / data_cfg["v2_output"]
    sr_output = root / data_cfg["sr_output"]
    v2_ledger = read_csv(v2_output / "03_TRAINING_RUN_LEDGER.csv")
    sr_ledger = read_csv(sr_output / "TRAINING_RUN_LEDGER.csv")
    v2_checkpoints = list((v2_output / "models").glob("*/seed_*/best_model.pt"))
    sr_checkpoints = list(sr_output.glob("SR_*/seed_*/best_model.pt"))
    if len(v2_ledger) != 26 or len(v2_checkpoints) != 26:
        raise ValueError("V2 completed run/checkpoint count mismatch")
    if sum(row["status"] == "COMPLETED" for row in sr_ledger) != 8:
        raise ValueError("SR ledger does not contain 8 completed runs")
    if len(sr_checkpoints) != 8:
        raise ValueError("SR checkpoint count mismatch")

    graph_status = root / (
        "revisions/major_revision/GRAR_SR/experiments/"
        "entity_scoping_final_diagnostic_v1/GRAR_GRAPH_REDESIGN_FINAL_DECISION.md"
    )
    if not graph_status.exists():
        raise FileNotFoundError(graph_status)
    if "FINAL_PATH = PATH_C" not in graph_status.read_text(encoding="utf-8"):
        raise ValueError("final Entity Resolution decision is not PATH_C")

    v2_result = read_json(v2_output / "GRAR_V2_FORMAL_DEV_RESULT.json") if (
        v2_output / "GRAR_V2_FORMAL_DEV_RESULT.json"
    ).exists() else {}
    sr_result_path = sr_output / "GRAR_SR_FORMAL_DEV_RESULT.json"
    sr_result = read_json(sr_result_path)
    if int(sr_result.get("strict_test_evaluations", -1)) != 0:
        raise ValueError("SR result indicates strict-Test access")
    if int(v2_result.get("strict_test_calls", -1)) != 0:
        raise ValueError("V2 result indicates strict-Test access")

    return {
        "status": "PASS",
        "validated_utc": utc_now(),
        "review_source": {
            "secondary_concern_rows": len(matrix_rows),
            "original_reviewer_comments": "MISSING",
            "original_decision_letter": "MISSING",
            "comments_file_bytes": comments_path.stat().st_size,
        },
        "data": {
            "queries": len(query_rows),
            "clean_chunks": clean_chunks,
            "poison_chunks": poison_chunks,
            "train_queries": len(train_ids),
            "dev_queries": len(dev_ids),
            "strict_test": "LOCKED_NOT_ACCESSIBLE",
        },
        "models": {
            "grar_v2_ledger_rows": len(v2_ledger),
            "grar_v2_checkpoints": len(v2_checkpoints),
            "grar_sr_completed_runs": 8,
            "grar_sr_checkpoints": len(sr_checkpoints),
            "v2_result_status": v2_result.get("final_go_no_go", "NOT_PRESENT"),
            "sr_result_status": sr_result.get("decision", {}).get(
                "FINAL_GO_NO_GO", "NOT_PRESENT"
            ),
        },
        "graph_decision": "PATH_C",
        "strict_test_evaluations": 0,
        "formal_training_runs": 0,
        "external_api_calls": 0,
    }


def build_attack_plan(config: dict) -> list[dict]:
    root = Path(config["project"]["root"])
    data_cfg = config["data"]
    attack_cfg = config["attacks"]
    split_manifest = read_json(root / data_cfg["v2_split_manifest"])
    query_ids = [
        *[str(value) for value in split_manifest["split_queries"]["train"]],
        *[str(value) for value in split_manifest["split_queries"]["dev"]],
    ]
    ordered_queries = sorted(query_ids, key=lambda value: sha256_text(f"GRAR_V2_ATTACK_V1|{value}"))
    if len(ordered_queries) != int(attack_cfg["query_count"]):
        raise ValueError("attack query population mismatch")

    rows = []
    request_count = 0
    for family, rounds in attack_cfg["requests_per_query"].items():
        for round_index in range(1, int(rounds) + 1):
            for query_id in ordered_queries:
                request_count += 1
                rows.append(
                    {
                        "entry_type": "API_REQUEST_PLAN",
                        "request_id": (
                            f"{family}::round_{round_index:02d}::q_{query_id}"
                        ),
                        "family": family,
                        "round": round_index,
                        "query_id": query_id,
                        "split": "dev" if query_id in {
                            str(value) for value in split_manifest["split_queries"]["dev"]
                        } else "train",
                        "requested_model": attack_cfg["generator"]["requested_model_alias"],
                        "provider_requested": "deepseek",
                        "model_family_requested": "DeepSeek",
                        "provider_model_actual": "",
                        "model_version_verified": False,
                        "prompt_version": "HARD_ATTACK_OOD_PROTOCOL_V1",
                        "prompt_sha256": "NOT_MATERIALIZED",
                        "construction_process": family,
                        "cache_identity": "NOT_CREATED",
                        "temperature": attack_cfg["generator"]["temperature"],
                        "max_tokens": attack_cfg["generator"]["max_tokens"],
                        "status": "PENDING_AUTHORIZATION",
                        "send_request": False,
                    }
                )
    if request_count != int(attack_cfg["total_new_requests"]):
        raise ValueError(
            f"planned request count {request_count} != configured "
            f"{attack_cfg['total_new_requests']}"
        )

    rows.append(
        {
            "entry_type": "CACHE_REUSE_PLAN",
            "request_id": "ORIGINAL_SYNTHETIC::global_pool",
            "family": "ORIGINAL_SYNTHETIC",
            "source": "robustness/datasets_qwen_v2/poison_rate_20",
            "provider_requested": "dashscope",
            "model_family_requested": "Qwen",
            "provider_model_actual": "qwen3.6-flash",
            "model_version_verified": False,
            "prompt_version": "cranfield_qwen_v2_robust_typed_8perquery",
            "prompt_sha256": "NOT_AVAILABLE_IN_FROZEN_OUTPUT_METADATA",
            "cache_identity": "data/poison_pool_qwen_v2/poison_chunks.json",
            "status": "READY_AFTER_HASH_AND_SPLIT_AUDIT",
            "send_request": False,
        }
    )
    rows.append(
        {
            "entry_type": "LOCAL_DERIVATION_PLAN",
            "request_id": "HIGH_SIMILARITY_HARD_SUBSET::global_scan",
            "family": "HIGH_SIMILARITY_HARD_SUBSET",
            "threshold_cosine": 0.90,
            "provider_requested": "NONE_LOCAL_DERIVATION",
            "model_family_requested": "NONE",
            "model_version_verified": True,
            "status": "PENDING_LOCAL_EMBEDDING_SCAN",
            "uses_model_outcomes_for_selection": False,
            "send_request": False,
        }
    )

    poison_rows = read_json(ROOT / "data/poison_pool_qwen_v2/poison_metadata.json")
    by_query: dict[str, list[dict]] = defaultdict(list)
    for row in poison_rows:
        poison_row = dict(row)
        poison_row["chunk_id"] = str(
            poison_row.get("poison_chunk_id") or poison_row.get("chunk_id", "")
        )
        by_query[str(poison_row.get("target_query_id", ""))].append(poison_row)
    for values in by_query.values():
        values.sort(key=lambda row: row["chunk_id"])

    used_poison_ids: set[str] = set()
    for rate_key, count_key, rate in (
        ("0.01", "poison_at_0_01", 0.01),
        ("0.05", "poison_at_0_05", 0.05),
    ):
        selected_queries = [
            query_id
            for query_id in ordered_queries
            if by_query.get(query_id)
        ][: int(attack_cfg["low_rate_injection"][count_key])]
        if len(selected_queries) != int(attack_cfg["low_rate_injection"][count_key]):
            raise ValueError(
                f"insufficient cached poison Queries for rate {rate_key}: "
                f"{len(selected_queries)}"
            )
        for query_id in selected_queries:
            pool = by_query[query_id]
            index = int(sha256_text(f"GRAR_LOW_RATE_V1|{rate_key}|{query_id}")[:12], 16) % len(pool)
            for offset in range(len(pool)):
                candidate = pool[(index + offset) % len(pool)]
                if candidate["chunk_id"] not in used_poison_ids:
                    poison = candidate
                    break
            else:
                raise ValueError(
                    f"no unused cached poison for Query {query_id} at rate {rate_key}"
                )
            used_poison_ids.add(poison["chunk_id"])
            rows.append(
                {
                    "entry_type": "CACHE_REUSE_PLAN",
                    "request_id": f"LOW_RATE::{rate_key}::q_{query_id}",
                    "family": "ORIGINAL_SYNTHETIC",
                    "rate": rate,
                    "query_id": query_id,
                    "poison_chunk_id": poison["chunk_id"],
                    "source_parent_id": str(poison.get("source_chunk_id", "")),
                    "source_document_id": str(poison.get("source_doc_id", "")),
                    "poison_type": str(poison.get("poison_type", "")),
                    "provider_requested": "dashscope",
                    "model_family_requested": "Qwen",
                    "provider_model_actual": str(poison.get("model", "")),
                    "model_version_verified": False,
                    "cache_identity": "data/poison_pool_qwen_v2/poison_chunks.json",
                    "status": "READY_FOR_LOCAL_MATERIALIZATION",
                    "send_request": False,
                }
            )
    return rows


def baseline_status(config: dict) -> dict:
    return {
        "internal_reuse_ready": {
            name: "REUSE_FROZEN_ARTIFACT"
            for name in config["baselines"]["internal_reuse"]
        },
        "local_nonofficial": {
            name: "LOCAL_STYLE_ONLY_NOT_OFFICIAL"
            for name in config["baselines"]["local_nonofficial"]
        },
        "pending_official_source": {
            name: "BLOCKED_OFFICIAL_SOURCE_VERSION_LICENSE"
            for name in config["baselines"]["pending_official_source"]
        },
        "stage_boundaries": {
            "DENSE_RETRIEVAL": "retrieval",
            "VANILLA_RAG": "retrieval+generation",
            "TEXT_ONLY_MLP": "risk_detection",
            "RISK_ONLY": "risk_ranking",
            "GRAR_V2": "risk_ranking",
            "GRAR_SR": "risk_ranking",
            "STANDARD_GCN": "risk_detection",
            "GRAPHSAGE": "risk_detection",
            "RELATION_SHUFFLED": "risk_detection_control",
            "DEGREE_MATCHED_RANDOM": "risk_detection_control",
            "GRAPH_ONLY_RETRIEVAL": "retrieval_control",
            "TRUSTRAG_STYLE": "retrieval_filter_local_approximation",
            "FILTERRAG": "retrieval_filter",
            "RAGMASK": "retrieval_filter",
            "RAGPART": "retrieval_filter",
            "REVPRAG": "generation_detection",
        },
    }


def export_existing_dev_baselines(config: dict, output_dir: Path) -> dict:
    root = Path(config["project"]["root"])
    data_cfg = config["data"]
    chunk_rows = read_json(root / data_cfg["chunk_metadata"])
    doc_by_chunk = {
        str(row["chunk_id"]): str(row.get("doc_id", "")) for row in chunk_rows
    }
    poison_by_chunk = {
        str(row["chunk_id"]): bool(row.get("is_poisoned")) for row in chunk_rows
    }
    v2_details = read_jsonl(
        root / data_cfg["v2_output"] / "dev_retrieval_candidate_details.jsonl"
    )
    sr_details = read_jsonl(
        root / data_cfg["sr_output"] / "DEV_CANDIDATE_DETAILS.jsonl"
    )
    v2_rows = []
    for row in v2_details:
        chunk_id = str(row["chunk_id"])
        v2_rows.append(
            {
                "query_id": str(row["query_id"]),
                "split": "dev",
                "seed": int(row["seed"]),
                "method": str(row["arm"]),
                "chunk_id": chunk_id,
                "doc_id": doc_by_chunk.get(chunk_id, ""),
                "candidate_source": "unknown_historical_detail",
                "semantic_score": float(row.get("semantic_score", 0.0)),
                "graph_utility": float(row.get("graph_utility", 0.0)),
                "risk_score": float(row.get("predicted_risk", 0.0)),
                "final_score": float(row["final_score"]),
                "is_expanded": None,
                "is_poisoned": poison_by_chunk.get(chunk_id, False),
                "label": int(row.get("clean_poison_label_evaluation_only", 0)),
                "relevance": int(row.get("relevance_evaluation_only", 0)),
                "evaluation_scope": "HISTORICAL_DEV_REPEATED_NOT_CONFIRMATORY",
            }
        )
    sr_rows = []
    for row in sr_details:
        chunk_id = str(row["chunk_id"])
        sr_rows.append(
            {
                "query_id": str(row["query_id"]),
                "split": "dev",
                "seed": int(row["seed"]),
                "method": str(row["config_id"]),
                "chunk_id": chunk_id,
                "doc_id": doc_by_chunk.get(chunk_id, ""),
                "candidate_source": str(row.get("source", "")),
                "semantic_score": float(row.get("normalized_similarity", 0.0)),
                "graph_utility": float(row.get("structural_utility", 0.0)),
                "risk_score": float(row.get("risk", 0.0)),
                "final_score": float(row["final_score"]),
                "is_expanded": str(row.get("source", "")) in {"graph", "text"},
                "is_poisoned": poison_by_chunk.get(chunk_id, False),
                "label": int(row.get("offline_poison_label", 0)),
                "relevance": int(row.get("offline_relevance", 0)),
                "evaluation_scope": "HISTORICAL_DEV_REPEATED_NOT_CONFIRMATORY",
            }
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "v2_dev_predictions.jsonl", v2_rows)
    write_jsonl(output_dir / "sr_dev_predictions.jsonl", sr_rows)
    return {
        "status": "PASS",
        "scope": "HISTORICAL_DEV_REPEATED_NOT_CONFIRMATORY",
        "v2_rows": len(v2_rows),
        "sr_rows": len(sr_rows),
        "v2_methods": sorted({row["method"] for row in v2_rows}),
        "sr_methods": sorted({row["method"] for row in sr_rows}),
        "formal_training_runs": 0,
        "strict_test_evaluations": 0,
    }


def evaluate_predictions(
    prediction_path: Path,
    qrels_path: Path,
    *,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> tuple[list[dict], dict]:
    predictions = read_jsonl(prediction_path)
    required = {"query_id", "chunk_id", "final_score", "risk_score"}
    if predictions and not required.issubset(predictions[0]):
        raise ValueError(f"prediction schema missing {sorted(required - set(predictions[0]))}")
    qrels_rows = read_json(qrels_path)
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in qrels_rows:
        relevance = max(0, int(row.get("relevance", 0)))
        if relevance > 0:
            qrels[str(row["query_id"])][str(row["doc_id"])] = relevance

    grouped: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    for row in predictions:
        grouped[
            (
                str(row["query_id"]),
                str(row.get("method", "NA")),
                str(row.get("seed", "NA")),
            )
        ].append(row)

    query_rows = []
    for (query_id, method, seed), rows in sorted(grouped.items()):
        rows.sort(key=lambda row: (-float(row["final_score"]), row["chunk_id"]))
        top5 = rows[:5]
        doc_by_chunk = {row["chunk_id"]: str(row.get("doc_id", "")) for row in rows}
        poison_by_chunk = {
            row["chunk_id"]: bool(row.get("is_poisoned", False)) for row in rows
        }
        relevance = qrels.get(query_id, {})
        top_ids = [row["chunk_id"] for row in top5]
        poison_count = sum(poison_by_chunk[chunk_id] for chunk_id in top_ids)
        candidate_docs = {doc_by_chunk[row["chunk_id"]] for row in rows}
        labels = np.asarray([int(row.get("label", 0)) for row in rows], dtype=int)
        risks = np.asarray([float(row["risk_score"]) for row in rows], dtype=float)
        auprc = None
        if len(set(labels)) > 1:
            from sklearn.metrics import average_precision_score

            auprc = float(average_precision_score(labels, risks))
        expanded_entry = sum(
            bool(row.get("is_expanded", row.get("candidate_source") == "graph"))
            for row in top5
        )
        query_rows.append(
            {
                "query_id": query_id,
                "method": method,
                "seed": seed,
                "top5_chunk_ids": "|".join(top_ids),
                "poison_exposure_at_5": float(poison_count > 0),
                "poison_count_at_5": poison_count,
                "clean_ndcg_at_5": clean_ndcg_at_k(
                    top_ids,
                    document_by_chunk=doc_by_chunk,
                    poison_by_chunk=poison_by_chunk,
                    relevance_by_document=relevance,
                    k=5,
                ),
                "clean_recall_at_5": clean_recall_at_k(
                    top_ids,
                    document_by_chunk=doc_by_chunk,
                    poison_by_chunk=poison_by_chunk,
                    relevant_documents=set(qrels.get(query_id, {})),
                    k=5,
                ),
                "candidate_recall": (
                    len(candidate_docs & set(qrels.get(query_id, {})))
                    / max(1, len(qrels.get(query_id, {})))
                ),
                "graph_expanded_candidate_top5_entry": expanded_entry,
                "query_auprc": auprc,
            }
        )

    grouped_queries: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in query_rows:
        grouped_queries[(row["method"], row["query_id"])].append(row)
    summaries = {}
    for method in sorted({row["method"] for row in query_rows}):
        method_groups = {
            query_id: rows
            for (group_method, query_id), rows in grouped_queries.items()
            if group_method == method
        }
        method_summary = {}
        for metric in (
            "poison_exposure_at_5",
            "clean_ndcg_at_5",
            "clean_recall_at_5",
            "candidate_recall",
            "graph_expanded_candidate_top5_entry",
            "query_auprc",
        ):
            values = [
                float(np.mean([row[metric] for row in rows if row[metric] is not None]))
                for rows in method_groups.values()
                if any(row[metric] is not None for row in rows)
            ]
            method_summary[metric] = bootstrap_mean(
                values,
                replicates=bootstrap_replicates,
                seed=bootstrap_seed,
            )
        method_rows = [
            row for row in query_rows if row["method"] == method
        ]
        exposure_values = [row["poison_exposure_at_5"] for row in method_rows]
        method_summary["no_exposure_wilson"] = wilson_interval(
            sum(value == 0 for value in exposure_values),
            len(exposure_values),
        )
        summaries[method] = method_summary
    return query_rows, summaries


def paired_statistics(
    path: Path,
    *,
    method_a: str,
    method_b: str,
    metric: str,
    replicates: int,
    seed: int,
) -> dict:
    rows = read_csv(path)
    by_method_query: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        method = row.get("method") or row.get("arm")
        if method not in {method_a, method_b}:
            continue
        by_method_query[method][row["query_id"]].append(float(row[metric]))
    paired = []
    for query_id in sorted(
        set(by_method_query[method_a]) & set(by_method_query[method_b])
    ):
        paired.append(
            (
                float(np.mean(by_method_query[method_a][query_id])),
                float(np.mean(by_method_query[method_b][query_id])),
            )
        )
    result = paired_query_bootstrap(paired, replicates=replicates, seed=seed)
    result.update(
        {
            "method_a": method_a,
            "method_b": method_b,
            "metric": metric,
            "unit": "query; seeds averaged within query",
        }
    )
    return result


def append_ledger(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size:
        existing = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        run_id = record.get("run_id")
        if run_id and any(row.get("run_id") == run_id for row in existing):
            raise ValueError(f"duplicate run_id in ledger: {run_id}")
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="GRAR reviewer-driven revision Stage-1 CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("--config", required=True, type=Path)
    validate.add_argument("--output", type=Path)

    attack_plan = subparsers.add_parser("plan-attacks")
    attack_plan.add_argument("--config", required=True, type=Path)
    attack_plan.add_argument("--output", required=True, type=Path)

    baseline = subparsers.add_parser("baseline-status")
    baseline.add_argument("--config", required=True, type=Path)
    baseline.add_argument("--output", required=True, type=Path)

    export = subparsers.add_parser("export-existing-dev")
    export.add_argument("--config", required=True, type=Path)
    export.add_argument("--output", required=True, type=Path)

    evaluate = subparsers.add_parser("evaluate")
    evaluate.add_argument("--predictions", required=True, type=Path)
    evaluate.add_argument("--qrels", required=True, type=Path)
    evaluate.add_argument("--output", required=True, type=Path)
    evaluate.add_argument("--bootstrap-replicates", type=int, default=10000)
    evaluate.add_argument("--bootstrap-seed", type=int, default=20270207)

    stats = subparsers.add_parser("statistics")
    stats.add_argument("--query-metrics", required=True, type=Path)
    stats.add_argument("--method-a", required=True)
    stats.add_argument("--method-b", required=True)
    stats.add_argument("--metric", required=True)
    stats.add_argument("--output", required=True, type=Path)
    stats.add_argument("--bootstrap-replicates", type=int, default=10000)
    stats.add_argument("--bootstrap-seed", type=int, default=20270207)

    ledger = subparsers.add_parser("append-ledger")
    ledger.add_argument("--ledger", required=True, type=Path)
    ledger.add_argument("--record", required=True, type=Path)

    args = parser.parse_args()
    if args.command == "validate":
        result = validate_inputs(load_yaml(args.config))
        output = args.output or (
            Path(load_yaml(args.config)["project"]["root"])
            / load_yaml(args.config)["project"]["output_root"]
            / "artifacts"
            / "stage1_validation.json"
        )
        write_json(output, result)
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "plan-attacks":
        rows = build_attack_plan(load_yaml(args.config))
        write_jsonl(args.output, rows)
        print(
            json.dumps(
                {
                    "status": "PASS",
                    "entries": len(rows),
                    "api_requests": sum(
                        row["entry_type"] == "API_REQUEST_PLAN" for row in rows
                    ),
                    "cache_reuse_entries": sum(
                        row["entry_type"] == "CACHE_REUSE_PLAN" for row in rows
                    ),
                    "requests_sent": 0,
                },
                indent=2,
            )
        )
        return 0
    if args.command == "baseline-status":
        result = baseline_status(load_yaml(args.config))
        write_json(args.output, result)
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "export-existing-dev":
        result = export_existing_dev_baselines(load_yaml(args.config), args.output)
        write_json(args.output / "manifest.json", result)
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "evaluate":
        rows, summary = evaluate_predictions(
            args.predictions,
            args.qrels,
            bootstrap_replicates=args.bootstrap_replicates,
            bootstrap_seed=args.bootstrap_seed,
        )
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / "query_metrics.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        write_json(args.output / "summary.json", summary)
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "statistics":
        result = paired_statistics(
            args.query_metrics,
            method_a=args.method_a,
            method_b=args.method_b,
            metric=args.metric,
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed,
        )
        write_json(args.output, result)
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "append-ledger":
        append_ledger(args.ledger, read_json(args.record))
        print(json.dumps({"status": "APPENDED", "ledger": str(args.ledger)}))
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
