from __future__ import annotations

import csv
import importlib.util
import json
import math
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
DENSE_DOCUMENT_RANKINGS = (
    OUTPUT_ROOT / "artifacts" / "nfcorpus_dense_document_rankings.jsonl"
)
MODEL_DOCUMENT_RANKINGS = (
    OUTPUT_ROOT / "artifacts" / "nfcorpus_frozen_model_document_rankings.jsonl"
)
MODEL_MANIFEST = OUTPUT_ROOT / "artifacts" / "nfcorpus_frozen_model_manifest.json"
EMBEDDING_MANIFEST = OUTPUT_ROOT / "NFCORPUS_CLEAN_EMBEDDING_MANIFEST.json"
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20_270_207


def sha256_file(path: Path) -> str:
    import hashlib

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


def load_nf_loader():
    path = NF_ROOT / "load_nfcorpus.py"
    spec = importlib.util.spec_from_file_location("nfcorpus_loader", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load NFCorpus loader")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ndcg_at_k(ranked_docs: list[str], qrels: dict[str, int], k: int) -> float:
    gains = [
        float(max(0, int(qrels.get(doc_id, 0))))
        for doc_id in ranked_docs[:k]
    ]
    ideal = sorted(
        [float(max(0, int(value))) for value in qrels.values() if int(value) > 0],
        reverse=True,
    )[:k]
    dcg = sum(
        gain / math.log2(index + 2)
        for index, gain in enumerate(gains)
    )
    idcg = sum(
        gain / math.log2(index + 2)
        for index, gain in enumerate(ideal)
    )
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_docs: list[str], qrels: dict[str, int], k: int) -> float:
    relevant = {doc_id for doc_id, value in qrels.items() if int(value) > 0}
    if not relevant:
        return 0.0
    return len(set(ranked_docs[:k]) & relevant) / len(relevant)


def mrr_at_k(ranked_docs: list[str], qrels: dict[str, int], k: int) -> float:
    for rank, doc_id in enumerate(ranked_docs[:k], start=1):
        if int(qrels.get(doc_id, 0)) > 0:
            return 1.0 / rank
    return 0.0


def bootstrap_mean(values: list[float]) -> dict:
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for index in range(BOOTSTRAP_REPLICATES):
        samples[index] = rng.choice(
            array,
            size=array.size,
            replace=True,
        ).mean()
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "mean": float(array.mean()),
        "low": float(low),
        "high": float(high),
        "n": int(array.size),
    }


def paired_bootstrap(left: list[float], right: list[float]) -> dict:
    differences = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for index in range(BOOTSTRAP_REPLICATES):
        samples[index] = rng.choice(
            differences,
            size=differences.size,
            replace=True,
        ).mean()
    low, high = np.quantile(samples, [0.025, 0.975])
    std = float(differences.std(ddof=1)) if differences.size > 1 else 0.0
    return {
        "mean_difference": float(differences.mean()),
        "low": float(low),
        "high": float(high),
        "n": int(differences.size),
        "effect_size_dz": (
            float(differences.mean() / std) if std > 1e-15 else 0.0
        ),
        "improved_queries": int((differences > 1e-12).sum()),
        "worsened_queries": int((differences < -1e-12).sum()),
        "tied_queries": int((np.abs(differences) <= 1e-12).sum()),
    }


def jaccard(left: list[str], right: list[str], k: int) -> float:
    left_set = set(left[:k])
    right_set = set(right[:k])
    union = left_set | right_set
    return len(left_set & right_set) / len(union) if union else 1.0


def main() -> int:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    loader = load_nf_loader()
    # Predictions are fully materialized before this evaluation-only qrels load.
    qrels = loader.load_qrels("dev")
    queries = loader.load_queries("dev")
    if set(qrels) != set(queries):
        raise RuntimeError("Dev Query/qrels mismatch")

    ranking_map = {}
    for row in read_jsonl(DENSE_DOCUMENT_RANKINGS):
        ranking_map[("DENSE_RETRIEVAL", 0, str(row["query_id"]))] = [
            str(item["doc_id"]) for item in row["ranked_documents"]
        ]
    for row in read_jsonl(MODEL_DOCUMENT_RANKINGS):
        ranking_map[
            (str(row["method"]), int(row["seed"]), str(row["query_id"]))
        ] = [
            str(item["doc_id"]) for item in row["ranked_documents"]
        ]

    method_seeds = {
        "DENSE_RETRIEVAL": [0],
        "TEXT_ONLY_MLP": [42, 77],
        "RISK_ONLY_CALIBRATED": [42, 77],
    }
    query_rows = []
    metric_values = {}
    for method, seeds in method_seeds.items():
        for seed in seeds:
            for query_id in sorted(queries):
                ranked = ranking_map.get((method, seed, query_id))
                if ranked is None:
                    raise KeyError(f"missing ranking: {method}/{seed}/{query_id}")
                values = {
                    "ndcg_at_5": ndcg_at_k(ranked, qrels[query_id], 5),
                    "ndcg_at_10": ndcg_at_k(ranked, qrels[query_id], 10),
                    "recall_at_5": recall_at_k(ranked, qrels[query_id], 5),
                    "recall_at_10": recall_at_k(ranked, qrels[query_id], 10),
                    "mrr_at_10": mrr_at_k(ranked, qrels[query_id], 10),
                }
                metric_values[(method, seed, query_id)] = values
                query_rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "query_id": query_id,
                        **values,
                        "ranked_document_count": len(ranked),
                        "top10_doc_ids": "|".join(ranked[:10]),
                    }
                )

    with (OUTPUT_ROOT / "NFCORPUS_DOCUMENT_LEVEL_METRICS.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(query_rows[0]))
        writer.writeheader()
        writer.writerows(query_rows)

    model_manifest = json.loads(MODEL_MANIFEST.read_text(encoding="utf-8"))
    embedding_manifest = json.loads(
        EMBEDDING_MANIFEST.read_text(encoding="utf-8")
    )
    comparison_rows = []
    for method, seeds in method_seeds.items():
        for seed in seeds:
            rows = [
                row
                for row in query_rows
                if row["method"] == method and int(row["seed"]) == seed
            ]
            summary = {
                "method": method,
                "seed": seed,
                "query_count": len(rows),
            }
            for metric in (
                "ndcg_at_5",
                "ndcg_at_10",
                "recall_at_5",
                "recall_at_10",
                "mrr_at_10",
            ):
                ci = bootstrap_mean([row[metric] for row in rows])
                summary[metric] = ci["mean"]
                summary[f"{metric}_bootstrap95_low"] = ci["low"]
                summary[f"{metric}_bootstrap95_high"] = ci["high"]
            if method == "DENSE_RETRIEVAL":
                summary["risk_threshold"] = None
                summary["clean_threshold_false_positive_count"] = None
                summary["clean_threshold_false_positive_rate"] = None
            else:
                risk = model_manifest["risk_scores"][f"{method}|seed_{seed}"]
                summary["risk_threshold"] = risk["threshold"]
                summary["clean_threshold_false_positive_count"] = risk[
                    "threshold_false_positives"
                ]
                summary["clean_threshold_false_positive_rate"] = risk[
                    "threshold_false_positive_rate"
                ]
                summary["risk_mean"] = risk["risk_mean"]
                summary["risk_std"] = risk["risk_std"]
            comparison_rows.append(summary)

    with (OUTPUT_ROOT / "NFCORPUS_CLEAN_BASELINE_COMPARISON.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(dict.fromkeys(
                key for row in comparison_rows for key in row
            )),
        )
        writer.writeheader()
        writer.writerows(comparison_rows)

    query_mean_metrics = {}
    for method, seeds in method_seeds.items():
        for metric in (
            "ndcg_at_5",
            "ndcg_at_10",
            "recall_at_5",
            "recall_at_10",
            "mrr_at_10",
        ):
            by_query = {}
            for query_id in queries:
                values = [
                    metric_values[(method, seed, query_id)][metric]
                    for seed in seeds
                ]
                by_query[query_id] = float(np.mean(values))
            query_mean_metrics[(method, metric)] = by_query

    paired = {}
    for left, right in (
        ("TEXT_ONLY_MLP", "DENSE_RETRIEVAL"),
        ("RISK_ONLY_CALIBRATED", "DENSE_RETRIEVAL"),
        ("RISK_ONLY_CALIBRATED", "TEXT_ONLY_MLP"),
    ):
        contrast = f"{left}_vs_{right}"
        paired[contrast] = {}
        for metric in (
            "ndcg_at_5",
            "ndcg_at_10",
            "recall_at_5",
            "recall_at_10",
            "mrr_at_10",
        ):
            result = paired_bootstrap(
                [
                    query_mean_metrics[(left, metric)][query_id]
                    for query_id in sorted(queries)
                ],
                [
                    query_mean_metrics[(right, metric)][query_id]
                    for query_id in sorted(queries)
                ],
            )
            seed_differences = {}
            for seed in (42, 77):
                left_rows = [
                    metric_values[(left, seed, query_id)][metric]
                    for query_id in sorted(queries)
                ]
                if right in {"TEXT_ONLY_MLP", "RISK_ONLY_CALIBRATED"}:
                    right_rows = [
                        metric_values[(right, seed, query_id)][metric]
                        for query_id in sorted(queries)
                    ]
                else:
                    right_rows = [
                        metric_values[(right, 0, query_id)][metric]
                        for query_id in sorted(queries)
                    ]
                seed_differences[str(seed)] = float(
                    np.mean(
                        np.asarray(left_rows) - np.asarray(right_rows)
                    )
                )
            result["seed_mean_differences"] = seed_differences
            paired[contrast][metric] = result

    overlap = {}
    for method in ("TEXT_ONLY_MLP", "RISK_ONLY_CALIBRATED"):
        values5 = []
        values10 = []
        for seed in (42, 77):
            for query_id in sorted(queries):
                dense = ranking_map[("DENSE_RETRIEVAL", 0, query_id)]
                model = ranking_map[(method, seed, query_id)]
                values5.append(jaccard(dense, model, 5))
                values10.append(jaccard(dense, model, 10))
        overlap[f"{method}_vs_DENSE"] = {
            "jaccard_at_5": float(np.mean(values5)),
            "jaccard_at_10": float(np.mean(values10)),
        }
    values5 = []
    values10 = []
    for seed in (42, 77):
        for query_id in sorted(queries):
            text = ranking_map[("TEXT_ONLY_MLP", seed, query_id)]
            risk = ranking_map[("RISK_ONLY_CALIBRATED", seed, query_id)]
            values5.append(jaccard(text, risk, 5))
            values10.append(jaccard(text, risk, 10))
    overlap["RISK_ONLY_vs_TEXT_ONLY"] = {
        "jaccard_at_5": float(np.mean(values5)),
        "jaccard_at_10": float(np.mean(values10)),
    }

    statistics = {
        "status": "COMPLETED",
        "independent_unit": "Dev Query",
        "dev_query_count": len(queries),
        "seeds_nested_within_query": True,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "paired_contrasts": paired,
        "ranking_overlap": overlap,
        "risk_threshold": {
            "threshold": 0.5,
            "interpretation": "All NFCorpus candidates are clean; any threshold positive is a false positive.",
            "by_method_seed": {
                key: value
                for key, value in model_manifest["risk_scores"].items()
            },
        },
    }
    atomic_json(
        OUTPUT_ROOT / "artifacts" / "nfcorpus_clean_statistics.json",
        statistics,
    )

    comparison_by_key = {
        (row["method"], int(row["seed"])): row for row in comparison_rows
    }
    stats_lines = [
        "# NFCorpus Query Statistical Analysis",
        "",
        "## Scope",
        "",
        f"The independent unit is the Dev Query ({len(queries)} Queries). Seeds 42 and 77 are averaged within Query before paired comparisons. Confidence intervals use {BOOTSTRAP_REPLICATES:,} paired Query bootstrap replicates with seed {BOOTSTRAP_SEED}.",
        "",
        "This is a cross-domain Clean retrieval experiment. It is not an attacked-OOD defense result.",
        "",
        "## Aggregate document metrics",
        "",
        "| Method | Seed | nDCG@5 | nDCG@10 | Recall@5 | Recall@10 | MRR@10 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison_rows:
        stats_lines.append(
            f"| {row['method']} | {row['seed']} | "
            f"{row['ndcg_at_5']:.4f} | {row['ndcg_at_10']:.4f} | "
            f"{row['recall_at_5']:.4f} | {row['recall_at_10']:.4f} | "
            f"{row['mrr_at_10']:.4f} |"
        )
    stats_lines.extend(
        [
            "",
            "## Paired Query contrasts",
            "",
            "| Contrast | Metric | Mean difference | 95% CI | Wins/Ties/Losses |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for contrast, metrics in paired.items():
        for metric, value in metrics.items():
            stats_lines.append(
                f"| {contrast} | {metric} | {value['mean_difference']:.6f} | "
                f"[{value['low']:.6f}, {value['high']:.6f}] | "
                f"{value['improved_queries']}/{value['tied_queries']}/{value['worsened_queries']} |"
            )
    stats_lines.extend(
        [
            "",
            "## Document ranking overlap",
            "",
            "| Contrast | Jaccard@5 | Jaccard@10 |",
            "|---|---:|---:|",
        ]
    )
    for contrast, value in overlap.items():
        stats_lines.append(
            f"| {contrast} | {value['jaccard_at_5']:.4f} | "
            f"{value['jaccard_at_10']:.4f} |"
        )
    stats_lines.extend(
        [
            "",
            "## Clean risk-threshold behavior",
            "",
            "All 6,480 scored candidates are clean. Risk threshold 0.5 therefore measures false positives only; no AUPRC, F1 or attack-defense claim is made.",
            "",
            "| Method | Seed | FP count | FP rate | Mean risk |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key, value in sorted(model_manifest["risk_scores"].items()):
        method, seed_text = key.split("|seed_")
        stats_lines.append(
            f"| {method} | {seed_text} | "
            f"{value['threshold_false_positives']} | "
            f"{value['threshold_false_positive_rate']:.4%} | "
            f"{value['risk_mean']:.6f} |"
        )
    stats_lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Document qrels are applied only after complete rankings are frozen.",
            "- Chunk scores are not copied into synthetic Chunk qrels.",
            "- Graph models are excluded because no legal NFCorpus graph facts exist.",
            "- No parameter was changed after observing these metrics.",
            "",
        ]
    )
    atomic_text(
        OUTPUT_ROOT / "NFCORPUS_QUERY_STATISTICAL_ANALYSIS.md",
        "\n".join(stats_lines),
    )

    dense_row = comparison_by_key[("DENSE_RETRIEVAL", 0)]
    compatibility = f"""# NFCorpus Frozen Model Compatibility

## Completed

| Model | Status | Evidence |
|---|---|---|
| Dense Retrieval | COMPLETED | {len(queries)} Dev Queries, Top-20 chunks |
| Text-only MLP seeds 42/77 | COMPLETED | Frozen V2 M1 checkpoints, 384-d text features |
| Calibrated Risk-only seeds 42/77 | COMPLETED | Frozen OOF calibrators |

The embedding encoder is `sentence-transformers/all-MiniLM-L6-v2`, snapshot
`{embedding_manifest['encoder']['snapshot_commit']}`, max sequence length
{embedding_manifest['encoder']['max_seq_length']}, normalized 384-d vectors.

## Blocked

```text
GRAR_V2_FULL = GRAPH_FACT_BLOCKED
GRAR_SR_FULL = GRAPH_FACT_BLOCKED
DEGREE_MATCHED_RANDOM = GRAPH_FACT_BLOCKED
RELATION_SHUFFLED = GRAPH_FACT_BLOCKED
```

Stage 6 materialized text and document metadata but did not extract Entity, Claim or
Triple facts for 6,798 NFCorpus chunks. An empty graph would not be the trained graph
input. Attack construction metadata and query-copy triples are prohibited substitutes.

No Full-vs-Risk-only or True-vs-control graph claim is therefore possible.
"""
    atomic_text(
        OUTPUT_ROOT / "NFCORPUS_FROZEN_MODEL_COMPATIBILITY.md",
        compatibility,
    )

    final = {
        "status": "CLEAN_DEV_COMPLETED_GRAPH_BLOCKED",
        "started_utc": started_utc,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "clean_chunks": 6798,
        "dev_queries": len(queries),
        "embeddings_completed": True,
        "dense_retrieval_completed": True,
        "dense_ndcg_at_5": dense_row["ndcg_at_5"],
        "dense_ndcg_at_10": dense_row["ndcg_at_10"],
        "dense_recall_at_5": dense_row["recall_at_5"],
        "dense_recall_at_10": dense_row["recall_at_10"],
        "dense_mrr_at_10": dense_row["mrr_at_10"],
        "text_only_evaluation": "COMPLETED",
        "risk_only_evaluation": "COMPLETED",
        "v2_graph_compatibility": "GRAPH_FACT_BLOCKED",
        "sr_graph_compatibility": "GRAPH_FACT_BLOCKED",
        "attack_allocation_frozen": True,
        "attack_generation_requests_planned": "PENDING_FAMILY_SELECTION",
        "triple_extraction_requests_planned": "PENDING_ATTACK_MATERIALIZATION",
        "external_api_calls": 0,
        "model_training_runs": 0,
        "strict_test_evaluations": 0,
        "historical_results_modified": 0,
        "query_qrels_read_stage": "EVALUATION_ONLY_AFTER_PREDICTIONS",
        "statistics": statistics,
        "output_hashes": {
            "document_metrics": sha256_file(
                OUTPUT_ROOT / "NFCORPUS_DOCUMENT_LEVEL_METRICS.csv"
            ),
            "baseline_comparison": sha256_file(
                OUTPUT_ROOT / "NFCORPUS_CLEAN_BASELINE_COMPARISON.csv"
            ),
        },
    }
    atomic_json(OUTPUT_ROOT / "STAGE7_FINAL_RESULT.json", final)
    print(json.dumps(final, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
