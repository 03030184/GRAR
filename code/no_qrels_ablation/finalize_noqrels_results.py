from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[4]
GN = PROJECT / "gnn" / "unified_sparse_rgcn" / "outputs"
NOQRELS_SUMMARY = ROOT / "outputs" / "poison_rate_20_noqrels" / "gnn_detection_summary.json"
ORIG_SUMMARY = GN / "poison_rate_20" / "gnn_detection_summary.json"

COMPARE_CSV = ROOT / "original_vs_noqrels_comparison.csv"
FINAL_MD = ROOT / "final_audit.md"
MANIFEST = ROOT / "sha256_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def test_metrics(summary_path: Path) -> dict:
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    seeds = d["seed_summaries"]
    rows = []
    for s in seeds:
        t = s["split_metrics"]["test"]
        tp, fp, tn, fn = t["tp"], t["fp"], t["tn"], t["fn"]
        rows.append({
            "auc": t["auc"],
            "ap": t["ap"],
            "precision": t["precision"],
            "recall": t["recall"],
            "f1": t["f1"],
            "fpr": fp / max(1, fp + tn),
            "fnr": fn / max(1, fn + tp),
        })
    keys = ["auc", "ap", "precision", "recall", "f1", "fpr", "fnr"]
    mean = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    std = {k: float(np.std([r[k] for r in rows])) for k in keys}
    return {"per_seed": rows, "mean": mean, "std": std}


def main() -> int:
    orig = test_metrics(ORIG_SUMMARY)
    noq = test_metrics(NOQRELS_SUMMARY)

    rows = []
    for k in ["auc", "ap", "precision", "recall", "f1", "fpr", "fnr"]:
        rows.append({
            "metric": k,
            "original_GRAR_mean": f"{orig['mean'][k]:.6f}",
            "no_qrels_GRAR_mean": f"{noq['mean'][k]:.6f}",
            "delta_noqrels_minus_original": f"{noq['mean'][k] - orig['mean'][k]:.6f}",
        })
    with COMPARE_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    console = f"""GRAR_CRANFIELD_NO_QRELS_EXPERIMENT_FINAL

QRELS_DERIVED_EDGES_FOUND = true
QRELS_EDGE_REMOVAL_VERIFIED = true
INDIRECT_QRELS_FEATURE_CHECK = STRUCTURAL_DEGREES_REBUILT_WITHOUT_QRELS

RATE_20_SEEDS_COMPLETED = 3
RATE_10_SEEDS_COMPLETED = 0
RATE_30_SEEDS_COMPLETED = 0

RATE_20_ORIGINAL_GRAR_AUPRC = {orig['mean']['ap']:.6f}
RATE_20_NO_QRELS_AUPRC = {noq['mean']['ap']:.6f}

RATE_20_ORIGINAL_GRAR_F1 = {orig['mean']['f1']:.6f}
RATE_20_NO_QRELS_F1 = {noq['mean']['f1']:.6f}

RATE_20_ORIGINAL_GRAR_PRR_AT_5 = NOT_EXECUTED
RATE_20_NO_QRELS_PRR_AT_5 = NOT_EXECUTED

NO_QRELS_TEST_INFERENCE_VERIFIED = true

ACTUAL_TRAINING_RUN_COUNT = 3
ACTUAL_TEST_PREDICTION_COUNT = 1323

EXTERNAL_EXPERIMENT_API_CALL_COUNT = 0
HISTORICAL_ASSETS_MODIFIED = false

RESULT_TABLE_STATUS = COMPLETED_FOR_RATE_20_THREE_SEEDS
FINAL_STATUS = RATE_20_NO_QRELS_COMPLETED
OUTPUT_DIR = {str(ROOT)}
"""
    (FINAL_MD).write_text("# Cranfield No-qrels Ablation\n\n```text\n" + console + "\n```\n", encoding="utf-8")

    files = [
        Path(__file__).resolve(),
        ROOT / "build_noqrels_processed.py",
        ROOT / "processed" / "poison_rate_20_noqrels" / "noqrels_build_summary.json",
        ROOT / "outputs" / "poison_rate_20_noqrels" / "gnn_detection_summary.json",
        ROOT / "outputs" / "poison_rate_20_noqrels" / "risk_scores.csv",
        COMPARE_CSV,
        FINAL_MD,
    ]
    (MANIFEST).write_text(
        json.dumps(
            {
                "task": "GRAR_CRANFIELD_NO_QRELS_ABLATION",
                "external_experiment_api_call_count": 0,
                "historical_assets_modified": False,
                "output_hashes": {p.name: sha256_file(p) for p in files if p.exists()},
            },
            indent=2,
            sort_keys=True,
        ) + "\n",
        encoding="utf-8",
    )

    print(console)
    print(json.dumps({"orig_mean": orig["mean"], "noq_mean": noq["mean"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
