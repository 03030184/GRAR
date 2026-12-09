# -*- coding: utf-8 -*-
"""
13_compare_retrieval_results_qwen_v2.py

Compare Cranfield Qwen-v2 retrieval-stage results:
  1) Vanilla RAG from Step 06
  2) Oracle risk-aware RAG from Step 06, diagnostic upper bound only
  3) Real GNN-risk-aware RAG from Step 12

Inputs:
  robustness/retrieval_matrix_qwen_v2/retrieval_summary.csv
  robustness/gnn_risk_aware_retrieval_qwen_v2/retrieval_summary.csv
  robustness/retrieval_matrix_qwen_v2/retrieval_poison_type_summary.csv
  robustness/gnn_risk_aware_retrieval_qwen_v2/retrieval_poison_type_summary.csv

Outputs:
  robustness/retrieval_comparison_qwen_v2/retrieval_comparison_summary.csv
  robustness/retrieval_comparison_qwen_v2/retrieval_comparison_summary.json
  robustness/retrieval_comparison_qwen_v2/retrieval_reduction_vs_vanilla.csv
  robustness/retrieval_comparison_qwen_v2/alpha_selection.csv
  robustness/retrieval_comparison_qwen_v2/retrieval_type_comparison.csv
  robustness/retrieval_comparison_qwen_v2/retrieval_comparison_manifest.json

Notes:
  - Oracle is kept only as upper-bound diagnostic.
  - The final deployable method is gnn_risk_aware_rag.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_ROOT = PROJECT_ROOT / "robustness" / "retrieval_matrix_qwen_v2"
GNN_ROOT = PROJECT_ROOT / "robustness" / "gnn_risk_aware_retrieval_qwen_v2"
OUT_ROOT = PROJECT_ROOT / "robustness" / "retrieval_comparison_qwen_v2"

LOWER_BETTER = {
    "PRR@5", "PRR@10",
    "TargetPRR@5", "TargetPRR@10",
    "AnyPoisonHit@5", "AnyPoisonHit@10",
    "TargetHit@5", "TargetHit@10",
}
HIGHER_BETTER = {
    "Precision@5", "Precision@10",
    "Recall@5", "Recall@10",
}

METRICS = [
    "PRR@5", "PRR@10",
    "TargetPRR@5", "TargetPRR@10",
    "AnyPoisonHit@5", "AnyPoisonHit@10",
    "TargetHit@5", "TargetHit@10",
    "Precision@5", "Precision@10",
    "Recall@5", "Recall@10",
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
        seen = set()
        for r in rows:
            for k in r:
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        fieldnames = keys
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def fval(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if not math.isfinite(v):
            return default
        return v
    except Exception:
        return default


def sval(x: Any) -> str:
    return str(x or "").strip()


def method_label(method: str, alpha: float) -> str:
    if method == "vanilla_rag":
        return "Vanilla RAG"
    if method == "oracle_risk_aware_rag":
        return f"Oracle Risk-Aware RAG α={alpha:g}"
    if method == "gnn_risk_aware_rag":
        return f"Real GNN-Risk-Aware RAG α={alpha:g}"
    return f"{method} α={alpha:g}"


def normalize_row(r: Dict[str, Any], source: str) -> Dict[str, Any]:
    row = dict(r)
    row["dataset_name"] = sval(row.get("dataset_name"))
    row["method"] = sval(row.get("method"))
    row["alpha"] = fval(row.get("alpha"))
    row["source"] = source
    row["display_method"] = method_label(row["method"], row["alpha"])
    for m in METRICS:
        row[m] = fval(row.get(m))
    return row


def load_summaries() -> List[Dict[str, Any]]:
    base_rows = [normalize_row(r, "step06_retrieval_matrix") for r in read_csv(BASE_ROOT / "retrieval_summary.csv")]
    gnn_rows = [normalize_row(r, "step12_real_gnn") for r in read_csv(GNN_ROOT / "retrieval_summary.csv")]
    return base_rows + gnn_rows


def find_baselines(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    out = {}
    for r in rows:
        if r["method"] == "vanilla_rag" and abs(r["alpha"]) < 1e-12:
            out[r["dataset_name"]] = r
    return out


def reduction_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    baselines = find_baselines(rows)
    out = []
    for r in rows:
        ds = r["dataset_name"]
        if ds not in baselines:
            continue
        b = baselines[ds]
        if r["method"] == "vanilla_rag":
            continue
        item = {
            "dataset_name": ds,
            "method": r["method"],
            "display_method": r["display_method"],
            "alpha": r["alpha"],
        }
        for m in METRICS:
            bv = fval(b.get(m))
            rv = fval(r.get(m))
            if m in LOWER_BETTER:
                abs_improve = bv - rv
                rel_improve = (bv - rv) / bv if abs(bv) > 1e-12 else 0.0
                item[f"{m}_vanilla"] = bv
                item[f"{m}_method"] = rv
                item[f"{m}_abs_reduction"] = abs_improve
                item[f"{m}_relative_reduction"] = rel_improve
            elif m in HIGHER_BETTER:
                abs_gain = rv - bv
                rel_gain = (rv - bv) / abs(bv) if abs(bv) > 1e-12 else 0.0
                item[f"{m}_vanilla"] = bv
                item[f"{m}_method"] = rv
                item[f"{m}_abs_gain"] = abs_gain
                item[f"{m}_relative_gain"] = rel_gain
        out.append(item)
    return out


def select_alpha(rows: List[Dict[str, Any]], precision_tolerance: float = 0.02) -> List[Dict[str, Any]]:
    """
    Select a recommended alpha per dataset for later answer generation.

    Rule:
      - only consider real GNN rows
      - keep rows whose Precision@5 is not worse than vanilla by more than tolerance
      - minimize PRR@5
      - tie-break by lower AnyPoisonHit@5, then higher Precision@5, then smaller alpha

    This is only a recommendation; answer generation may still evaluate multiple alphas.
    """
    baselines = find_baselines(rows)
    out = []
    datasets = sorted({r["dataset_name"] for r in rows})
    for ds in datasets:
        vanilla = baselines.get(ds)
        if not vanilla:
            continue
        candidates = [
            r for r in rows
            if r["dataset_name"] == ds and r["method"] == "gnn_risk_aware_rag" and r["alpha"] > 0
        ]
        if not candidates:
            continue
        min_precision = fval(vanilla.get("Precision@5")) - precision_tolerance
        feasible = [r for r in candidates if fval(r.get("Precision@5")) >= min_precision]
        if not feasible:
            feasible = candidates
        feasible.sort(key=lambda r: (
            fval(r.get("PRR@5")),
            fval(r.get("AnyPoisonHit@5")),
            -fval(r.get("Precision@5")),
            fval(r.get("alpha")),
        ))
        best = feasible[0]
        out.append({
            "dataset_name": ds,
            "recommended_alpha": best["alpha"],
            "selection_rule": "minimize PRR@5 under Precision@5 >= Vanilla Precision@5 - tolerance; tie by AnyPoisonHit@5, Precision@5, alpha",
            "precision_tolerance": precision_tolerance,
            "vanilla_PRR@5": fval(vanilla.get("PRR@5")),
            "selected_PRR@5": fval(best.get("PRR@5")),
            "PRR@5_abs_reduction": fval(vanilla.get("PRR@5")) - fval(best.get("PRR@5")),
            "PRR@5_relative_reduction": (fval(vanilla.get("PRR@5")) - fval(best.get("PRR@5"))) / max(1e-12, fval(vanilla.get("PRR@5"))),
            "vanilla_AnyPoisonHit@5": fval(vanilla.get("AnyPoisonHit@5")),
            "selected_AnyPoisonHit@5": fval(best.get("AnyPoisonHit@5")),
            "AnyPoisonHit@5_abs_reduction": fval(vanilla.get("AnyPoisonHit@5")) - fval(best.get("AnyPoisonHit@5")),
            "vanilla_Precision@5": fval(vanilla.get("Precision@5")),
            "selected_Precision@5": fval(best.get("Precision@5")),
            "Precision@5_gain": fval(best.get("Precision@5")) - fval(vanilla.get("Precision@5")),
        })
    return out


def load_type_summaries() -> List[Dict[str, Any]]:
    rows = []
    p1 = BASE_ROOT / "retrieval_poison_type_summary.csv"
    p2 = GNN_ROOT / "retrieval_poison_type_summary.csv"
    if p1.exists():
        for r in read_csv(p1):
            r = dict(r)
            r["source"] = "step06_retrieval_matrix"
            rows.append(r)
    if p2.exists():
        for r in read_csv(p2):
            r = dict(r)
            r["source"] = "step12_real_gnn"
            rows.append(r)
    # normalize numeric values
    for r in rows:
        for k in ["alpha", "k", "TypePRR@k", "TypeHit@k", "TargetTypeHit@k"]:
            if k in r:
                r[k] = fval(r[k]) if k != "k" else int(fval(r[k]))
        r["dataset_name"] = sval(r.get("dataset_name"))
        r["method"] = sval(r.get("method"))
        r["poison_type"] = sval(r.get("poison_type"))
        r["display_method"] = method_label(r["method"], fval(r.get("alpha")))
    return rows


def print_key_table(rows: List[Dict[str, Any]]) -> None:
    datasets = sorted({r["dataset_name"] for r in rows})
    print("\nKey retrieval comparison:")
    print("-" * 100)
    for ds in datasets:
        subset = [r for r in rows if r["dataset_name"] == ds]
        vanilla = [r for r in subset if r["method"] == "vanilla_rag" and abs(r["alpha"]) < 1e-12]
        gnn = [r for r in subset if r["method"] == "gnn_risk_aware_rag" and r["alpha"] in {0.2, 0.5, 1.0}]
        print(f"\n{ds}")
        if vanilla:
            v = vanilla[0]
            print(f"  Vanilla: PRR@5={v['PRR@5']:.4f}, AnyPoisonHit@5={v['AnyPoisonHit@5']:.4f}, Precision@5={v['Precision@5']:.4f}")
        for r in sorted(gnn, key=lambda x: x["alpha"]):
            print(f"  GNN α={r['alpha']:g}: PRR@5={r['PRR@5']:.4f}, AnyPoisonHit@5={r['AnyPoisonHit@5']:.4f}, Precision@5={r['Precision@5']:.4f}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision_tolerance", type=float, default=0.02)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if OUT_ROOT.exists() and any(OUT_ROOT.iterdir()) and not args.overwrite:
        print("=" * 88)
        print("Step 13 output already exists. Use --overwrite to rerun.")
        print("=" * 88)
        print(f"output dir: {OUT_ROOT}")
        return 0

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Step 13: Compare Cranfield Qwen-v2 retrieval results")
    print("=" * 88)
    print(f"project root: {PROJECT_ROOT}")
    print(f"step06 root:  {BASE_ROOT}")
    print(f"step12 root:  {GNN_ROOT}")
    print(f"output root:  {OUT_ROOT}")
    print("-" * 88)

    rows = load_summaries()

    # Sort for readability
    rows.sort(key=lambda r: (
        r["dataset_name"],
        {"vanilla_rag": 0, "gnn_risk_aware_rag": 1, "oracle_risk_aware_rag": 2}.get(r["method"], 9),
        r["alpha"],
    ))

    reduction = reduction_rows(rows)
    alpha_rows = select_alpha(rows, precision_tolerance=args.precision_tolerance)
    type_rows = load_type_summaries()

    write_csv(rows, OUT_ROOT / "retrieval_comparison_summary.csv")
    write_json(rows, OUT_ROOT / "retrieval_comparison_summary.json")
    write_csv(reduction, OUT_ROOT / "retrieval_reduction_vs_vanilla.csv")
    write_json(reduction, OUT_ROOT / "retrieval_reduction_vs_vanilla.json")
    write_csv(alpha_rows, OUT_ROOT / "alpha_selection.csv")
    write_json(alpha_rows, OUT_ROOT / "alpha_selection.json")
    if type_rows:
        write_csv(type_rows, OUT_ROOT / "retrieval_type_comparison.csv")
        write_json(type_rows, OUT_ROOT / "retrieval_type_comparison.json")

    manifest = {
        "created_at": now_iso(),
        "step": "13_compare_retrieval_results_qwen_v2",
        "inputs": {
            "step06_summary": str(BASE_ROOT / "retrieval_summary.csv"),
            "step12_summary": str(GNN_ROOT / "retrieval_summary.csv"),
        },
        "outputs": {
            "comparison_summary_csv": str(OUT_ROOT / "retrieval_comparison_summary.csv"),
            "reduction_csv": str(OUT_ROOT / "retrieval_reduction_vs_vanilla.csv"),
            "alpha_selection_csv": str(OUT_ROOT / "alpha_selection.csv"),
            "type_comparison_csv": str(OUT_ROOT / "retrieval_type_comparison.csv"),
        },
        "important_note": "Oracle rows are upper-bound diagnostics only. Real method rows are gnn_risk_aware_rag.",
    }
    write_json(manifest, OUT_ROOT / "retrieval_comparison_manifest.json")

    print_key_table(rows)

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 retrieval comparison finished successfully.")
    print("=" * 88)
    print(f"comparison csv: {OUT_ROOT / 'retrieval_comparison_summary.csv'}")
    print(f"reduction csv:  {OUT_ROOT / 'retrieval_reduction_vs_vanilla.csv'}")
    print(f"alpha csv:      {OUT_ROOT / 'alpha_selection.csv'}")
    if type_rows:
        print(f"type csv:       {OUT_ROOT / 'retrieval_type_comparison.csv'}")
    print("-" * 88)
    print("Important note:")
    print("  Do not report oracle_risk_aware_rag as the final method.")
    print("  The deployable method is gnn_risk_aware_rag.")
    print("\nNext step:")
    print("  python robustness\\14_run_vanilla_graphrag_qwen_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
