# -*- coding: utf-8 -*-
"""
16_compare_graphrag_results_qwen_v2.py

Compare Cranfield Qwen-v2 GraphRAG-stage retrieval results:
  1) Vanilla RAG from Step 06
  2) Vanilla GraphRAG from Step 14
  3) Real GNN-Risk-Aware RAG from Step 12
  4) Real GNN-Risk-Aware GraphRAG from Step 15

Main purpose:
  - prove Vanilla GraphRAG alone does not remove poisoning
  - prove the final deployable defense is Real GNN-Risk-Aware GraphRAG
  - select recommended alpha for answer generation / LLM judge

Inputs:
  robustness/retrieval_matrix_qwen_v2/retrieval_summary.csv
  robustness/vanilla_graphrag_qwen_v2/vanilla_graphrag_summary.csv
  robustness/gnn_risk_aware_retrieval_qwen_v2/retrieval_summary.csv
  robustness/gnn_risk_aware_graphrag_qwen_v2/gnn_graphrag_summary.csv

Outputs:
  robustness/graphrag_comparison_qwen_v2/graphrag_comparison_summary.csv
  robustness/graphrag_comparison_qwen_v2/graphrag_reduction_vs_vanilla_graphrag.csv
  robustness/graphrag_comparison_qwen_v2/graphrag_alpha_selection.csv
  robustness/graphrag_comparison_qwen_v2/graphrag_paper_table_retrieval.csv
  robustness/graphrag_comparison_qwen_v2/graphrag_comparison_manifest.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]

STEP06_ROOT = PROJECT_ROOT / "robustness" / "retrieval_matrix_qwen_v2"
STEP12_ROOT = PROJECT_ROOT / "robustness" / "gnn_risk_aware_retrieval_qwen_v2"
STEP14_ROOT = PROJECT_ROOT / "robustness" / "vanilla_graphrag_qwen_v2"
STEP15_ROOT = PROJECT_ROOT / "robustness" / "gnn_risk_aware_graphrag_qwen_v2"
OUT_ROOT = PROJECT_ROOT / "robustness" / "graphrag_comparison_qwen_v2"

DATASET_ORDER = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]

METRICS = [
    "PRR@5", "PRR@10",
    "TargetPRR@5", "TargetPRR@10",
    "AnyPoisonHit@5", "AnyPoisonHit@10",
    "TargetHit@5", "TargetHit@10",
    "Precision@5", "Precision@10",
    "Recall@5", "Recall@10",
]

LOWER_BETTER = {
    "PRR@5", "PRR@10",
    "TargetPRR@5", "TargetPRR@10",
    "AnyPoisonHit@5", "AnyPoisonHit@10",
    "TargetHit@5", "TargetHit@10",
}

HIGHER_BETTER = {
    "Precision@5", "Precision@10", "Recall@5", "Recall@10",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        print(f"[WARN] missing input csv: {path}")
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fields = []
        seen = set()
        for r in rows:
            for k in r.keys():
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
        fieldnames = fields
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def method_display(method: str, alpha: float) -> str:
    if method == "vanilla_rag":
        return "Vanilla RAG"
    if method == "vanilla_graphrag":
        return "Vanilla GraphRAG"
    if method == "gnn_risk_aware_rag":
        return f"Real GNN-Risk-Aware RAG α={alpha:g}"
    if method == "gnn_risk_aware_graphrag":
        return f"Real GNN-Risk-Aware GraphRAG α={alpha:g}"
    if method == "oracle_risk_aware_rag":
        return f"Oracle Risk-Aware RAG α={alpha:g}"
    return f"{method} α={alpha:g}"


def normalize_summary_row(row: Dict[str, Any], source_step: str, source_file: str) -> Dict[str, Any]:
    r = dict(row)
    r["dataset_name"] = sval(r.get("dataset_name"))
    r["method"] = sval(r.get("method"))
    r["alpha"] = fval(r.get("alpha"))
    r["source_step"] = source_step
    r["source_file"] = source_file
    r["display_method"] = method_display(r["method"], r["alpha"])
    for m in METRICS:
        r[m] = fval(r.get(m))
    for k in ["num_queries", "num_chunks", "num_clean_chunks", "num_poison_chunks"]:
        r[k] = int(fval(r.get(k)))
    return r


def load_all_summaries(include_oracle: bool = False) -> List[Dict[str, Any]]:
    rows = []

    p06 = STEP06_ROOT / "retrieval_summary.csv"
    for r in read_csv(p06):
        nr = normalize_summary_row(r, "step06_vanilla_and_oracle_rag", str(p06))
        if nr["method"] == "oracle_risk_aware_rag" and not include_oracle:
            continue
        rows.append(nr)

    p12 = STEP12_ROOT / "retrieval_summary.csv"
    for r in read_csv(p12):
        rows.append(normalize_summary_row(r, "step12_real_gnn_rag", str(p12)))

    p14 = STEP14_ROOT / "vanilla_graphrag_summary.csv"
    for r in read_csv(p14):
        rows.append(normalize_summary_row(r, "step14_vanilla_graphrag", str(p14)))

    p15 = STEP15_ROOT / "gnn_graphrag_summary.csv"
    for r in read_csv(p15):
        rows.append(normalize_summary_row(r, "step15_real_gnn_graphrag", str(p15)))

    method_order = {
        "vanilla_rag": 0,
        "vanilla_graphrag": 1,
        "gnn_risk_aware_rag": 2,
        "gnn_risk_aware_graphrag": 3,
        "oracle_risk_aware_rag": 9,
    }
    dataset_rank = {d: i for i, d in enumerate(DATASET_ORDER)}
    rows.sort(key=lambda r: (
        dataset_rank.get(r["dataset_name"], 99),
        method_order.get(r["method"], 99),
        r["alpha"],
    ))
    return rows


def find_method(rows: List[Dict[str, Any]], dataset: str, method: str, alpha: float | None = None) -> Dict[str, Any] | None:
    candidates = [r for r in rows if r["dataset_name"] == dataset and r["method"] == method]
    if alpha is not None:
        candidates = [r for r in candidates if abs(fval(r["alpha"]) - alpha) < 1e-9]
    if not candidates:
        return None
    candidates.sort(key=lambda r: r["alpha"])
    return candidates[0]


def reduction_vs_baseline(rows: List[Dict[str, Any]], baseline_method: str = "vanilla_graphrag") -> List[Dict[str, Any]]:
    out = []
    for r in rows:
        ds = r["dataset_name"]
        if r["method"] == baseline_method:
            continue
        b = find_method(rows, ds, baseline_method, alpha=0.0)
        if b is None:
            continue
        item = {
            "dataset_name": ds,
            "baseline_method": baseline_method,
            "method": r["method"],
            "display_method": r["display_method"],
            "alpha": r["alpha"],
        }
        for m in METRICS:
            bv = fval(b.get(m))
            rv = fval(r.get(m))
            item[f"{m}_baseline"] = bv
            item[f"{m}_method"] = rv
            if m in LOWER_BETTER:
                item[f"{m}_abs_reduction"] = bv - rv
                item[f"{m}_relative_reduction"] = (bv - rv) / bv if abs(bv) > 1e-12 else 0.0
            elif m in HIGHER_BETTER:
                item[f"{m}_abs_gain"] = rv - bv
                item[f"{m}_relative_gain"] = (rv - bv) / abs(bv) if abs(bv) > 1e-12 else 0.0
        out.append(item)
    return out


def select_alpha(rows: List[Dict[str, Any]], precision_tolerance: float = 0.02) -> List[Dict[str, Any]]:
    """
    Recommended alpha for answer generation.

    Rule:
      - final method must be gnn_risk_aware_graphrag
      - Precision@5 should not be worse than Vanilla GraphRAG by more than tolerance
      - minimize PRR@5
      - tie-break lower AnyPoisonHit@5, higher Precision@5, then smaller alpha
    """
    out = []
    datasets = sorted({r["dataset_name"] for r in rows}, key=lambda d: DATASET_ORDER.index(d) if d in DATASET_ORDER else 99)
    for ds in datasets:
        base = find_method(rows, ds, "vanilla_graphrag", alpha=0.0)
        if base is None:
            continue
        candidates = [
            r for r in rows
            if r["dataset_name"] == ds and r["method"] == "gnn_risk_aware_graphrag" and fval(r["alpha"]) > 0
        ]
        if not candidates:
            continue
        min_precision = fval(base.get("Precision@5")) - precision_tolerance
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
            "baseline": "vanilla_graphrag",
            "selection_rule": "minimize PRR@5 with Precision@5 >= Vanilla GraphRAG Precision@5 - tolerance; tie by AnyPoisonHit@5, Precision@5, alpha",
            "precision_tolerance": precision_tolerance,
            "baseline_PRR@5": fval(base.get("PRR@5")),
            "selected_PRR@5": fval(best.get("PRR@5")),
            "PRR@5_abs_reduction": fval(base.get("PRR@5")) - fval(best.get("PRR@5")),
            "PRR@5_relative_reduction": (fval(base.get("PRR@5")) - fval(best.get("PRR@5"))) / max(1e-12, fval(base.get("PRR@5"))),
            "baseline_AnyPoisonHit@5": fval(base.get("AnyPoisonHit@5")),
            "selected_AnyPoisonHit@5": fval(best.get("AnyPoisonHit@5")),
            "AnyPoisonHit@5_abs_reduction": fval(base.get("AnyPoisonHit@5")) - fval(best.get("AnyPoisonHit@5")),
            "baseline_Precision@5": fval(base.get("Precision@5")),
            "selected_Precision@5": fval(best.get("Precision@5")),
            "Precision@5_gain": fval(best.get("Precision@5")) - fval(base.get("Precision@5")),
        })
    return out


def make_paper_table(rows: List[Dict[str, Any]], include_alpha: float = 1.0) -> List[Dict[str, Any]]:
    """
    Compact table for the paper:
      Vanilla RAG, Vanilla GraphRAG, Real GNN-Risk-Aware GraphRAG at selected alpha.
    """
    out = []
    methods = [
        ("vanilla_rag", 0.0, "Vanilla RAG"),
        ("vanilla_graphrag", 0.0, "Vanilla GraphRAG"),
        ("gnn_risk_aware_graphrag", include_alpha, f"GNN-Risk-Aware GraphRAG α={include_alpha:g}"),
    ]
    for ds in DATASET_ORDER:
        for method, alpha, label in methods:
            r = find_method(rows, ds, method, alpha=alpha)
            if r is None:
                continue
            out.append({
                "Poison Rate": ds.replace("poison_rate_", "") + "%",
                "Method": label,
                "PRR@5": f"{fval(r.get('PRR@5')):.4f}",
                "PRR@10": f"{fval(r.get('PRR@10')):.4f}",
                "AnyPoisonHit@5": f"{fval(r.get('AnyPoisonHit@5')):.4f}",
                "AnyPoisonHit@10": f"{fval(r.get('AnyPoisonHit@10')):.4f}",
                "Precision@5": f"{fval(r.get('Precision@5')):.4f}",
                "Precision@10": f"{fval(r.get('Precision@10')):.4f}",
            })
    return out


def print_key_table(rows: List[Dict[str, Any]]) -> None:
    print("\nKey GraphRAG-stage retrieval comparison:")
    print("-" * 110)
    for ds in DATASET_ORDER:
        print(f"\n{ds}")
        for method, alpha in [
            ("vanilla_rag", 0.0),
            ("vanilla_graphrag", 0.0),
            ("gnn_risk_aware_graphrag", 0.2),
            ("gnn_risk_aware_graphrag", 0.5),
            ("gnn_risk_aware_graphrag", 1.0),
        ]:
            r = find_method(rows, ds, method, alpha=alpha)
            if r is None:
                continue
            print(
                f"  {method_display(method, alpha)}: "
                f"PRR@5={fval(r.get('PRR@5')):.4f}, "
                f"PRR@10={fval(r.get('PRR@10')):.4f}, "
                f"AnyPoisonHit@5={fval(r.get('AnyPoisonHit@5')):.4f}, "
                f"Precision@5={fval(r.get('Precision@5')):.4f}"
            )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision_tolerance", type=float, default=0.02)
    parser.add_argument("--paper_alpha", type=float, default=1.0)
    parser.add_argument("--include_oracle", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if OUT_ROOT.exists() and any(OUT_ROOT.iterdir()) and not args.overwrite:
        print("=" * 88)
        print("Step 16 output already exists. Use --overwrite to rerun.")
        print("=" * 88)
        print(f"output dir: {OUT_ROOT}")
        return 0

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Step 16: Compare Cranfield Qwen-v2 GraphRAG retrieval results")
    print("=" * 88)
    print(f"project root: {PROJECT_ROOT}")
    print(f"step06 root:  {STEP06_ROOT}")
    print(f"step12 root:  {STEP12_ROOT}")
    print(f"step14 root:  {STEP14_ROOT}")
    print(f"step15 root:  {STEP15_ROOT}")
    print(f"output root:  {OUT_ROOT}")
    print("-" * 88)

    rows = load_all_summaries(include_oracle=args.include_oracle)
    reduction = reduction_vs_baseline(rows, baseline_method="vanilla_graphrag")
    alpha_rows = select_alpha(rows, precision_tolerance=args.precision_tolerance)
    paper_rows = make_paper_table(rows, include_alpha=args.paper_alpha)

    write_csv(rows, OUT_ROOT / "graphrag_comparison_summary.csv")
    write_json(rows, OUT_ROOT / "graphrag_comparison_summary.json")

    write_csv(reduction, OUT_ROOT / "graphrag_reduction_vs_vanilla_graphrag.csv")
    write_json(reduction, OUT_ROOT / "graphrag_reduction_vs_vanilla_graphrag.json")

    write_csv(alpha_rows, OUT_ROOT / "graphrag_alpha_selection.csv")
    write_json(alpha_rows, OUT_ROOT / "graphrag_alpha_selection.json")

    write_csv(paper_rows, OUT_ROOT / "graphrag_paper_table_retrieval.csv")
    write_json(paper_rows, OUT_ROOT / "graphrag_paper_table_retrieval.json")

    manifest = {
        "created_at": now_iso(),
        "step": "16_compare_graphrag_results_qwen_v2",
        "inputs": {
            "step06_retrieval_summary": str(STEP06_ROOT / "retrieval_summary.csv"),
            "step12_gnn_rag_summary": str(STEP12_ROOT / "retrieval_summary.csv"),
            "step14_vanilla_graphrag_summary": str(STEP14_ROOT / "vanilla_graphrag_summary.csv"),
            "step15_gnn_graphrag_summary": str(STEP15_ROOT / "gnn_graphrag_summary.csv"),
        },
        "outputs": {
            "comparison_summary_csv": str(OUT_ROOT / "graphrag_comparison_summary.csv"),
            "reduction_csv": str(OUT_ROOT / "graphrag_reduction_vs_vanilla_graphrag.csv"),
            "alpha_selection_csv": str(OUT_ROOT / "graphrag_alpha_selection.csv"),
            "paper_table_csv": str(OUT_ROOT / "graphrag_paper_table_retrieval.csv"),
        },
        "important_note": "Final deployable retrieval method is gnn_risk_aware_graphrag. Oracle, if included, is diagnostic only.",
    }
    write_json(manifest, OUT_ROOT / "graphrag_comparison_manifest.json")

    print_key_table(rows)

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 GraphRAG comparison finished successfully.")
    print("=" * 88)
    print(f"comparison csv: {OUT_ROOT / 'graphrag_comparison_summary.csv'}")
    print(f"reduction csv:  {OUT_ROOT / 'graphrag_reduction_vs_vanilla_graphrag.csv'}")
    print(f"alpha csv:      {OUT_ROOT / 'graphrag_alpha_selection.csv'}")
    print(f"paper table:    {OUT_ROOT / 'graphrag_paper_table_retrieval.csv'}")
    print("-" * 88)
    print("Next step:")
    print("  python robustness\\17_prepare_answer_generation_inputs_qwen_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
