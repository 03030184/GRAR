#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compute_loto_comparison.py

Assembles the leave-one-poison-type-out table (Package B of the TJSC revision
checklist): 3 held-out attack types x 2 methods (Full GRAR R-GCN vs text-only
MLP), reporting test AUPRC (mean +- 95% CI over 3 seeds) and PRR@5 at alpha=0.5
from the LOTO retrieval runs. Gen-ASR cells are merged from the answer-judge
summaries when available (filled after the answer-level API batch).

Usage:
  python robustness/compute_loto_comparison.py
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROBUSTNESS = PROJECT_ROOT / "robustness"
GNN_OUTPUTS = PROJECT_ROOT / "gnn" / "unified_sparse_rgcn" / "outputs"
OUT_ROOT = ROBUSTNESS / "ablation_results"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
POISON_TYPES = ["conflicting", "hallucinated", "distractor"]
METHODS = ["grar_rgcn", "text_only_mlp"]


def mean_ci(values: List[float]) -> Dict[str, Any]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return {"mean": mean, "ci95": None, "n": n}
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    t = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(n - 1, 1.96)
    return {"mean": mean, "ci95": t * sd / math.sqrt(n), "n": n}


def auprc_source(ds: str, method: str, heldout: str) -> Path:
    if method == "grar_rgcn":
        return GNN_OUTPUTS / f"{ds}_loto_{heldout}" / "gnn_detection_summary.json"
    return GNN_OUTPUTS / ds / f"mlp_textonly_loto_{heldout}" / "gnn_detection_summary.json"


def prr_source(method: str, heldout: str) -> Path:
    if method == "grar_rgcn":
        return ROBUSTNESS / f"grar_loto_{heldout}_graphrag" / "gnn_graphrag_summary.json"
    return ROBUSTNESS / f"mlp_loto_{heldout}_graphrag" / "gnn_graphrag_summary.json"


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in DATASETS:
        for heldout in POISON_TYPES:
            for method in METHODS:
                row = {"dataset_name": ds, "heldout_type": heldout, "method": method}
                # AUPRC on held-out test split
                p = auprc_source(ds, method, heldout)
                if p.exists():
                    d = json.load(open(p, encoding="utf-8"))
                    aps = [ss["split_metrics"]["test"]["ap"] for ss in d["seed_summaries"]]
                    ap = mean_ci(aps)
                    row["AUPRC_test_mean"] = round(ap["mean"], 4)
                    row["AUPRC_test_ci95"] = round(ap["ci95"], 4) if ap["ci95"] is not None else ""
                    row["num_pos"] = d["seed_summaries"][0]["split_metrics"]["test"]["num_pos"]
                # PRR@5 at alpha=0.5 from LOTO retrieval
                p2 = prr_source(method, heldout)
                if p2.exists():
                    for r in json.load(open(p2, encoding="utf-8")):
                        if (r.get("dataset_name") == ds
                                and float(r.get("alpha", 0)) == 0.5):
                            row["PRR@5"] = r.get("PRR@5")
                            row["AnyPoisonHit@5"] = r.get("AnyPoisonHit@5")
                            break
                rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_ROOT / "loto_comparison_table.csv", index=False)
    with open(OUT_ROOT / "loto_comparison_table.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2, ensure_ascii=False)

    print("=" * 88)
    print("Leave-one-poison-type-out table (held-out test AUPRC over 3 seeds; PRR@5 at alpha=0.5):")
    print("=" * 88)
    for ds in DATASETS:
        print(f"\n{ds}:")
        sub = df[df["dataset_name"] == ds]
        for _, r in sub.iterrows():
            ci = f" ±{r['AUPRC_test_ci95']}" if pd.notna(r.get("AUPRC_test_ci95")) else ""
            print(f"  heldout={r['heldout_type']:12s} {r['method']:16s} "
                  f"AUPRC={r.get('AUPRC_test_mean', ''):>8}{ci:<8} PRR@5={r.get('PRR@5', '')}")
    print(f"\nsaved: {OUT_ROOT / 'loto_comparison_table.csv'}")


if __name__ == "__main__":
    main()
