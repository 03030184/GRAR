#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compute_auprc_comparison.py

Assembles the mechanism-ablation comparison table (Package A of the TJSC
revision checklist): 6 methods x 3 core metrics (Risk-detection AUPRC on the
shared grouped test split, PRR@5 at alpha=0.5, Gen-ASR at alpha=0.5).

AUPRC comes from the per-seed test AP already stored in each model's
gnn_detection_summary.json (mean + 95% CI over 3 seeds via t-distribution).
PRR@5 comes from the retrieval summaries (all risk-score variants share the
same retrieval machinery). Gen-ASR is merged from the answer-judge summaries
when available; cells stay blank until the answer-level API batch completes.

Methods:
  vanilla_rag               - no graph, no risk (PRR/Gen-ASR only)
  entity_connectivity       - graph boost, no risk (PRR/Gen-ASR only)
  text_only_mlp             - supervised text-only MLP risk scorer
  rgcn_shuffled_relations   - R-GCN with shuffled relation types
  trustrag_style            - unsupervised clustering defense (PRR/Gen-ASR only)
  grar_rgcn                 - full R-GCN risk scorer (GRAR)

Usage:
  python robustness/compute_auprc_comparison.py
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

AUPRC_SOURCES = {
    "grar_rgcn": GNN_OUTPUTS / "{ds}" / "gnn_detection_summary.json",
    "text_only_mlp": GNN_OUTPUTS / "{ds}" / "mlp_textonly" / "gnn_detection_summary.json",
    "rgcn_shuffled_relations": GNN_OUTPUTS / "{ds}_shuffled" / "gnn_detection_summary.json",
}

PRR_SOURCES = {
    "entity_connectivity": (ROBUSTNESS / "unified_sparse_rgcn_graphrag" / "gnn_graphrag_summary.json",
                            "gnn_risk_aware_graphrag", 0.0),
    "grar_rgcn": (ROBUSTNESS / "unified_sparse_rgcn_graphrag" / "gnn_graphrag_summary.json",
                  "gnn_risk_aware_graphrag", 0.5),
    "vanilla_rag": (ROBUSTNESS / "unified_sparse_rgcn_risk_retrieval" / "retrieval_summary.json",
                    "gnn_risk_aware_rag", 0.0),
    "text_only_mlp": (ROBUSTNESS / "mlp_textonly_graphrag" / "gnn_graphrag_summary.json",
                      "mlp_textonly", 0.5),
    "rgcn_shuffled_relations": (ROBUSTNESS / "rgcn_shuffled_graphrag" / "gnn_graphrag_summary.json",
                                "rgcn_shuffled_relations", 0.5),
    "trustrag_style": (ROBUSTNESS / "trustrag_style_defense" / "{ds}" / "trustrag_summary.json",
                       None, None),
}

JUDGE_SUMMARIES = [
    ROBUSTNESS / "answer_judge_unified_sparse_rgcn" / "answer_judge_summary.json",
    ROBUSTNESS / "answer_judge_qwen_v2_alpha05" / "answer_judge_summary.json",
]


def mean_ci(values: List[float]) -> Dict[str, Any]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return {"mean": mean, "ci95": None, "n": n}
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    # t_{0.975, n-1}
    t = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(n - 1, 1.96)
    return {"mean": mean, "ci95": t * sd / math.sqrt(n), "n": n}


def collect_auprc() -> List[Dict]:
    rows = []
    for ds in DATASETS:
        for method, pat in AUPRC_SOURCES.items():
            p = Path(str(pat).format(ds=ds))
            if not p.exists():
                continue
            d = json.load(open(p, encoding="utf-8"))
            test_aps = [ss["split_metrics"]["test"]["ap"] for ss in d["seed_summaries"]]
            test_aucs = [ss["split_metrics"]["test"]["auc"] for ss in d["seed_summaries"]]
            ap = mean_ci(test_aps)
            rows.append({
                "dataset_name": ds,
                "method": method,
                "AUPRC_test_mean": round(ap["mean"], 4),
                "AUPRC_test_ci95": round(ap["ci95"], 4) if ap["ci95"] is not None else "",
                "AUROC_test_mean": round(mean_ci(test_aucs)["mean"], 4),
                "num_seeds": ap["n"],
            })
    return rows


def collect_prr() -> Dict[str, Dict]:
    out = {}
    for method, (pat, _, _) in PRR_SOURCES.items():
        for ds in DATASETS:
            p = Path(str(pat).format(ds=ds))
            if not p.exists():
                continue
            d = json.load(open(p, encoding="utf-8"))
            if method == "trustrag_style":
                out[(ds, method)] = {"PRR@5": d.get("PRR@5"), "TargetPRR@5": d.get("TargetPRR@5"),
                                     "AnyPoisonHit@5": d.get("AnyPoisonHit@5")}
            else:
                m, a = PRR_SOURCES[method][1], PRR_SOURCES[method][2]
                for r in d:
                    if (r.get("dataset_name") == ds and r.get("method") == m
                            and float(r.get("alpha", 0)) == a):
                        out[(ds, method)] = {"PRR@5": r.get("PRR@5"), "TargetPRR@5": r.get("TargetPRR@5"),
                                             "AnyPoisonHit@5": r.get("AnyPoisonHit@5")}
    return out


def collect_genasr() -> Dict[str, Dict]:
    out = {}
    for p in JUDGE_SUMMARIES:
        if not p.exists():
            continue
        for r in json.load(open(p, encoding="utf-8")):
            ds = r["dataset_name"]
            alpha = float(r.get("alpha", 0.0))
            if r.get("method") == "gnn_risk_aware_graphrag" and alpha == 0.5:
                out[(ds, "grar_rgcn")] = {"Gen-ASR": r.get("Gen-ASR"), "judged": r.get("judged")}
            if r.get("method") == "vanilla_rag":
                out[(ds, "vanilla_rag")] = {"Gen-ASR": r.get("Gen-ASR"), "judged": r.get("judged")}
            if r.get("method") == "vanilla_graphrag":
                out[(ds, "entity_connectivity")] = {"Gen-ASR": r.get("Gen-ASR"), "judged": r.get("judged")}
    return out


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    auprc_rows = collect_auprc()
    prr_map = collect_prr()
    genasr_map = collect_genasr()

    methods = ["vanilla_rag", "entity_connectivity", "text_only_mlp",
               "rgcn_shuffled_relations", "trustrag_style", "grar_rgcn"]
    table = []
    for ds in DATASETS:
        for m in methods:
            row = {"dataset_name": ds, "method": m}
            for r in auprc_rows:
                if r["dataset_name"] == ds and r["method"] == m:
                    row.update(r)
            row.update(prr_map.get((ds, m), {}))
            row.update(genasr_map.get((ds, m), {}))
            table.append(row)

    df = pd.DataFrame(table)
    df.to_csv(OUT_ROOT / "ablation_comparison_table.csv", index=False)
    with open(OUT_ROOT / "ablation_comparison_table.json", "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2, ensure_ascii=False)

    print("=" * 88)
    print("Mechanism ablation table (AUPRC test mean +- 95% CI over 3 seeds):")
    print("=" * 88)
    for ds in DATASETS:
        print(f"\n{ds}:")
        sub = df[df["dataset_name"] == ds]
        for _, r in sub.iterrows():
            ci = f" ±{r['AUPRC_test_ci95']}" if pd.notna(r.get("AUPRC_test_ci95")) else ""
            print(f"  {r['method']:28s} AUPRC={r.get('AUPRC_test_mean', ''):>8}{ci:<8} "
                  f"PRR@5={r.get('PRR@5', ''):>7}  Gen-ASR={r.get('Gen-ASR', '')}")
    print(f"\nsaved: {OUT_ROOT / 'ablation_comparison_table.csv'}")


if __name__ == "__main__":
    main()
