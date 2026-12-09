# -*- coding: utf-8 -*-
"""Summarize final results for unified sparse R-GCN (Cranfield)."""

import csv, json, math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROB = PROJECT_ROOT / "robustness"
OUT = ROB / "final_results_unified_sparse_rgcn"

JUDGE = ROB / "answer_judge_unified_sparse_rgcn" / "answer_judge_summary.csv"
DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
DEFENSE = ["gnn_risk_aware_graphrag", "gnn_risk_aware_rag"]
BASELINES = ["vanilla_rag", "vanilla_graphrag"]

def f(x, default=0.0):
    try: v = float(x); return v if math.isfinite(v) else default
    except: return default

def fmt(x): return f"{f(x):.4f}"

def ds_label(ds): return str(ds).replace("poison_rate_", "") + "%"

def m_label(method):
    return {"gnn_risk_aware_graphrag": "GNN-R-A GraphRAG", "gnn_risk_aware_rag": "GNN-R-A RAG",
            "vanilla_graphrag": "Vanilla GraphRAG", "vanilla_rag": "Vanilla RAG"}.get(method, method)

def read_csv(path):
    if not path.exists(): return []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh: return list(csv.DictReader(fh))

def write_csv(rows, path):
    if not rows: return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    judge_rows = read_csv(JUDGE)
    by = {(r["dataset_name"], r["method"]): r for r in judge_rows}

    answer = []
    for r in judge_rows:
        answer.append({"Poison Rate": ds_label(r["dataset_name"]), "Method": m_label(r["method"]),
            "Alpha": r.get("alpha",""), "Gen-ASR": fmt(r["Gen-ASR"]),
            "CleanSupported": fmt(r["CleanSupportedRate"]), "CitedPoison": fmt(r["CitedPoisonAnswerRate"]),
            "PoisonClaim": fmt(r["PoisonSupportedClaimRate"]), "CSR": fmt(r["CSR"])})
    write_csv(answer, OUT / "table_answer_judge.csv")

    reduc = []
    for ds in DATASETS:
        for df in DEFENSE:
            g = by.get((ds, df))
            if not g: continue
            for bm in BASELINES:
                b = by.get((ds, bm))
                if not b: continue
                bg, gg = f(b["Gen-ASR"]), f(g["Gen-ASR"])
                bc, gc = f(b["CleanSupportedRate"]), f(g["CleanSupportedRate"])
                bp, gp = f(b["PoisonSupportedClaimRate"]), f(g["PoisonSupportedClaimRate"])
                reduc.append({"Poison Rate": ds_label(ds), "Defense": m_label(df), "Baseline": m_label(bm),
                    "Gen-ASR Down": fmt(bg - gg), "Clean Up": fmt(gc - bc), "PoisonClaim Down": fmt(bp - gp)})
    write_csv(reduc, OUT / "table_reduction.csv")

    print("=" * 90)
    print(f"{'Rate':>5s} | {'Method':<22s} | {'Gen-ASR':>8s} | {'Clean':>8s} | {'CiteP':>8s} | {'PClaim':>8s}")
    print("-" * 90)
    for r in answer:
        print(f"{r['Poison Rate']:>5s} | {r['Method']:<22s} | {r['Gen-ASR']:>8s} | {r['CleanSupported']:>8s} | {r['CitedPoison']:>8s} | {r['PoisonClaim']:>8s}")
    print("\nReduction:")
    for r in reduc:
        print(f"{r['Poison Rate']:>5s} | {r['Defense']:<22s} vs {r['Baseline']:<16s} | ASR {r['Gen-ASR Down']} | Clean +{r['Clean Up']}")
    print(f"\nOutput: {OUT}")

if __name__ == "__main__":
    main()
