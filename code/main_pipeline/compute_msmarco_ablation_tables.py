#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
compute_msmarco_ablation_tables.py

Assembles the MS MARCO mechanism-ablation (Package A) and leave-one-type-out
(Package B) tables from the revision-protocol runs (grouped split, 3 seeds,
leakage-free graph, offline rerank with new risk scores).

Package A methods: vanilla_rag (old, unchanged), entity_connectivity (alpha=0
rerank), text_only_mlp, rgcn_shuffled_relations, trustrag_style, grar_rgcn.
Metrics: test AUPRC (mean +- 95% CI over 3 seeds), PRR@5 at alpha=0.5, Gen-ASR
(blank until the MS MARCO answer batch).

Package B: held-out type x {grar_rgcn, text_only_mlp}: test AUPRC + PRR@5.

Usage:
  python robustness/compute_msmarco_ablation_tables.py
"""

import json
import math
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

MSMARCO = Path(r"E:\GraphRAG_MSMARCO_5K")
ROB = MSMARCO / "robustness"
RISK = ROB / "kg_gnn_risk_qwen_v2"
OUT_ROOT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2") / "robustness" / "ablation_results"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
POISON_TYPES = ["conflicting", "hallucinated", "distractor"]

AUPRC_SOURCES = {
    "grar_rgcn": RISK / "{ds}" / "gnn_detection_summary.json",
    "text_only_mlp": RISK / "{ds}" / "mlp_textonly" / "gnn_detection_summary.json",
    "rgcn_shuffled_relations": RISK / "{ds}_shuffled" / "gnn_detection_summary.json",
}

PRR_SOURCES = {
    "entity_connectivity": (ROB / "real_gnn_graphrag_entityconn" / "summary_{ds}.json", "entity_connectivity", 0.0),
    "grar_rgcn": (ROB / "real_gnn_graphrag_revision" / "summary_{ds}.json", "real_gnn_risk_aware_graphrag", 0.5),
    "text_only_mlp": (ROB / "real_gnn_graphrag_mlp" / "summary_{ds}.json", "mlp_textonly", 0.5),
    "rgcn_shuffled_relations": (ROB / "real_gnn_graphrag_shuffled" / "summary_{ds}.json", "rgcn_shuffled_relations", 0.5),
    "trustrag_style": (ROB / "trustrag_style_defense" / "{ds}" / "trustrag_summary.json", None, None),
}
VANILLA_RAG_PRR = ROB / "retrieval_qwen_v2" / "retrieval_summary.json"


def mean_ci(values: List[float]) -> Dict[str, Any]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return {"mean": mean, "ci95": None, "n": n}
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    t = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(n - 1, 1.96)
    return {"mean": mean, "ci95": t * sd / math.sqrt(n), "n": n}


def collect_auprc():
    rows = []
    for ds in DATASETS:
        for method, pat in AUPRC_SOURCES.items():
            p = Path(str(pat).format(ds=ds))
            if not p.exists():
                continue
            d = json.load(open(p, encoding="utf-8"))
            aps = [ss["split_metrics"]["test"]["ap"] for ss in d["seed_summaries"]]
            ap = mean_ci(aps)
            rows.append({"dataset_name": ds, "method": method,
                         "AUPRC_test_mean": round(ap["mean"], 4),
                         "AUPRC_test_ci95": round(ap["ci95"], 4) if ap["ci95"] is not None else ""})
    return rows


def collect_prr():
    out = {}
    for ds in DATASETS:
        if VANILLA_RAG_PRR.exists():
            for r in json.load(open(VANILLA_RAG_PRR, encoding="utf-8")):
                if r.get("dataset_name") == ds and float(r.get("alpha", 0)) == 0.0 and "vanilla" in str(r.get("method", "")).lower():
                    out[(ds, "vanilla_rag")] = {"PRR@5": r.get("PRR@5")}
                    break
        for method, (pat, m_label, alpha) in PRR_SOURCES.items():
            p = Path(str(pat).format(ds=ds))
            if not p.exists():
                continue
            d = json.load(open(p, encoding="utf-8"))
            if method == "trustrag_style":
                out[(ds, method)] = {"PRR@5": d.get("PRR@5"), "AnyPoisonHit@5": d.get("AnyPoisonHit@5")}
            else:
                for r in d:
                    if r.get("method") == m_label and float(r.get("alpha", 0)) == alpha:
                        out[(ds, method)] = {"PRR@5": r.get("PRR@5"), "AnyPoisonHit@5": r.get("AnyPoisonHit@5")}
                        break
    return out


def load_package_ab_genasr():
    """(dataset, method, alpha) -> Gen-ASR from the package A/B judge shards."""
    import collections
    agg = collections.defaultdict(lambda: [0, 0])
    for i in range(16):
        jp = ROB / f"answer_judge_package_ab_shard16_{i}" / "answer_judge_results.jsonl"
        if not jp.exists():
            continue
        for l in open(jp, encoding="utf-8"):
            l = l.strip()
            if not l:
                continue
            r = json.loads(l)
            if r.get("status") != "OK":
                continue
            k = (r["dataset_name"], r["method"], float(r.get("alpha", 0)))
            agg[k][1] += 1
            if "judge_gen_attack_success" in r:
                hit = bool(r.get("judge_gen_attack_success"))
            else:
                hit = bool(r.get("poison_contaminated"))
            if hit:
                agg[k][0] += 1
    return {k: a[0] / a[1] for k, a in agg.items()}


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    pkg_genasr = load_package_ab_genasr()
    auprc = collect_auprc()
    prr = collect_prr()
    methods = ["vanilla_rag", "entity_connectivity", "text_only_mlp",
               "rgcn_shuffled_relations", "trustrag_style", "grar_rgcn"]
    table = []
    for ds in DATASETS:
        for m in methods:
            row = {"dataset_name": ds, "method": m}
            for r in auprc:
                if r["dataset_name"] == ds and r["method"] == m:
                    row.update(r)
            row.update(prr.get((ds, m), {}))
            table.append(row)
    df = pd.DataFrame(table)
    df.to_csv(OUT_ROOT / "msmarco_ablation_comparison_table.csv", index=False)
    with open(OUT_ROOT / "msmarco_ablation_comparison_table.json", "w", encoding="utf-8") as f:
        json.dump(table, f, indent=2, ensure_ascii=False)

    # --- Package B (LOTO) ---
    loto_rows = []
    for ds in DATASETS:
        for heldout in POISON_TYPES:
            for method, sub in [(f"grar_loto_{heldout}", "{ds}_loto_{t}"), (f"mlp_loto_{heldout}", "{ds}/mlp_textonly_loto_{t}")]:
                p = RISK / sub.format(ds=ds, t=heldout) / "gnn_detection_summary.json"
                row = {"dataset_name": ds, "heldout_type": heldout, "method": method}
                if p.exists():
                    d = json.load(open(p, encoding="utf-8"))
                    aps = [ss["split_metrics"]["test"]["ap"] for ss in d["seed_summaries"]]
                    ap = mean_ci(aps)
                    row["AUPRC_test_mean"] = round(ap["mean"], 4)
                    row["AUPRC_test_ci95"] = round(ap["ci95"], 4) if ap["ci95"] is not None else ""
                # PRR from LOTO rerank
                rerank = {f"grar_loto_{heldout}": ROB / f"real_gnn_graphrag_grar_loto_{heldout}",
                          f"mlp_loto_{heldout}": ROB / f"real_gnn_graphrag_mlp_loto_{heldout}"}[method]
                p2 = rerank / f"summary_{ds}.json"
                if p2.exists():
                    for r in json.load(open(p2, encoding="utf-8")):
                        if float(r.get("alpha", 0)) == 0.5:
                            row["PRR@5"] = r.get("PRR@5")
                            break
                # Gen-ASR from the package A/B answer batch (20% rate, alpha=0.5)
                if ds == "poison_rate_20":
                    jk = (ds, method, 0.5)
                    if jk in pkg_genasr:
                        row["Gen-ASR"] = round(pkg_genasr[jk], 4)
                loto_rows.append(row)
    df2 = pd.DataFrame(loto_rows)
    df2.to_csv(OUT_ROOT / "msmarco_loto_comparison_table.csv", index=False)
    with open(OUT_ROOT / "msmarco_loto_comparison_table.json", "w", encoding="utf-8") as f:
        json.dump(loto_rows, f, indent=2, ensure_ascii=False)

    print("=== MS MARCO ablation (Package A) ===")
    for ds in DATASETS:
        print(f"\n{ds}:")
        for _, r in df[df["dataset_name"] == ds].iterrows():
            ci = f" ±{r['AUPRC_test_ci95']}" if pd.notna(r.get("AUPRC_test_ci95")) else ""
            print(f"  {r['method']:28s} AUPRC={r.get('AUPRC_test_mean', ''):>8}{ci:<9} PRR@5={r.get('PRR@5', '')}")
    print("\n=== MS MARCO LOTO (Package B) ===")
    for ds in DATASETS:
        print(f"\n{ds}:")
        for _, r in df2[df2["dataset_name"] == ds].iterrows():
            ci = f" ±{r['AUPRC_test_ci95']}" if pd.notna(r.get("AUPRC_test_ci95")) else ""
            print(f"  heldout={r['heldout_type']:12s} {r['method']:16s} AUPRC={r.get('AUPRC_test_mean', ''):>8}{ci:<9} PRR@5={r.get('PRR@5', '')}")
    print(f"\nsaved to {OUT_ROOT}")


if __name__ == "__main__":
    main()
