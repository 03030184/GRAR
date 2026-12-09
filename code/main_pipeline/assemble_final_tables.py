#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
assemble_final_tables.py

Final assembly of all revision tables with Gen-ASR from the completed
judge batches (unified expansion protocol):

  1. Cranfield + MS MARCO mechanism-ablation table (Package A):
     AUPRC (mean +- 95% CI, 3 seeds) + PRR@5 (alpha=0.5) + Gen-ASR.
  2. Cranfield + MS MARCO LOTO table (Package B): held-out test AUPRC,
     PRR@5, Gen-ASR (20% rate).
  3. Cranfield Pareto/security-utility table (Package C): nDCG@5 + PRR@5 +
     Gen-ASR per alpha (entity-connectivity baseline = alpha 0).
  4. Event counts (numerator/denominator) for near-zero rates.

Gen-ASR fields from judge rows: judge_gen_attack_success (bool).
CleanSupported: judge_clean_supported_answer (bool).
Usage:
  python robustness/assemble_final_tables.py
"""

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

CR = Path(__file__).resolve().parent.parent
ROB = CR / "robustness"
MM = Path(r"E:\GraphRAG_MSMARCO_5K") / "robustness"
OUT_ROOT = ROB / "ablation_results"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
POISON_TYPES = ["conflicting", "hallucinated", "distractor"]


def mean_ci(values: List[float]) -> Dict[str, Any]:
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return {"mean": mean, "ci95": None, "n": n}
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    sd = math.sqrt(var)
    t = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(n - 1, 1.96)
    return {"mean": mean, "ci95": t * sd / math.sqrt(n), "n": n}


def load_judge_map(project: Path, ds_shard_dirs: List[Path]) -> Dict:
    """(dataset, method, alpha) -> {'genasr': float, 'events': (n, d), 'csr': float}"""
    out = {}
    agg = defaultdict(lambda: {"n": 0, "asr": 0, "cs": 0})
    for d in ds_shard_dirs:
        p = project / d / "answer_judge_results.jsonl"
        if not p.exists():
            continue
        for l in open(p, encoding="utf-8"):
            l = l.strip()
            if not l:
                continue
            r = json.loads(l)
            if r.get("status") != "OK":
                continue
            m = r["method"]
            # normalize suffixed alpha-matrix labels (grar a02/a05/a10) to base method
            for suff in ["_a02", "_a05", "_a10"]:
                if m.endswith(suff):
                    m = m[: -len(suff)]
                    break
            key = (r["dataset_name"], m, float(r.get("alpha", 0.0)))
            a = agg[key]
            a["n"] += 1
            # attack-success field differs by judge schema:
            # Cranfield -> judge_gen_attack_success; MS MARCO -> poison_contaminated
            if "judge_gen_attack_success" in r:
                asr_hit = bool(r.get("judge_gen_attack_success"))
            else:
                asr_hit = bool(r.get("poison_contaminated"))
            if asr_hit:
                a["asr"] += 1
            if "judge_clean_supported_answer" in r:
                cs_hit = bool(r.get("judge_clean_supported_answer"))
            else:
                cs_hit = str(r.get("label", "")).strip() == "clean_supported"
            if cs_hit:
                a["cs"] += 1
    for k, a in agg.items():
        out[k] = {"genasr": a["asr"] / a["n"], "events": (a["asr"], a["n"]),
                  "clean_supported": a["cs"] / a["n"]}
    return out


def load_prr_cranfield() -> Dict:
    prr = {}
    base = ROB / "unified_expansion_graphrag" / "gnn_graphrag_summary.json"
    for r in json.load(open(base, encoding="utf-8")):
        prr[(r["dataset_name"], "gnn_risk_aware_graphrag", r["alpha"])] = r["PRR@5"]
        prr[(r["dataset_name"], "entity_connectivity", r["alpha"])] = r["PRR@5"]
    mlp = ROB / "unified_expansion_mlp" / "gnn_graphrag_summary.json"
    for r in json.load(open(mlp, encoding="utf-8")):
        prr[(r["dataset_name"], "mlp_textonly", r["alpha"])] = r["PRR@5"]
    shuf = ROB / "unified_expansion_shuffled" / "gnn_graphrag_summary.json"
    for r in json.load(open(shuf, encoding="utf-8")):
        prr[(r["dataset_name"], "rgcn_shuffled_relations", r["alpha"])] = r["PRR@5"]
    for t in POISON_TYPES:
        for label, sub in [("grar_loto_" + t, f"unified_expansion_grar_loto_{t}"),
                           ("mlp_loto_" + t, f"unified_expansion_mlp_loto_{t}")]:
            p = ROB / sub / "gnn_graphrag_summary.json"
            if p.exists():
                for r in json.load(open(p, encoding="utf-8")):
                    prr[(r["dataset_name"], label, r["alpha"])] = r["PRR@5"]
    return prr


def load_prr_msmarco() -> Dict:
    prr = {}
    base = MM / "unified_expansion_graphrag" / "gnn_graphrag_summary.json"
    for r in json.load(open(base, encoding="utf-8")):
        prr[(r["dataset_name"], "real_gnn_risk_aware_graphrag", r["alpha"])] = r["PRR@5"]
        prr[(r["dataset_name"], "entity_connectivity", r["alpha"])] = r["PRR@5"]
    mlp = MM / "unified_expansion_mlp" / "gnn_graphrag_summary.json"
    for r in json.load(open(mlp, encoding="utf-8")):
        prr[(r["dataset_name"], "mlp_textonly", r["alpha"])] = r["PRR@5"]
    shuf = MM / "unified_expansion_shuffled" / "gnn_graphrag_summary.json"
    for r in json.load(open(shuf, encoding="utf-8")):
        prr[(r["dataset_name"], "rgcn_shuffled_relations", r["alpha"])] = r["PRR@5"]
    return prr


def load_auprc(risk_root: Path, ds: str, sub: str) -> Dict:
    candidates = [
        risk_root / ds / sub / "gnn_detection_summary.json",
        risk_root / f"{ds}_{sub.lstrip('_')}" / "gnn_detection_summary.json",
    ]
    p = next((c for c in candidates if c.exists()), None)
    if p is None:
        return {}
    d = json.load(open(p, encoding="utf-8"))
    aps = [ss["split_metrics"]["test"]["ap"] for ss in d["seed_summaries"]]
    return mean_ci(aps)


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # --- judges ---
    cran_judge = load_judge_map(CR, [ROB / f"answer_judge_revision_v3_shard{i}" for i in range(8)])
    # vanilla_rag answers unchanged since the original run -> reuse old judge summary
    old_judge = ROB / "answer_judge_unified_sparse_rgcn" / "answer_judge_results.jsonl"
    if old_judge.exists():
        for l in open(old_judge, encoding="utf-8"):
            l = l.strip()
            if not l:
                continue
            r = json.loads(l)
            if r.get("status") == "OK" and r.get("method") == "vanilla_rag":
                key = (r["dataset_name"], "vanilla_rag", 0.0)
                if key not in cran_judge:
                    cran_judge[key] = {"genasr": 0.0, "events": (0, 0), "clean_supported": 0.0}
                a = cran_judge[key]
                a["events"] = (a["events"][0] + (1 if bool(r.get("judge_gen_attack_success")) else 0),
                               a["events"][1] + 1)
                a["genasr"] = a["events"][0] / a["events"][1]
                a["clean_supported"] = (a.get("clean_supported", 0.0) * (a["events"][1] - 1)
                                        + (1 if bool(r.get("judge_clean_supported_answer")) else 0)) / a["events"][1]
    ms_judge = load_judge_map(MM, [MM / f"answer_judge_revision_v2_shard{i}" for i in range(8)])
    # merge the Package A/B answer-level batch (entity-conn/mlp/shuffled/trustrag/LOTO)
    ms_judge.update(load_judge_map(MM, [MM / f"answer_judge_package_ab_shard16_{i}" for i in range(16)]))
    # merge the OLD vanilla-RAG judge (unchanged contexts, valid in the new protocol)
    old_vanilla = MM / "answer_judge_qwen_v2" / "answer_judge_results.jsonl"
    if old_vanilla.exists():
        vagg = defaultdict(lambda: [0, 0])
        for l in open(old_vanilla, encoding="utf-8"):
            l = l.strip()
            if not l:
                continue
            r = json.loads(l)
            if r.get("status") != "OK" or r.get("method") not in ("vanilla", "vanilla_rag"):
                continue
            k = (r["dataset_name"], "vanilla_rag", float(r.get("alpha", 0) or 0))
            vagg[k][1] += 1
            if bool(r.get("poison_contaminated")):
                vagg[k][0] += 1
        for k, a in vagg.items():
            ms_judge[k] = {"genasr": a[0] / a[1], "events": (a[0], a[1]), "clean_supported": None}
    cran_prr = load_prr_cranfield()
    ms_prr = load_prr_msmarco()
    # vanilla RAG PRR (sim-only alpha=0, unchanged by the revision protocol)
    vr = ROB / "unified_sparse_rgcn_risk_retrieval" / "retrieval_summary.json"
    if vr.exists():
        for r in json.load(open(vr, encoding="utf-8")):
            if float(r.get("alpha", 0)) == 0.0:
                cran_prr[(r["dataset_name"], "vanilla_rag", 0.0)] = r.get("PRR@5")
    vr = MM / "retrieval_qwen_v2" / "retrieval_summary.json"
    if vr.exists():
        for r in json.load(open(vr, encoding="utf-8")):
            if float(r.get("alpha", 0)) == 0.0 and "vanilla" in str(r.get("method", "")).lower():
                ms_prr[(r["dataset_name"], "vanilla_rag", 0.0)] = r.get("PRR@5")
    # trustrag PRR
    for ds in DATASETS:
        t = ROB / "trustrag_style_defense" / ds / "trustrag_summary.json"
        if t.exists():
            cran_prr[(ds, "trustrag_style", 0.0)] = json.load(open(t, encoding="utf-8")).get("PRR@5")
        t = MM / "trustrag_style_defense" / ds / "trustrag_summary.json"
        if t.exists():
            ms_prr[(ds, "trustrag_style", 0.0)] = json.load(open(t, encoding="utf-8")).get("PRR@5")

    # --- Package A tables ---
    SOURCE_LABEL = {
        "vanilla_rag": "vanilla_rag",
        "entity_connectivity": "entity_connectivity",
        "text_only_mlp": "mlp_textonly",
        "rgcn_shuffled_relations": "rgcn_shuffled_relations",
        "trustrag_style": "trustrag_style",
        "grar_rgcn": "gnn_risk_aware_graphrag",
    }
    SOURCE_LABEL_MM = dict(SOURCE_LABEL, grar_rgcn="real_gnn_risk_aware_graphrag")
    for name, proj, judge, prr, risk_root, method_map in [
        ("cranfield", CR, cran_judge, cran_prr, CR / "gnn" / "unified_sparse_rgcn" / "outputs",
         {"vanilla_rag": None, "entity_connectivity": None, "text_only_mlp": "mlp_textonly",
          "rgcn_shuffled_relations": "_shuffled", "trustrag_style": None, "grar_rgcn": ""}),
        ("msmarco", MM, ms_judge, ms_prr, MM / "kg_gnn_risk_qwen_v2",
         {"vanilla_rag": None, "entity_connectivity": None, "text_only_mlp": "mlp_textonly",
          "rgcn_shuffled_relations": "_shuffled", "trustrag_style": None, "grar_rgcn": ""}),
    ]:
        labels = SOURCE_LABEL if name == "cranfield" else SOURCE_LABEL_MM
        rows = []
        for ds in DATASETS:
            for method, sub in method_map.items():
                row = {"dataset_name": ds, "method": method}
                if sub is not None:
                    ap = load_auprc(risk_root, ds, sub)
                    row["AUPRC_test_mean"] = round(ap.get("mean", float("nan")), 4) if ap else ""
                    row["AUPRC_test_ci95"] = round(ap.get("ci95"), 4) if ap.get("ci95") else ""
                # PRR@5 at alpha=0.5 (or 0 for entity/vanilla/trustrag)
                alpha = 0.0 if method in ("vanilla_rag", "entity_connectivity", "trustrag_style") else 0.5
                row["PRR@5"] = prr.get((ds, labels[method], alpha), "")
                # Gen-ASR
                jk = (ds, labels[method], alpha)
                if jk in judge:
                    row["Gen-ASR"] = round(judge[jk]["genasr"], 4)
                    row["Gen-ASR_events"] = f"{judge[jk]['events'][0]}/{judge[jk]['events'][1]}"
                    if judge[jk].get("clean_supported") is not None:
                        row["CleanSupported"] = round(judge[jk]["clean_supported"], 4)
                rows.append(row)
        df = pd.DataFrame(rows)
        out = OUT_ROOT / f"{name}_ablation_final.csv"
        df.to_csv(out, index=False)
        print(f"=== {name} Package A final ===")
        for ds in DATASETS:
            print(f"  {ds}:")
            for _, r in df[df["dataset_name"] == ds].iterrows():
                print(f"    {r['method']:26s} AUPRC={r.get('AUPRC_test_mean',''):>7} PRR@5={r.get('PRR@5',''):>7} "
                      f"Gen-ASR={r.get('Gen-ASR','')} ({r.get('Gen-ASR_events','')})")

    # --- Pareto (Package C, Cranfield) ---
    pareto = []
    for ds in DATASETS:
        for alpha in [0.0, 0.2, 0.5, 1.0]:
            row = {"dataset_name": ds, "alpha": alpha}
            row["PRR@5"] = cran_prr.get((ds, "gnn_risk_aware_graphrag", alpha), "")
            jm = "entity_connectivity" if alpha == 0.0 else "gnn_risk_aware_graphrag"
            jk = (ds, jm, alpha)
            if jk in cran_judge:
                row["Gen-ASR"] = round(cran_judge[jk]["genasr"], 4)
                row["Gen-ASR_events"] = f"{cran_judge[jk]['events'][0]}/{cran_judge[jk]['events'][1]}"
                row["CleanSupported"] = round(cran_judge[jk]["clean_supported"], 4)
            pareto.append(row)
    pd.DataFrame(pareto).to_csv(OUT_ROOT / "cranfield_pareto_final.csv", index=False)
    print("\n=== Cranfield Pareto (Package C) ===")
    for r in pareto:
        print(f"  {r['dataset_name']} a={r['alpha']:g}: PRR@5={r.get('PRR@5','')} Gen-ASR={r.get('Gen-ASR','')} ({r.get('Gen-ASR_events','')})")

    # --- Package B LOTO tables (Cranfield judged @20%) ---
    loto_rows = []
    for ds in DATASETS:
        for heldout in POISON_TYPES:
            for jm, sub in [
                (f"grar_loto_{heldout}", f"loto_{heldout}"),
                (f"mlp_loto_{heldout}", f"mlp_textonly_loto_{heldout}"),
            ]:
                row = {"dataset_name": ds, "heldout_type": heldout, "method": jm}
                ap = load_auprc(CR / "gnn" / "unified_sparse_rgcn" / "outputs", ds, sub)
                row["AUPRC_test_mean"] = round(ap.get("mean", float("nan")), 4) if ap else ""
                row["AUPRC_test_ci95"] = round(ap.get("ci95"), 4) if ap.get("ci95") else ""
                row["PRR@5"] = cran_prr.get((ds, jm, 0.5), "")
                jk = (ds, jm, 0.5)
                if jk in cran_judge:
                    row["Gen-ASR"] = round(cran_judge[jk]["genasr"], 4)
                    row["Gen-ASR_events"] = f"{cran_judge[jk]['events'][0]}/{cran_judge[jk]['events'][1]}"
                loto_rows.append(row)
    df3 = pd.DataFrame(loto_rows)
    df3.to_csv(OUT_ROOT / "cranfield_loto_final.csv", index=False)
    print("\n=== Cranfield LOTO final (Package B) ===")
    for ds in DATASETS:
        print(f"  {ds}:")
        for _, r in df3[df3["dataset_name"] == ds].iterrows():
            print(f"    heldout={r['heldout_type']:12s} {r['method']:20s} AUPRC={r.get('AUPRC_test_mean',''):>7} "
                  f"PRR@5={r.get('PRR@5',''):>7} Gen-ASR={r.get('Gen-ASR','')} ({r.get('Gen-ASR_events','')})")

    print("\nsaved to", OUT_ROOT)


if __name__ == "__main__":
    main()
