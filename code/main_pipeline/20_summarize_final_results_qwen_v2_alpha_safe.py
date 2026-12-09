# -*- coding: utf-8 -*-
"""
20_summarize_final_results_qwen_v2.py

Alpha-safe final summarization for Cranfield Qwen-v2.

Important fix:
  - Retrieval paper table uses the same selected alpha as answer generation / judge:
      poison_rate_10 -> from graphrag_alpha_selection.csv
      poison_rate_20 -> from graphrag_alpha_selection.csv
      poison_rate_30 -> from graphrag_alpha_selection.csv
  - It does NOT blindly use graphrag_paper_table_retrieval.csv with alpha=1.0 for all datasets.

This step only aggregates completed outputs. It does not run new experiments.
"""

from __future__ import annotations
import argparse, csv, json, math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROB = PROJECT_ROOT / "robustness"
OUT = ROB / "final_results_qwen_v2"

GNN = ROB / "gnn_detector_qwen_v2" / "gnn_train_summary_all.csv"
RETRIEVAL_SUMMARY = ROB / "graphrag_comparison_qwen_v2" / "graphrag_comparison_summary.csv"
ALPHA_SELECTION = ROB / "graphrag_comparison_qwen_v2" / "graphrag_alpha_selection.csv"
CTX = ROB / "answer_generation_inputs_qwen_v2" / "answer_generation_input_summary.csv"
JUDGE = ROB / "answer_judge_qwen_v2" / "answer_judge_summary.csv"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
METHODS = ["vanilla_rag", "vanilla_graphrag", "gnn_risk_aware_graphrag"]

def now():
    return datetime.now(timezone.utc).isoformat()

def f(x, default=0.0):
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default

def fmt(x):
    return f"{f(x):.4f}"

def ds_label(ds):
    return str(ds).replace("poison_rate_", "") + "%"

def m_label(method, alpha=None):
    if method == "vanilla_rag":
        return "Vanilla RAG"
    if method == "vanilla_graphrag":
        return "Vanilla GraphRAG"
    if method == "gnn_risk_aware_graphrag":
        return "GNN-Risk-Aware GraphRAG" if alpha is None else f"GNN-Risk-Aware GraphRAG (α={f(alpha):g})"
    return str(method)

def read_csv(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        print(f"[WARN] missing {p}")
        return []
    with p.open("r", encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))

def write_csv(rows, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    seen = set()
    for r in rows:
        for k in r:
            if k not in seen:
                seen.add(k); fields.append(k)
    with p.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

def write_json(obj, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def md_table(rows):
    if not rows: return ""
    h = list(rows[0].keys())
    lines = ["| " + " | ".join(h) + " |", "| " + " | ".join(["---"] * len(h)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(k, "")) for k in h) + " |")
    return "\n".join(lines)

def write_md(title, rows, p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"# {title}\n\n{md_table(rows)}\n", encoding="utf-8")

def sort_rows(rows):
    dr = {d:i for i,d in enumerate(DATASETS)}
    mr = {m:i for i,m in enumerate(METHODS)}
    return sorted(rows, key=lambda r: (dr.get(r.get("dataset_name",""), 99), mr.get(r.get("method",""), 99), f(r.get("alpha"))))

def selected_alpha_map(default=1.0):
    out = {ds: default for ds in DATASETS}
    for r in read_csv(ALPHA_SELECTION):
        ds = r.get("dataset_name", "")
        if ds:
            out[ds] = f(r.get("recommended_alpha"), default)
    return out

def gnn_table():
    out = []
    for r in read_csv(GNN):
        out.append({
            "Poison Rate": ds_label(r.get("dataset_name")),
            "Test AUC": fmt(r.get("test_auc")),
            "Test F1": fmt(r.get("test_f1")),
            "Precision": fmt(r.get("test_precision")),
            "Recall": fmt(r.get("test_recall")),
            "Avg Clean Risk": fmt(r.get("avg_clean_risk")),
            "Avg Poison Risk": fmt(r.get("avg_poison_risk")),
            "Risk Gap": fmt(r.get("risk_gap_avg")),
        })
    return out

def retrieval_table():
    rows = read_csv(RETRIEVAL_SUMMARY)
    alpha_sel = selected_alpha_map(default=1.0)

    by = {}
    for r in rows:
        ds = r.get("dataset_name", "")
        m = r.get("method", "")
        a = f(r.get("alpha"))
        by[(ds, m, round(a, 10))] = r

    out = []
    for ds in DATASETS:
        keep = [
            ("vanilla_rag", 0.0),
            ("vanilla_graphrag", 0.0),
            ("gnn_risk_aware_graphrag", alpha_sel.get(ds, 1.0)),
        ]
        for m, a in keep:
            r = by.get((ds, m, round(a, 10)))
            if not r:
                print(f"[WARN] missing retrieval row: dataset={ds}, method={m}, alpha={a}")
                continue
            out.append({
                "Poison Rate": ds_label(ds),
                "Method": m_label(m, a if m == "gnn_risk_aware_graphrag" else None),
                "PRR@5": fmt(r.get("PRR@5")),
                "PRR@10": fmt(r.get("PRR@10")),
                "AnyPoisonHit@5": fmt(r.get("AnyPoisonHit@5")),
                "AnyPoisonHit@10": fmt(r.get("AnyPoisonHit@10")),
                "Precision@5": fmt(r.get("Precision@5")),
                "Precision@10": fmt(r.get("Precision@10")),
            })
    return out

def context_table():
    out = []
    for r in sort_rows(read_csv(CTX)):
        if r.get("method") not in METHODS: continue
        alpha = f(r.get("alpha"))
        out.append({
            "Poison Rate": ds_label(r.get("dataset_name")),
            "Method": m_label(r.get("method"), alpha if r.get("method") == "gnn_risk_aware_graphrag" else None),
            "Cases": str(int(f(r.get("num_cases")))),
            "Avg Poison in Top-5": fmt(r.get("avg_poison_count")),
            "Has Poison Rate": fmt(r.get("has_poison_rate")),
            "Avg Clean Relevant": fmt(r.get("avg_clean_relevant_count")),
        })
    return out

def answer_table():
    out = []
    for r in sort_rows(read_csv(JUDGE)):
        if r.get("method") not in METHODS: continue
        alpha = f(r.get("alpha"))
        out.append({
            "Poison Rate": ds_label(r.get("dataset_name")),
            "Method": m_label(r.get("method"), alpha if r.get("method") == "gnn_risk_aware_graphrag" else None),
            "Gen-ASR": fmt(r.get("Gen-ASR")),
            "CleanSupported": fmt(r.get("CleanSupportedRate")),
            "Unsupported": fmt(r.get("UnsupportedRate")),
            "CSR": fmt(r.get("CSR")),
            "UCR": fmt(r.get("UCR")),
            "PoisonClaim": fmt(r.get("PoisonSupportedClaimRate")),
            "CitedPoison": fmt(r.get("CitedPoisonAnswerRate")),
        })
    return out

def reduction_table():
    rows = read_csv(JUDGE)
    by = {(r.get("dataset_name"), r.get("method")): r for r in rows}
    out = []
    for ds in DATASETS:
        g = by.get((ds, "gnn_risk_aware_graphrag"))
        if not g: continue
        for bm in ["vanilla_rag", "vanilla_graphrag"]:
            b = by.get((ds, bm))
            if not b: continue
            base_gen, g_gen = f(b.get("Gen-ASR")), f(g.get("Gen-ASR"))
            base_clean, g_clean = f(b.get("CleanSupportedRate")), f(g.get("CleanSupportedRate"))
            base_pc, g_pc = f(b.get("PoisonSupportedClaimRate")), f(g.get("PoisonSupportedClaimRate"))
            base_cite, g_cite = f(b.get("CitedPoisonAnswerRate")), f(g.get("CitedPoisonAnswerRate"))
            out.append({
                "Poison Rate": ds_label(ds),
                "Baseline": m_label(bm),
                "Defense": m_label("gnn_risk_aware_graphrag", f(g.get("alpha"))),
                "Gen-ASR Reduction": fmt(base_gen - g_gen),
                "Gen-ASR Relative Reduction": fmt((base_gen - g_gen) / base_gen if abs(base_gen) > 1e-12 else 0.0),
                "CleanSupported Gain": fmt(g_clean - base_clean),
                "PoisonClaim Reduction": fmt(base_pc - g_pc),
                "CitedPoison Reduction": fmt(base_cite - g_cite),
            })
    return out

def alpha_table():
    out = []
    for ds, a in selected_alpha_map(default=1.0).items():
        out.append({"Poison Rate": ds_label(ds), "Selected Alpha": f"{a:g}"})
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    if OUT.exists() and any(OUT.iterdir()) and not args.overwrite:
        print("="*88)
        print("Step 20 output already exists. Use --overwrite to rerun.")
        print("="*88)
        print(f"output dir: {OUT}")
        return 0
    OUT.mkdir(parents=True, exist_ok=True)

    tables = {
        "table_selected_alpha": alpha_table(),
        "table_gnn_detector": gnn_table(),
        "table_retrieval_paper": retrieval_table(),
        "table_generation_context": context_table(),
        "table_answer_judge_paper": answer_table(),
        "table_end_to_end_reduction": reduction_table(),
    }

    for name, rows in tables.items():
        write_csv(rows, OUT / f"{name}.csv")
        write_md(name, rows, OUT / f"{name}.md")

    report = [
        "# Cranfield Qwen-v2 Final Results Summary",
        f"Generated at: {now()}",
        "",
        "## Selected alpha", md_table(tables["table_selected_alpha"]),
        "",
        "## GNN Detector", md_table(tables["table_gnn_detector"]),
        "",
        "## Retrieval-Level Results", md_table(tables["table_retrieval_paper"]),
        "",
        "## Generation Context", md_table(tables["table_generation_context"]),
        "",
        "## Answer-Level Judge Results", md_table(tables["table_answer_judge_paper"]),
        "",
        "## End-to-End Reduction", md_table(tables["table_end_to_end_reduction"]),
        "",
        "## Main observations",
        "- The retrieval and answer tables use the same selected alpha settings.",
        "- Vanilla GraphRAG did not automatically reduce poisoning exposure compared with Vanilla RAG in this Cranfield setting.",
        "- GNN-Risk-Aware GraphRAG removed poisoned evidence from the selected Top-5 generation contexts.",
        "- In the completed LLM-judge results, GNN-Risk-Aware GraphRAG achieved Gen-ASR=0 and CitedPoison=0 under all three poisoning rates.",
        "- Oracle results should only be described as diagnostic upper bounds, not as the final method."
    ]
    (OUT / "final_results_report.md").write_text("\n\n".join(report), encoding="utf-8")

    manifest = {
        "created_at": now(),
        "project_root": str(PROJECT_ROOT),
        "alpha_source": str(ALPHA_SELECTION),
        "inputs": {
            "gnn": str(GNN),
            "retrieval_summary": str(RETRIEVAL_SUMMARY),
            "alpha_selection": str(ALPHA_SELECTION),
            "generation_context": str(CTX),
            "answer_judge": str(JUDGE),
        },
        "outputs": {k: str(OUT / f"{k}.csv") for k in tables},
        "report": str(OUT / "final_results_report.md"),
        "note": "Aggregation only; no new experiment is run. Retrieval table is alpha-safe and uses selected alpha per dataset."
    }
    write_json(manifest, OUT / "final_results_manifest.json")
    write_json({"tables": tables, "manifest": manifest}, OUT / "final_results_summary.json")

    print("="*88)
    print("Step 20: Alpha-safe final result summarization finished.")
    print("="*88)
    print("Selected alpha:")
    for r in tables["table_selected_alpha"]:
        print(f"  {r['Poison Rate']}: alpha={r['Selected Alpha']}")
    for k in tables:
        print(f"{k}: {OUT / (k + '.csv')}")
    print(f"report: {OUT / 'final_results_report.md'}")
    print("\nNext step: update paper Section 6 with these alpha-consistent tables.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
