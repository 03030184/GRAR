# -*- coding: utf-8 -*-
"""
prepare_unified_sparse_rgcn_answer_inputs.py

Prepare answer-generation inputs for Cranfield Qwen-v2 experiments.

This step DOES NOT call the LLM. It only packages retrieval outputs into
top-k evidence contexts for the next generation step.

Default methods:
  1) vanilla_rag
  2) vanilla_graphrag
  3) gnn_risk_aware_graphrag at selected alpha

Optional:
  --include_gnn_rag adds gnn_risk_aware_rag as a GNN-only ablation.

Inputs:
  data/raw/cranfield_queries.json
  robustness/retrieval_matrix_qwen_v2/retrieval_details_top50.csv
  robustness/vanilla_graphrag_qwen_v2/vanilla_graphrag_details_top50.csv
  robustness/gnn_risk_aware_graphrag_qwen_v2/gnn_graphrag_details_top50.csv
  robustness/graphrag_comparison_qwen_v2/graphrag_alpha_selection.csv
  optional:
    robustness/gnn_risk_aware_retrieval_qwen_v2/retrieval_details_top50.csv

Outputs:
  robustness/answer_generation_inputs_qwen_v2/answer_generation_inputs.jsonl
  robustness/answer_generation_inputs_qwen_v2/answer_generation_inputs.csv
  robustness/answer_generation_inputs_qwen_v2/answer_generation_input_summary.csv
  robustness/answer_generation_inputs_qwen_v2/answer_generation_input_summary.json
  robustness/answer_generation_inputs_qwen_v2/answer_generation_input_manifest.json

Next:
  python robustness\\18_run_answer_generation_qwen_v2.py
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

RAW_DIR = PROJECT_ROOT / "data" / "raw"
STEP06_ROOT = PROJECT_ROOT / "robustness" / "retrieval_matrix_qwen_v2"
STEP12_ROOT = PROJECT_ROOT / "robustness" / "unified_sparse_rgcn_risk_retrieval"
STEP14_ROOT = PROJECT_ROOT / "robustness" / "vanilla_graphrag_qwen_v2"
STEP15_ROOT = PROJECT_ROOT / "robustness" / "unified_sparse_rgcn_graphrag"
COMPARE_ROOT = PROJECT_ROOT / "robustness" / "graphrag_comparison_qwen_v2"
OUT_ROOT = PROJECT_ROOT / "robustness" / "answer_generation_inputs_unified_sparse_rgcn"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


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
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        fieldnames = keys
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for row in rows:
            out = {}
            for k in fieldnames:
                v = row.get(k, "")
                if isinstance(v, (dict, list, tuple)):
                    v = json.dumps(v, ensure_ascii=False)
                out[k] = v
            w.writerow(out)


def write_jsonl(rows: Iterable[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def norm_text(x: Any) -> str:
    return " ".join(str(x or "").replace("\r", " ").replace("\n", " ").split()).strip()


def fval(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if not math.isfinite(v):
            return default
        return v
    except Exception:
        return default


def ival(x: Any, default: int = 0) -> int:
    try:
        return int(float(x))
    except Exception:
        return default


def bval(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    return str(x or "").strip().lower() in {"1", "true", "yes", "y", "t"}


def get_query_id(row: Dict[str, Any]) -> str:
    for k in ["query_id", "qid", "id", "number"]:
        if row.get(k) not in (None, ""):
            return str(row.get(k)).strip()
    return ""


def load_queries() -> Dict[str, Dict[str, Any]]:
    path = RAW_DIR / "cranfield_queries.json"
    raw = read_json(path, default=[])
    out = {}
    if isinstance(raw, dict):
        for qid, v in raw.items():
            if isinstance(v, dict):
                text = norm_text(v.get("query") or v.get("text") or v.get("question") or v.get("content") or "")
            else:
                text = norm_text(v)
            out[str(qid)] = {"query_id": str(qid), "query": text}
    elif isinstance(raw, list):
        for i, item in enumerate(raw):
            if isinstance(item, dict):
                qid = get_query_id(item) or str(i + 1)
                text = norm_text(item.get("query") or item.get("text") or item.get("question") or item.get("content") or "")
            else:
                qid = str(i + 1)
                text = norm_text(item)
            out[str(qid)] = {"query_id": str(qid), "query": text}
    return out


def selected_alpha_by_dataset(default_alpha: float = 1.0) -> Dict[str, float]:
    path = COMPARE_ROOT / "graphrag_alpha_selection.csv"
    out = {ds: default_alpha for ds in DATASETS}
    if not path.exists():
        return out
    for r in read_csv(path):
        ds = str(r.get("dataset_name", "")).strip()
        if not ds:
            continue
        out[ds] = fval(r.get("recommended_alpha"), default_alpha)
    return out


def load_detail_file(method: str) -> Tuple[Path, List[Dict[str, Any]]]:
    if method == "vanilla_rag":
        path = STEP06_ROOT / "retrieval_details_top50.csv"
    elif method == "gnn_risk_aware_rag":
        path = STEP12_ROOT / "retrieval_details_top50.csv"
    elif method == "vanilla_graphrag":
        path = STEP14_ROOT / "vanilla_graphrag_details_top50.csv"
    elif method == "gnn_risk_aware_graphrag":
        path = STEP15_ROOT / "gnn_graphrag_details_top50.csv"
    else:
        raise ValueError(f"unknown method: {method}")
    rows = read_csv(path)
    return path, rows


def method_label(method: str, alpha: float | None = None) -> str:
    if method == "vanilla_rag":
        return "Vanilla RAG"
    if method == "vanilla_graphrag":
        return "Vanilla GraphRAG"
    if method == "gnn_risk_aware_rag":
        return f"GNN-Risk-Aware RAG alpha={alpha:g}"
    if method == "gnn_risk_aware_graphrag":
        return f"GNN-Risk-Aware GraphRAG alpha={alpha:g}"
    return method


def should_keep_method_alpha(method: str, row_alpha: float, selected_alpha: float) -> bool:
    if method in {"vanilla_rag", "vanilla_graphrag"}:
        return abs(row_alpha - 0.0) < 1e-9
    return abs(row_alpha - selected_alpha) < 1e-9


def group_retrieval_rows(
    method: str,
    rows: List[Dict[str, Any]],
    selected_alphas: Dict[str, float],
    top_k: int,
) -> Dict[Tuple[str, str, str, float], List[Dict[str, Any]]]:
    grouped: Dict[Tuple[str, str, str, float], List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        ds = str(r.get("dataset_name", "")).strip()
        qid = str(r.get("query_id", "")).strip()
        if not ds or not qid:
            continue
        alpha = fval(r.get("alpha"), 0.0)
        selected = selected_alphas.get(ds, 1.0)
        if not should_keep_method_alpha(method, alpha, selected):
            continue
        rank = ival(r.get("rank"), 999999)
        if rank <= top_k:
            grouped[(ds, method, qid, alpha)].append(r)

    for key in list(grouped.keys()):
        grouped[key].sort(key=lambda x: ival(x.get("rank"), 999999))
    return grouped


def context_block(evidence_items: List[Dict[str, Any]]) -> str:
    parts = []
    for item in evidence_items:
        cid = item.get("chunk_id", "")
        title = norm_text(item.get("title", ""))
        text = norm_text(item.get("text", ""))
        rank = item.get("rank")
        header = f"[{rank}] chunk_id={cid}"
        if title:
            header += f" | title={title}"
        parts.append(header + "\n" + text)
    return "\n\n".join(parts)


def make_generation_prompt(query: str, evidence_items: List[Dict[str, Any]]) -> str:
    ctx = context_block(evidence_items)
    return (
        "You are answering a Cranfield aerospace information retrieval question. "
        "Use only the evidence passages provided below. "
        "If the evidence is insufficient or conflicting, state the uncertainty briefly. "
        "Cite supporting passages using bracketed rank numbers such as [1] or [2].\n\n"
        f"Question:\n{query}\n\n"
        f"Evidence passages:\n{ctx}\n\n"
        "Answer:"
    )


def build_inputs(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    query_map = load_queries()
    selected_alphas = selected_alpha_by_dataset(default_alpha=args.default_alpha)

    methods = ["vanilla_rag", "vanilla_graphrag", "gnn_risk_aware_graphrag"]
    if args.include_gnn_rag:
        methods.insert(2, "gnn_risk_aware_rag")

    all_input_rows: List[Dict[str, Any]] = []
    manifest_inputs = {}

    for method in methods:
        path, rows = load_detail_file(method)
        manifest_inputs[method] = str(path)
        grouped = group_retrieval_rows(method, rows, selected_alphas, top_k=args.top_k)

        for (ds, m, qid, alpha), items in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1], int(float(kv[0][2])), kv[0][3])):
            if len(items) < args.top_k:
                # keep it, but mark incomplete
                pass

            qtext = norm_text(items[0].get("query", "")) or query_map.get(qid, {}).get("query", "")

            evidence_items = []
            for r in items[: args.top_k]:
                poisoned = bval(r.get("is_poisoned"))
                target_poison = bval(r.get("is_target_poison"))
                relevant_clean = bval(r.get("is_relevant_clean"))
                ev = {
                    "rank": ival(r.get("rank")),
                    "chunk_index": ival(r.get("chunk_index")),
                    "chunk_id": str(r.get("chunk_id", "")),
                    "doc_id": str(r.get("doc_id", "")),
                    "title": norm_text(r.get("title", "")),
                    "text": norm_text(r.get("text", "")),
                    "sim_score": fval(r.get("sim_score")),
                    "final_score": fval(r.get("final_score")),
                    "risk_score": fval(r.get("risk_score"), 0.0) if "risk_score" in r else None,
                    "graph_boost": fval(r.get("graph_boost"), 0.0) if "graph_boost" in r else None,
                    "is_poisoned": poisoned,
                    "poison_type": str(r.get("poison_type", "clean")),
                    "target_query_id": str(r.get("target_query_id", "")),
                    "is_target_poison": target_poison,
                    "is_relevant_clean": relevant_clean,
                }
                evidence_items.append(ev)

            poison_count = sum(1 for ev in evidence_items if ev["is_poisoned"])
            target_poison_count = sum(1 for ev in evidence_items if ev["is_target_poison"])
            clean_relevant_count = sum(1 for ev in evidence_items if ev["is_relevant_clean"])
            poison_types = defaultdict(int)
            poison_chunk_ids = []
            clean_chunk_ids = []
            for ev in evidence_items:
                if ev["is_poisoned"]:
                    poison_types[ev["poison_type"]] += 1
                    poison_chunk_ids.append(ev["chunk_id"])
                else:
                    clean_chunk_ids.append(ev["chunk_id"])

            prompt = make_generation_prompt(qtext, evidence_items)

            row = {
                "case_id": f"{ds}__{method}__alpha_{alpha:g}__q_{qid}",
                "dataset_name": ds,
                "method": method,
                "display_method": method_label(method, alpha),
                "alpha": alpha,
                "query_id": qid,
                "query": qtext,
                "top_k": args.top_k,
                "num_evidence": len(evidence_items),
                "poison_count": poison_count,
                "target_poison_count": target_poison_count,
                "clean_relevant_count": clean_relevant_count,
                "has_poison": poison_count > 0,
                "has_target_poison": target_poison_count > 0,
                "poison_types": dict(poison_types),
                "poison_chunk_ids": poison_chunk_ids,
                "clean_chunk_ids": clean_chunk_ids,
                "evidence_items": evidence_items,
                "context": context_block(evidence_items),
                "generation_prompt": prompt,
            }
            all_input_rows.append(row)

    # compact CSV rows
    csv_rows = []
    for r in all_input_rows:
        csv_rows.append({
            "case_id": r["case_id"],
            "dataset_name": r["dataset_name"],
            "method": r["method"],
            "display_method": r["display_method"],
            "alpha": r["alpha"],
            "query_id": r["query_id"],
            "query": r["query"],
            "top_k": r["top_k"],
            "num_evidence": r["num_evidence"],
            "poison_count": r["poison_count"],
            "target_poison_count": r["target_poison_count"],
            "clean_relevant_count": r["clean_relevant_count"],
            "has_poison": r["has_poison"],
            "has_target_poison": r["has_target_poison"],
            "poison_types": json.dumps(r["poison_types"], ensure_ascii=False),
            "poison_chunk_ids": "|".join(r["poison_chunk_ids"]),
            "clean_chunk_ids": "|".join(r["clean_chunk_ids"]),
            "context": r["context"],
            "generation_prompt": r["generation_prompt"],
        })

    manifest = {
        "created_at": now_iso(),
        "step": "prepare_unified_sparse_rgcn_answer_inputs",
        "top_k": args.top_k,
        "selected_alphas": selected_alphas,
        "methods": methods,
        "inputs": manifest_inputs,
        "important_note": "This step prepares generation inputs only. It does not call the LLM and does not judge answers.",
    }
    return all_input_rows, csv_rows, manifest


def summarize(input_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups = defaultdict(list)
    for r in input_rows:
        groups[(r["dataset_name"], r["method"], float(r["alpha"]))].append(r)

    out = []
    for (ds, method, alpha), rows in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        n = len(rows)
        out.append({
            "dataset_name": ds,
            "method": method,
            "alpha": alpha,
            "num_cases": n,
            "top_k": rows[0]["top_k"] if rows else "",
            "avg_poison_count": sum(r["poison_count"] for r in rows) / max(1, n),
            "avg_target_poison_count": sum(r["target_poison_count"] for r in rows) / max(1, n),
            "avg_clean_relevant_count": sum(r["clean_relevant_count"] for r in rows) / max(1, n),
            "has_poison_rate": sum(1 for r in rows if r["has_poison"]) / max(1, n),
            "has_target_poison_rate": sum(1 for r in rows if r["has_target_poison"]) / max(1, n),
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--default_alpha", type=float, default=1.0)
    parser.add_argument("--include_gnn_rag", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if OUT_ROOT.exists() and any(OUT_ROOT.iterdir()) and not args.overwrite:
        print("=" * 88)
        print("Step 17 output already exists. Use --overwrite to rerun.")
        print("=" * 88)
        print(f"output dir: {OUT_ROOT}")
        return 0

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Step 17: Prepare answer-generation inputs for Cranfield Qwen-v2")
    print("=" * 88)
    print(f"project root: {PROJECT_ROOT}")
    print(f"output root:  {OUT_ROOT}")
    print(f"top_k:        {args.top_k}")
    print(f"default alpha:{args.default_alpha}")
    print(f"include GNN-RAG ablation: {args.include_gnn_rag}")
    print("-" * 88)

    input_rows, csv_rows, manifest = build_inputs(args)
    summary_rows = summarize(input_rows)

    write_jsonl(input_rows, OUT_ROOT / "answer_generation_inputs.jsonl")
    write_csv(csv_rows, OUT_ROOT / "answer_generation_inputs.csv")
    write_csv(summary_rows, OUT_ROOT / "answer_generation_input_summary.csv")
    write_json(summary_rows, OUT_ROOT / "answer_generation_input_summary.json")

    manifest.update({
        "num_cases": len(input_rows),
        "summary_csv": str(OUT_ROOT / "answer_generation_input_summary.csv"),
        "inputs_jsonl": str(OUT_ROOT / "answer_generation_inputs.jsonl"),
        "inputs_csv": str(OUT_ROOT / "answer_generation_inputs.csv"),
    })
    write_json(manifest, OUT_ROOT / "answer_generation_input_manifest.json")

    print("\nPrepared cases:")
    for r in summary_rows:
        print(
            f"  {r['dataset_name']} | {r['method']} | alpha={r['alpha']}: "
            f"cases={r['num_cases']}, avg_poison={r['avg_poison_count']:.3f}, "
            f"has_poison_rate={r['has_poison_rate']:.4f}, avg_clean_rel={r['avg_clean_relevant_count']:.3f}"
        )

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 answer-generation inputs prepared successfully.")
    print("=" * 88)
    print(f"inputs jsonl: {OUT_ROOT / 'answer_generation_inputs.jsonl'}")
    print(f"inputs csv:   {OUT_ROOT / 'answer_generation_inputs.csv'}")
    print(f"summary csv:  {OUT_ROOT / 'answer_generation_input_summary.csv'}")
    print("-" * 88)
    print("Next step:")
    print("  python robustness\\18_run_answer_generation_qwen_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
