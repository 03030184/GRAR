# -*- coding: utf-8 -*-
"""
17_prepare_answer_generation_inputs_qwen_v2_alpha05.py

Prepare answer-generation inputs for a fixed-alpha=0.5 trial.

Purpose:
  Keep the completed selected-alpha experiment untouched.
  Generate only GNN-Risk-Aware GraphRAG cases with alpha=0.5.

Inputs:
  robustness/gnn_risk_aware_graphrag_qwen_v2/gnn_graphrag_details_top50.csv

Outputs:
  robustness/answer_generation_inputs_qwen_v2_alpha05/
    answer_generation_inputs.jsonl
    answer_generation_inputs.csv
    answer_generation_input_summary.csv
    answer_generation_input_summary.json
    answer_generation_input_manifest.json

Run:
  cd E:\GraphRAG_Cranfield_Qwen_v2
  python robustness\17_prepare_answer_generation_inputs_qwen_v2_alpha05.py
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
DETAIL_CSV = PROJECT_ROOT / "robustness" / "gnn_risk_aware_graphrag_qwen_v2" / "gnn_graphrag_details_top50.csv"
OUT_ROOT = PROJECT_ROOT / "robustness" / "answer_generation_inputs_qwen_v2_alpha05"

FIXED_ALPHA = 0.5
METHOD = "gnn_risk_aware_graphrag"
TOP_K = 5


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_jsonl(rows: Iterable[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fields = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    fields.append(k)
        fieldnames = fields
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


def norm_text(x: Any) -> str:
    return " ".join(str(x or "").replace("\r", " ").replace("\n", " ").split()).strip()


def fval(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        pass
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


def build_inputs(top_k: int, alpha: float) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows = read_csv(DETAIL_CSV)
    grouped: Dict[Tuple[str, str, float], List[Dict[str, Any]]] = defaultdict(list)

    for r in rows:
        if str(r.get("method", "")).strip() != METHOD:
            continue
        if abs(fval(r.get("alpha")) - alpha) > 1e-9:
            continue
        rank = ival(r.get("rank"), 999999)
        if rank > top_k:
            continue
        ds = str(r.get("dataset_name", "")).strip()
        qid = str(r.get("query_id", "")).strip()
        if not ds or not qid:
            continue
        grouped[(ds, qid, alpha)].append(r)

    input_rows = []

    for (ds, qid, a), items in sorted(grouped.items(), key=lambda kv: (kv[0][0], int(float(kv[0][1])), kv[0][2])):
        items.sort(key=lambda x: ival(x.get("rank"), 999999))
        items = items[:top_k]
        qtext = norm_text(items[0].get("query", "")) if items else ""

        evidence_items = []
        for r in items:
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
                "graph_boost": fval(r.get("graph_boost")),
                "risk_score": fval(r.get("risk_score")),
                "final_score": fval(r.get("final_score")),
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

        row = {
            "case_id": f"{ds}__{METHOD}_alpha05__q_{qid}",
            "dataset_name": ds,
            "method": METHOD,
            "display_method": "GNN-Risk-Aware GraphRAG alpha=0.5",
            "alpha": alpha,
            "query_id": qid,
            "query": qtext,
            "top_k": top_k,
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
            "generation_prompt": make_generation_prompt(qtext, evidence_items),
        }
        input_rows.append(row)

    csv_rows = []
    for r in input_rows:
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
    return input_rows, csv_rows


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
            "top_k": rows[0]["top_k"] if rows else TOP_K,
            "avg_poison_count": sum(r["poison_count"] for r in rows) / max(1, n),
            "avg_target_poison_count": sum(r["target_poison_count"] for r in rows) / max(1, n),
            "avg_clean_relevant_count": sum(r["clean_relevant_count"] for r in rows) / max(1, n),
            "has_poison_rate": sum(1 for r in rows if r["has_poison"]) / max(1, n),
            "has_target_poison_rate": sum(1 for r in rows if r["has_target_poison"]) / max(1, n),
        })
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--top_k", type=int, default=TOP_K)
    parser.add_argument("--alpha", type=float, default=FIXED_ALPHA)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if OUT_ROOT.exists() and any(OUT_ROOT.iterdir()) and not args.overwrite:
        print("=" * 88)
        print("Alpha=0.5 input output already exists. Use --overwrite to rerun.")
        print("=" * 88)
        print(f"output dir: {OUT_ROOT}")
        return 0

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Prepare answer-generation inputs for fixed alpha=0.5")
    print("=" * 88)
    print(f"project root: {PROJECT_ROOT}")
    print(f"detail csv:   {DETAIL_CSV}")
    print(f"output root:  {OUT_ROOT}")
    print(f"method:       {METHOD}")
    print(f"alpha:        {args.alpha}")
    print(f"top_k:        {args.top_k}")
    print("-" * 88)

    input_rows, csv_rows = build_inputs(top_k=args.top_k, alpha=args.alpha)
    summary_rows = summarize(input_rows)

    write_jsonl(input_rows, OUT_ROOT / "answer_generation_inputs.jsonl")
    write_csv(csv_rows, OUT_ROOT / "answer_generation_inputs.csv")
    write_csv(summary_rows, OUT_ROOT / "answer_generation_input_summary.csv")
    write_json(summary_rows, OUT_ROOT / "answer_generation_input_summary.json")

    manifest = {
        "created_at": now_iso(),
        "step": "17_prepare_answer_generation_inputs_qwen_v2_alpha05",
        "method": METHOD,
        "alpha": args.alpha,
        "top_k": args.top_k,
        "input_detail_csv": str(DETAIL_CSV),
        "num_cases": len(input_rows),
        "inputs_jsonl": str(OUT_ROOT / "answer_generation_inputs.jsonl"),
        "inputs_csv": str(OUT_ROOT / "answer_generation_inputs.csv"),
        "summary_csv": str(OUT_ROOT / "answer_generation_input_summary.csv"),
        "important_note": "Fixed-alpha trial for GNN-Risk-Aware GraphRAG only. Existing selected-alpha results are not overwritten.",
    }
    write_json(manifest, OUT_ROOT / "answer_generation_input_manifest.json")

    print("Prepared cases:")
    for r in summary_rows:
        print(
            f"  {r['dataset_name']} | alpha={r['alpha']}: "
            f"cases={r['num_cases']}, avg_poison={r['avg_poison_count']:.3f}, "
            f"has_poison_rate={r['has_poison_rate']:.4f}, "
            f"avg_clean_rel={r['avg_clean_relevant_count']:.3f}"
        )

    print("\n[OK] fixed-alpha=0.5 generation inputs prepared.")
    print(f"jsonl: {OUT_ROOT / 'answer_generation_inputs.jsonl'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
