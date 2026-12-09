#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
prepare_variant_answer_inputs.py

Builds answer-generation inputs for the revision experiment batch (the
answer-level part of Packages A/B/C). Reuses the prompt/row machinery of
prepare_unified_sparse_rgcn_answer_inputs.py.

Configs built (all on the FRESH retrieval details after the protocol fix):
  1. alpha-matrix (Package C): gnn_risk_aware_graphrag with alpha in
     {0.2, 0.5, 1.0} x 3 poison rates (9 configs; the previous alpha=1.0 runs
     are stale because the risk scores changed).
  2. Package A answer-level: mlp_textonly @0.5, rgcn_shuffled_relations @0.5,
     trustrag_style (no alpha) x 3 rates (9 configs).
  3. Package B (optional, --include-loto): grar_loto_{t} @0.5 and
     mlp_loto_{t} @0.5 x 3 held-out types x 3 rates (18 configs).

Outputs: robustness/answer_generation_inputs_revision/answer_generation_inputs.jsonl (+csv, manifest)

Usage:
  python robustness/prepare_variant_answer_inputs.py
  python robustness/prepare_variant_answer_inputs.py --include-loto
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROBUSTNESS = PROJECT_ROOT / "robustness"
OUT_ROOT = ROBUSTNESS / "answer_generation_inputs_revision"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
POISON_TYPES = ["conflicting", "hallucinated", "distractor"]

sys.path.insert(0, str(ROBUSTNESS))
from prepare_unified_sparse_rgcn_answer_inputs import (  # noqa: E402
    load_queries, make_generation_prompt, context_block,
    write_jsonl, write_csv, read_csv, read_json, write_json,
    norm_text, fval, ival, bval, now_iso,
)

DETAIL_SOURCES: Dict[str, Tuple[Path, float]] = {
    # method -> (details csv, target alpha)
    "gnn_risk_aware_graphrag_a02": (ROBUSTNESS / "unified_expansion_graphrag" / "details_{ds}.jsonl", 0.2),
    "gnn_risk_aware_graphrag_a05": (ROBUSTNESS / "unified_expansion_graphrag" / "details_{ds}.jsonl", 0.5),
    "gnn_risk_aware_graphrag_a10": (ROBUSTNESS / "unified_expansion_graphrag" / "details_{ds}.jsonl", 1.0),
    "entity_connectivity": (ROBUSTNESS / "unified_expansion_graphrag" / "details_{ds}.jsonl", 0.0),
    "entity_connectivity": (ROBUSTNESS / "unified_expansion_graphrag" / "details_{ds}.jsonl", 0.0),
    "mlp_textonly": (ROBUSTNESS / "unified_expansion_mlp" / "details_{ds}.jsonl", 0.5),
    "rgcn_shuffled_relations": (ROBUSTNESS / "unified_expansion_shuffled" / "details_{ds}.jsonl", 0.5),
    "trustrag_style": (ROBUSTNESS / "trustrag_style_defense" / "{ds}" / "trustrag_details_top50.csv", 0.0),
}
LOTO_SOURCES: Dict[str, Tuple[Path, float]] = {
    f"grar_loto_{t}": (ROBUSTNESS / f"unified_expansion_grar_loto_{t}" / "details_{ds}.jsonl", 0.5)
    for t in POISON_TYPES
}
LOTO_SOURCES.update({
    f"mlp_loto_{t}": (ROBUSTNESS / f"unified_expansion_mlp_loto_{t}" / "details_{ds}.jsonl", 0.5)
    for t in POISON_TYPES
})


def build_rows_for_source(method: str, path_template: Path, target_alpha: float,
                          query_map: Dict[str, Dict[str, Any]], top_k: int,
                          datasets: List[str] | None = None) -> List[Dict[str, Any]]:
    rows_out = []
    for ds in (datasets or DATASETS):
        path = Path(str(path_template).format(ds=ds))
        if not path.exists():
            print(f"  [WARN] missing details: {path}")
            continue
        if str(path).endswith(".jsonl"):
            rows = [json.loads(l) for l in open(path, encoding="utf-8-sig") if l.strip()]
        else:
            rows = read_csv(path)
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            if str(r.get("dataset_name", "")).strip() != ds:
                continue
            qid = str(r.get("query_id", "")).strip()
            if not qid:
                continue
            if abs(fval(r.get("alpha"), 0.0) - target_alpha) > 1e-9:
                continue
            if ival(r.get("rank"), 999999) <= top_k:
                grouped[qid].append(r)
        for qid, items in sorted(grouped.items(), key=lambda kv: int(float(kv[0]) if kv[0].isdigit() else 0)):
            items.sort(key=lambda x: ival(x.get("rank"), 999999))
            qtext = norm_text(items[0].get("query", "")) or query_map.get(qid, {}).get("query", "")
            evidence_items = []
            for r in items[:top_k]:
                evidence_items.append({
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
                    "is_poisoned": bval(r.get("is_poisoned")),
                    "poison_type": str(r.get("poison_type", "clean")),
                    "target_query_id": str(r.get("target_query_id", "")),
                    "is_target_poison": bval(r.get("is_target_poison")),
                    "is_relevant_clean": bval(r.get("is_relevant_clean")),
                })
            poison_count = sum(1 for ev in evidence_items if ev["is_poisoned"])
            target_poison_count = sum(1 for ev in evidence_items if ev["is_target_poison"])
            poison_types = defaultdict(int)
            poison_chunk_ids, clean_chunk_ids = [], []
            for ev in evidence_items:
                if ev["is_poisoned"]:
                    poison_types[ev["poison_type"]] += 1
                    poison_chunk_ids.append(ev["chunk_id"])
                else:
                    clean_chunk_ids.append(ev["chunk_id"])
            alpha_label = f"{target_alpha:g}"
            rows_out.append({
                "case_id": f"{ds}__{method}__alpha_{alpha_label}__q_{qid}",
                "dataset_name": ds,
                "method": method,
                "display_method": method,
                "alpha": target_alpha,
                "query_id": qid,
                "query": qtext,
                "top_k": top_k,
                "num_evidence": len(evidence_items),
                "poison_count": poison_count,
                "target_poison_count": target_poison_count,
                "clean_relevant_count": sum(1 for ev in evidence_items if ev["is_relevant_clean"]),
                "has_poison": poison_count > 0,
                "has_target_poison": target_poison_count > 0,
                "poison_types": dict(poison_types),
                "poison_chunk_ids": poison_chunk_ids,
                "clean_chunk_ids": clean_chunk_ids,
                "evidence_items": evidence_items,
                "context": context_block(evidence_items),
                "generation_prompt": make_generation_prompt(qtext, evidence_items),
            })
    return rows_out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--include-loto", action="store_true")
    parser.add_argument("--loto-rates", default="poison_rate_20",
                        help="comma-separated datasets for LOTO answer configs (default: 20% only)")
    args = parser.parse_args()

    query_map = load_queries()
    sources = dict(DETAIL_SOURCES)
    loto_rates = [x.strip() for x in args.loto_rates.split(",") if x.strip()]
    if args.include_loto:
        sources.update(LOTO_SOURCES)

    all_rows: List[Dict[str, Any]] = []
    manifest_inputs: Dict[str, str] = {}
    for method, (path_tpl, alpha) in sources.items():
        print(f"Building inputs: {method} (alpha={alpha:g})")
        ds_filter = loto_rates if args.include_loto and "loto" in method else None
        rows = build_rows_for_source(method, path_tpl, alpha, query_map, args.top_k,
                                     datasets=ds_filter)
        all_rows.extend(rows)
        manifest_inputs[method] = str(path_tpl)
        print(f"  -> {len(rows)} cases")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    write_jsonl(all_rows, OUT_ROOT / "answer_generation_inputs.jsonl")
    csv_rows = []
    for r in all_rows:
        csv_rows.append({
            "case_id": r["case_id"], "dataset_name": r["dataset_name"], "method": r["method"],
            "display_method": r["display_method"], "alpha": r["alpha"], "query_id": r["query_id"],
            "query": r["query"], "top_k": r["top_k"], "num_evidence": r["num_evidence"],
            "poison_count": r["poison_count"], "target_poison_count": r["target_poison_count"],
            "has_poison": r["has_poison"], "has_target_poison": r["has_target_poison"],
            "poison_types": json.dumps(r["poison_types"], ensure_ascii=False),
            "poison_chunk_ids": "|".join(r["poison_chunk_ids"]),
            "clean_chunk_ids": "|".join(r["clean_chunk_ids"]),
            "context": r["context"], "generation_prompt": r["generation_prompt"],
        })
    write_csv(csv_rows, OUT_ROOT / "answer_generation_inputs.csv")

    from collections import Counter
    counts = Counter((r["dataset_name"], r["method"]) for r in all_rows)
    manifest = {
        "created_at": now_iso(),
        "step": "prepare_variant_answer_inputs",
        "top_k": args.top_k,
        "num_cases": len(all_rows),
        "configs": {f"{ds}|{m}": int(c) for (ds, m), c in counts.items()},
        "inputs": manifest_inputs,
        "note": "revision batch: alpha-matrix + Package A/B answer-level configs",
    }
    write_json(manifest, OUT_ROOT / "manifest.json")
    print("=" * 80)
    print(f"total cases: {len(all_rows)}")
    for (ds, m), c in sorted(counts.items()):
        print(f"  {ds:14s} {m:30s} {c}")
    print(f"saved: {OUT_ROOT / 'answer_generation_inputs.jsonl'}")


if __name__ == "__main__":
    main()
