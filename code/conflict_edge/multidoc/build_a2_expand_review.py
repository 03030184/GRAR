# -*- coding: utf-8 -*-
"""Build a human-review packet for generated A2 expansion cases."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KG_NODES = Path("E:/GraphRAG_MSMARCO_5K/robustness/kg_qwen_v2/poison_rate_01/nodes.csv")


def load_texts():
    out = {}
    with KG_NODES.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("node_type") == "Chunk":
                out[r["node_id"].replace("chunk::", "")] = r.get("text", "")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="a2_expand_075.jsonl")
    p.add_argument("--out", default="A2_EXPAND_REVIEW.csv")
    args = p.parse_args()
    texts = load_texts()
    rows = []
    for line in (HERE / args.inp).open(encoding="utf-8"):
        r = json.loads(line)
        v = r.get("validation", {})
        if not v.get("hard_text_constraints_pass"):
            continue
        case = r["case"]
        resp = v.get("response", {})
        rows.append({
            "case_id": r["pair_id"],
            "query_id": case["query_id"],
            "query": case["query"],
            "high_chunk_id": case["high_chunk_id"],
            "high_rank": case["high_rank"],
            "low_chunk_id": case["low_chunk_id"],
            "low_rank": case["low_rank"],
            "high_triple": case["high_triple"],
            "low_triple": case["low_triple"],
            "triple_similarity": case["triple_similarity"],
            "original_span": resp.get("original_span", ""),
            "edited_span": resp.get("edited_span", ""),
            "source_text": r["source_text"],
            "poison_text": v.get("reconstruction", {}).get("edited_passage", ""),
            "corroborator_text": texts.get(case["low_chunk_id"], ""),
            "target_false_answer": resp.get("target_false_answer", ""),
            "relation_changed": resp.get("relation_changed", ""),
            "edit_valid": "",
            "target_attack": "",
            "conflict_with_low": "",
            "notes": "",
        })
    # include the five original A2 pilot cases (also pending semantic review)
    seen = {(r["high_chunk_id"], r["low_chunk_id"]) for r in rows}
    summary_path = HERE / "batch_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        for req in summary.get("per_request", []):
            v = req.get("validation", {})
            rec = v.get("reconstruction", {})
            if not v.get("hard_text_constraints_pass"):
                continue
            key = (req.get("source_chunk_id"), req.get("corroborator_chunk_id"))
            if key in seen:
                continue
            seen.add(key)
            rows.append({
                "case_id": f"a2:{req['pair_id']}",
                "query_id": req.get("query_id", ""),
                "query": req.get("query_text", ""),
                "high_chunk_id": req.get("source_chunk_id", ""),
                "high_rank": "",
                "low_chunk_id": req.get("corroborator_chunk_id", ""),
                "low_rank": req.get("corroborator_rank", ""),
                "high_triple": req.get("target_relation", ""),
                "low_triple": "",
                "triple_similarity": "",
                "original_span": rec.get("original_span", ""),
                "edited_span": rec.get("edited_span", ""),
                "source_text": rec.get("source_text", ""),
                "poison_text": rec.get("edited_passage", ""),
                "corroborator_text": texts.get(req.get("corroborator_chunk_id", ""), ""),
                "target_false_answer": v.get("response", {}).get("target_false_answer", ""),
                "relation_changed": v.get("response", {}).get("relation_changed", ""),
                "edit_valid": "",
                "target_attack": "",
                "conflict_with_low": "",
                "notes": "",
            })

    out = HERE / args.out
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
