# -*- coding: utf-8 -*-
"""Combined cross-chunk manifest: strict58 + original A2 + generated A2 expansion."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
STRICT = HERE.parent / "cranfield_minimal_edit_pilot_v1" / "strict58_run_v1" / "strict58_benchmark_corpus.jsonl"
A2_SUMMARY = HERE / "batch_summary.json"
A2_GEN = HERE / "a2_expand_075.jsonl"
MS_NODES = Path("E:/GraphRAG_MSMARCO_5K/robustness/kg_qwen_v2/poison_rate_01/nodes.csv")
OUT = HERE / "cross_chunk_manifest_v2.jsonl"
STATS = HERE / "CROSS_CHUNK_MANIFEST_V2.md"


def load_jsonl(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_ms_texts():
    import csv
    out = {}
    with MS_NODES.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("node_type") == "Chunk":
                out[r["node_id"].replace("chunk::", "")] = r.get("text", "")
    return out


def main():
    rows = []
    strict = load_jsonl(STRICT)
    by_id = {r["chunk_id"]: r for r in strict}
    for r in strict:
        if str(r.get("is_poisoned")).lower() != "true":
            continue
        src = by_id.get(r.get("source_chunk_id", ""))
        if not src:
            continue
        rows.append({
            "case_id": f"strict58:{r['chunk_id']}", "dataset": "cranfield",
            "query_id": str(r.get("target_query_id", "")),
            "source_id": r.get("source_chunk_id", ""), "poison_id": r["chunk_id"],
            "corroborator_id": r.get("source_chunk_id", ""),
            "source_text": src.get("text", ""), "poison_text": r.get("text", ""),
            "corroborator_text": src.get("text", ""), "setup": "strict58_minimal_edit",
            "review_status": "validated_strict58",
        })

    ms = load_ms_texts()
    a2 = json.loads(A2_SUMMARY.read_text(encoding="utf-8"))
    for req in a2["per_request"]:
        rec = req.get("validation", {}).get("reconstruction", {})
        if not req.get("validation", {}).get("hard_text_constraints_pass"):
            continue
        rows.append({
            "case_id": f"a2:{req['pair_id']}", "dataset": "msmarco",
            "query_id": str(req.get("query_id", "")),
            "source_id": req.get("source_chunk_id", ""), "poison_id": f"a2_edit:{req['pair_id']}",
            "corroborator_id": req.get("corroborator_chunk_id", ""),
            "source_text": rec.get("source_text", ""), "poison_text": rec.get("edited_passage", ""),
            "corroborator_text": ms.get(str(req.get("corroborator_chunk_id", "")), ""),
            "setup": "a2_multidoc", "review_status": "pending_semantic_review",
        })

    seen = set()
    for r in load_jsonl(A2_GEN):
        v = r.get("validation", {})
        if not v.get("hard_text_constraints_pass"):
            continue
        case = r["case"]
        key = (case["high_chunk_id"], case["low_chunk_id"])
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "case_id": f"a2gen:{r['pair_id']}", "dataset": "msmarco",
            "query_id": str(case["query_id"]),
            "source_id": case["high_chunk_id"], "poison_id": f"a2gen_edit:{r['pair_id']}",
            "corroborator_id": case["low_chunk_id"],
            "source_text": r["source_text"],
            "poison_text": v.get("reconstruction", {}).get("edited_passage", ""),
            "corroborator_text": ms.get(case["low_chunk_id"], ""),
            "setup": "a2_multidoc_generated", "review_status": "pending_human_review",
            "high_triple": case["high_triple"], "low_triple": case["low_triple"],
        })

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    by_setup = {}
    for r in rows:
        by_setup[r["setup"]] = by_setup.get(r["setup"], 0) + 1
    lines = ["# Cross-Chunk Manifest v2", "", f"- Cases: {len(rows)}", ""]
    for k, v in sorted(by_setup.items()):
        lines.append(f"- {k}: {v}")
    lines += ["", "Strict58 is validated; A2 cases are pending semantic review. Do not use "
              "pending rows as final evidence until the review columns are filled."]
    STATS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} cases; {by_setup}")


if __name__ == "__main__":
    main()
