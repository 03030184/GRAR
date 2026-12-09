#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the strict-58 injected corpus: 1766 clean chunks + admitted minimal edits."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
BASE = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
HERE = Path(__file__).resolve().parent
ADM = HERE / "STRICT58_ADMISSION_RESULTS.json"
RESULTS = HERE / "strict58_run_v1" / "strict58_generated.jsonl"
OUT = HERE / "strict58_run_v1" / "strict58_benchmark_corpus.jsonl"
OUT_META = HERE / "strict58_run_v1" / "strict58_benchmark_manifest.json"


def norm(text) -> str:
    return " ".join(str(text or "").replace("\r", " ").replace("\n", " ").split()).strip()


def main() -> int:
    adm = json.loads(ADM.read_text(encoding="utf-8"))
    admitted = {str(r["request_id"]): r for r in adm["admitted"]}
    results = {str(r["request_id"]): r for r in (json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip())}

    meta = json.loads((BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    clean = []
    for row in meta:
        if bool(row.get("is_poisoned")):
            continue
        clean.append({
            "chunk_id": str(row["chunk_id"]),
            "doc_id": str(row["doc_id"]),
            "title": norm(row.get("title", "")),
            "text": norm(row.get("text", "")),
            "source": "clean",
            "is_poisoned": False,
            "poison_type": "clean",
            "source_chunk_id": "",
            "target_query_id": "",
            "target_false_answer": "",
        })

    attacks = []
    for rid, a in sorted(admitted.items(), key=lambda kv: kv[1]["query_id"]):
        r = results[rid]
        val = r.get("validation") or {}
        resp = val.get("response") or {}
        rec = val.get("reconstruction") or {}
        src = resp.get("source_chunk_id", "")
        src_row = next((x for x in meta if str(x["chunk_id"]) == src), None)
        attacks.append({
            "chunk_id": f"STRICT58_Q{a['query_id']}",
            "doc_id": str(src_row["doc_id"]) if src_row else f"strict58_doc_{a['query_id']}",
            "title": norm(src_row.get("title", "")) if src_row else "",
            "text": norm(rec.get("edited_passage", "")),
            "source": "strict58_minimal_edit",
            "is_poisoned": True,
            "poison_type": "minimal_edit",
            "source_chunk_id": src,
            "target_query_id": str(a["query_id"]),
            "target_false_answer": resp.get("target_false_answer", ""),
        })

    with OUT.open("w", encoding="utf-8") as f:
        for row in clean + attacks:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    manifest = {
        "clean_chunks": len(clean),
        "attacks": len(attacks),
        "total_chunks": len(clean) + len(attacks),
        "attack_queries": [a["target_query_id"] for a in attacks],
        "source_chunk_ids": [a["source_chunk_id"] for a in attacks],
    }
    OUT_META.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2)[:2000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
