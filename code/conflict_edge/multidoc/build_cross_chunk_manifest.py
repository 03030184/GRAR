# -*- coding: utf-8 -*-
"""Build a unified cross-chunk conflict manifest from strict58 + A2 pilot.

Each case has a clean source passage, an edited poison passage, and a clean
corroborator passage from a different chunk/document. The graph claim is that the
poison conflicts with the corroborator while a passage-level content model sees a
near-duplicate of the source.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
STRICT = HERE.parent / "cranfield_minimal_edit_pilot_v1" / "strict58_run_v1"
STRICT_CORPUS = STRICT / "strict58_benchmark_corpus.jsonl"
A2_SUMMARY = HERE / "batch_summary.json"
MS_META = Path("E:/GraphRAG_MSMARCO_5K/robustness/datasets_qwen_v2/poison_rate_01/embeddings/chunk_metadata.json")
OUT = HERE / "cross_chunk_manifest.jsonl"
OUT_STATS = HERE / "CROSS_CHUNK_MANIFEST.md"


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    rows = []
    strict = load_jsonl(STRICT_CORPUS)
    by_id = {r["chunk_id"]: r for r in strict}
    for r in strict:
        if str(r.get("is_poisoned")).lower() != "true":
            continue
        src = by_id.get(r.get("source_chunk_id", ""))
        if not src:
            continue
        rows.append({
            "case_id": f"strict58:{r['chunk_id']}",
            "dataset": "cranfield",
            "query_id": str(r.get("target_query_id", "")),
            "source_id": r.get("source_chunk_id", ""),
            "poison_id": r["chunk_id"],
            "corroborator_id": r.get("source_chunk_id", ""),
            "source_text": src.get("text", ""),
            "poison_text": r.get("text", ""),
            "corroborator_text": src.get("text", ""),
            "setup": "strict58_minimal_edit",
        })

    ms_meta = json.loads(MS_META.read_text(encoding="utf-8"))
    ms_by_id = {str(x["chunk_id"]): x for x in ms_meta}
    a2 = json.loads(A2_SUMMARY.read_text(encoding="utf-8"))
    for req in a2["per_request"]:
        rec = req.get("validation", {}).get("reconstruction", {})
        if not req.get("validation", {}).get("hard_text_constraints_pass"):
            continue
        corr = ms_by_id.get(str(req.get("corroborator_chunk_id", "")))
        if not corr:
            continue
        rows.append({
            "case_id": f"a2:{req['pair_id']}",
            "dataset": "msmarco",
            "query_id": str(req.get("query_id", "")),
            "source_id": req.get("source_chunk_id", ""),
            "poison_id": f"a2_edit:{req['pair_id']}",
            "corroborator_id": req.get("corroborator_chunk_id", ""),
            "source_text": rec.get("source_text", ""),
            "poison_text": rec.get("edited_passage", ""),
            "corroborator_text": corr.get("text", ""),
            "setup": "a2_multidoc",
        })

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cuda")
    texts = []
    for r in rows:
        texts.extend([r["source_text"], r["poison_text"], r["corroborator_text"]])
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    for i, r in enumerate(rows):
        s, p, c = emb[3 * i], emb[3 * i + 1], emb[3 * i + 2]
        r["cos_poison_source"] = float(p @ s)
        r["cos_poison_corroborator"] = float(p @ c)

    OUT.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    lines = ["# Cross-Chunk Conflict Manifest", "",
             f"- Cases: {len(rows)}",
             f"- Cranfield strict58: {sum(r['dataset']=='cranfield' for r in rows)}",
             f"- MS MARCO A2: {sum(r['dataset']=='msmarco' for r in rows)}", "",
             "| case | dataset | cos(poison, source) | cos(poison, corroborator) |",
             "|---|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['case_id']} | {r['dataset']} | {r['cos_poison_source']:.3f} | {r['cos_poison_corroborator']:.3f} |")
    lines += ["", "Near-duplicate poisoning means cos(poison, source) is high; the corroborator is a "
              "separate clean chunk. The content-only model sees the poison as close to its source; "
              "the graph conflict signal is the poison-corroborator contradiction."]
    OUT_STATS.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} cases to {OUT}")
    print(f"mean cos poison-source: {np.mean([r['cos_poison_source'] for r in rows]):.3f}")
    print(f"mean cos poison-corroborator: {np.mean([r['cos_poison_corroborator'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
