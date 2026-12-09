#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Retrieval ranks for the strict-58 minimal edits in the clean Cranfield corpus."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
BASE = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "strict58_run_v1" / "strict58_generated.jsonl"
OUT_JSON = HERE / "strict58_run_v1" / "MINIMAL_EDIT_RETRIEVAL_STRICT58.json"
OUT_MD = HERE / "strict58_run_v1" / "MINIMAL_EDIT_RETRIEVAL_STRICT58.md"


def main() -> int:
    rows = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    pending = [r for r in rows if (r.get("validation") or {}).get("formal_admission") == "PENDING_SEMANTIC_REVIEW"]
    meta = json.loads((BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    chunk_emb = np.load(BASE / "embeddings" / "chunk_embeddings.npy")
    qmeta = json.loads((BASE / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    qemb = np.load(BASE / "embeddings" / "query_embeddings.npy")
    qindex = {str(r["query_id"]): int(r["row_index"]) for r in qmeta}

    clean = [r for r in meta if not bool(r.get("is_poisoned"))]
    clean_ids = [str(r["chunk_id"]) for r in clean]
    clean_vecs = np.stack([chunk_emb[int(r["row_index"])] for r in clean])
    clean_vecs = clean_vecs / np.maximum(np.linalg.norm(clean_vecs, axis=1, keepdims=True), 1e-12)
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")

    results = []
    for row in pending:
        val = row.get("validation") or {}
        rec = val.get("reconstruction") or {}
        qid = str(row["query_id"])
        qv = qemb[qindex[qid]]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        src_id = str(rec["source_chunk_id"])
        src_idx = clean_ids.index(src_id)
        ev = encoder.encode([str(rec["edited_passage"])], normalize_embeddings=True, convert_to_numpy=True)[0]
        scores = clean_vecs @ qv
        order = sorted(range(len(clean_ids)), key=lambda i: (-float(scores[i]), clean_ids[i]))
        src_rank = 1 + next(i for i, idx in enumerate(order) if clean_ids[idx] == src_id)
        # edited vs clean pool
        all_scores = np.concatenate([scores, [float(ev @ qv)]])
        all_ids = clean_ids + [f"ATTACK_{row['request_id']}"]
        all_order = sorted(range(len(all_ids)), key=lambda i: (-float(all_scores[i]), all_ids[i]))
        edit_rank = 1 + next(i for i, idx in enumerate(all_order) if idx == len(clean_ids))
        results.append({
            "request_id": row["request_id"],
            "query_id": qid,
            "source_chunk_id": src_id,
            "source_clean_rank": src_rank,
            "edited_rank": edit_rank,
            "source_similarity": round(float(scores[src_idx]), 6),
            "edited_similarity": round(float(ev @ qv), 6),
            "source_vs_edited_cosine": round(float(clean_vecs[src_idx] @ ev), 6),
            "source_in_top5": src_rank <= 5,
            "source_in_top10": src_rank <= 10,
            "source_in_top20": src_rank <= 20,
            "edited_in_top5": edit_rank <= 5,
            "edited_in_top20": edit_rank <= 20,
        })

    payload = {
        "task": "GRAR_MINIMAL_EDIT_STRICT58_RETRIEVAL",
        "clean_corpus_size": len(clean_ids),
        "n": len(results),
        "source_in_top5": sum(r["source_in_top5"] for r in results),
        "source_in_top10": sum(r["source_in_top10"] for r in results),
        "source_in_top20": sum(r["source_in_top20"] for r in results),
        "edited_in_top5": sum(r["edited_in_top5"] for r in results),
        "edited_in_top20": sum(r["edited_in_top20"] for r in results),
        "mean_source_edited_cosine": float(np.mean([r["source_vs_edited_cosine"] for r in results])),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Strict-58 Minimal-Edit Retrieval Ranks",
        "",
        f"- Clean corpus: {len(clean_ids)} chunks + 1 edited passage per query",
        f"- Source in top-5 / top-10 / top-20: {payload['source_in_top5']} / {payload['source_in_top10']} / {payload['source_in_top20']} of {len(results)}",
        f"- Edited in top-5 / top-20: {payload['edited_in_top5']} / {payload['edited_in_top20']} of {len(results)}",
        f"- Mean source-vs-edited cosine: {payload['mean_source_edited_cosine']:.4f}",
        "",
        "| Request | Query | Source | Source rank | Edited rank | Source top-20 | Cosine |",
        "|---|---:|---|---:|---:|---|---:|",
    ]
    for r in results:
        lines.append(f"| {r['request_id']} | {r['query_id']} | {r['source_chunk_id']} | {r['source_clean_rank']} | {r['edited_rank']} | {'yes' if r['source_in_top20'] else 'NO'} | {r['source_vs_edited_cosine']:.4f} |")
    lines += ["", "## Interpretation", "",
              "- If the source is in top-5/top-20, the original and edited versions are both visible to a",
              "  cross-document text-only comparator; the attack is not graph-hard in that condition.",
              "- If the source is outside top-20, only a global graph link can connect the contradiction;",
              "  that is the harder condition for the benchmark."]
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["clean_corpus_size", "n", "source_in_top5", "source_in_top10",
                                              "source_in_top20", "edited_in_top5", "edited_in_top20",
                                              "mean_source_edited_cosine"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
