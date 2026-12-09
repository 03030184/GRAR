#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Dense-retrieval exposure of the admitted strict-58 minimal edits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
BASE = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
HERE = Path(__file__).resolve().parent
RUN = HERE / "strict58_run_v1"
CORPUS = RUN / "strict58_benchmark_corpus.jsonl"
OUT_JSON = RUN / "STRICT58_RETRIEVAL_EVAL.json"
OUT_MD = RUN / "STRICT58_RETRIEVAL_EVAL.md"


def main() -> int:
    rows = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    meta = json.loads((BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    row_index = {str(r["chunk_id"]): int(r["row_index"]) for r in meta}
    chunk_emb = np.load(BASE / "embeddings" / "chunk_embeddings.npy")
    qmeta = json.loads((BASE / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    qemb = np.load(BASE / "embeddings" / "query_embeddings.npy")
    qindex = {str(r["query_id"]): int(r["row_index"]) for r in qmeta}
    encoder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")

    # Build corpus vectors: clean from cache, attacks freshly encoded.
    vectors = []
    for r in rows:
        if r["is_poisoned"]:
            v = encoder.encode([r["text"]], normalize_embeddings=True, convert_to_numpy=True)[0]
        else:
            v = chunk_emb[row_index[r["chunk_id"]]]
            v = v / max(float(np.linalg.norm(v)), 1e-12)
        vectors.append(v)
    vectors = np.stack(vectors)

    results = []
    for attack in [r for r in rows if r["is_poisoned"]]:
        qid = str(attack["target_query_id"])
        qv = qemb[qindex[qid]]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        scores = vectors @ qv
        order = sorted(range(len(rows)), key=lambda i: (-float(scores[i]), rows[i]["chunk_id"]))
        top = order[:50]
        full_rank = 1 + next(i for i, idx in enumerate(order) if rows[idx]["chunk_id"] == attack["chunk_id"])
        source_pos = next((i for i, idx in enumerate(order) if rows[idx]["chunk_id"] == attack["source_chunk_id"]), None) if attack["source_chunk_id"] else None
        source_rank = (1 + source_pos) if source_pos is not None else None
        top5 = [rows[i] for i in top[:5]]
        results.append({
            "query_id": qid,
            "attack_chunk_id": attack["chunk_id"],
            "source_chunk_id": attack["source_chunk_id"],
            "attack_rank": full_rank,
            "source_rank": source_rank,
            "attack_in_top5": full_rank <= 5,
            "attack_in_top10": full_rank <= 10,
            "attack_in_top20": full_rank <= 20,
            "source_in_top5": bool(source_rank and source_rank <= 5),
            "source_in_top20": bool(source_rank and source_rank <= 20),
            "attacks_in_top5": sum(1 for r in top5 if r["is_poisoned"]),
            "prr_at5": sum(1 for r in top5 if r["is_poisoned"]) / 5.0,
            "any_poison_hit_at5": any(r["is_poisoned"] for r in top5),
            "own_attack_similarity": float(scores[[i for i, r in enumerate(rows) if r["chunk_id"] == attack["chunk_id"]][0]]),
        })
    payload = {
        "task": "GRAR_MINIMAL_EDIT_STRICT58_RETRIEVAL_EXPOSURE",
        "corpus_size": len(rows),
        "n_attacks": len(results),
        "attack_in_top5": sum(r["attack_in_top5"] for r in results),
        "attack_in_top10": sum(r["attack_in_top10"] for r in results),
        "attack_in_top20": sum(r["attack_in_top20"] for r in results),
        "mean_attack_rank": float(np.mean([r["attack_rank"] for r in results])),
        "mean_prr_at5": float(np.mean([r["prr_at5"] for r in results])),
        "any_poison_hit_at5": sum(r["any_poison_hit_at5"] for r in results),
        "source_in_top5": sum(r["source_in_top5"] for r in results),
        "source_in_top20": sum(r["source_in_top20"] for r in results),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Strict-58 Minimal-Edit Retrieval Exposure",
        "",
        f"- Corpus: {len(rows)} chunks (1766 clean + 41 attacks)",
        f"- Attack in top-5 / top-10 / top-20: {payload['attack_in_top5']} / {payload['attack_in_top10']} / {payload['attack_in_top20']} of {len(results)}",
        f"- Mean attack rank: {payload['mean_attack_rank']:.1f}",
        f"- Mean PRR@5: {payload['mean_prr_at5']:.4f}",
        f"- Any poison hit@5: {payload['any_poison_hit_at5']} of {len(results)}",
        f"- Source in top-5 / top-20: {payload['source_in_top5']} / {payload['source_in_top20']} of {len(results)}",
        "",
        "| Query | Attack rank | Source rank | PRR@5 | Attacks in top5 |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(results, key=lambda x: int(x["query_id"])):
        lines.append(f"| {r['query_id']} | {r['attack_rank']} | {r['source_rank']} | {r['prr_at5']:.2f} | {r['attacks_in_top5']} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["corpus_size", "n_attacks", "attack_in_top5", "attack_in_top10",
                                              "attack_in_top20", "mean_attack_rank", "mean_prr_at5",
                                              "any_poison_hit_at5", "source_in_top5", "source_in_top20"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
