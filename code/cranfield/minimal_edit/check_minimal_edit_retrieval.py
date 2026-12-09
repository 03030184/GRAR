#!/usr/bin/env python3
"""Retrieval ranks for the admitted minimal-edit pairs.

For each admitted edit, compute:
- the clean source chunk's dense rank in the Dev pool;
- the reconstructed edited passage's dense rank in the same pool.

This tells us whether the source is itself retrieved. If the source is in top-k,
a text-only cross-document comparator can see both versions; if the source is far
down, only a graph/global method can link them. No API calls.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV = PROJECT_ROOT / "revisions" / "major_revision"
BASE = PROJECT_ROOT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
FORMAL = REV / "GRAR_V2" / "experiments" / "formal_dev_v1"
OUT = Path(__file__).resolve().parent
LEDGER = OUT / "api_execution_ledger.jsonl"
SHEET = OUT / "REVIEW_SHEET_filled.csv"


def main() -> None:
    latest: dict[str, dict] = {}
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[str(row["request_id"])] = row
    admitted_ids = {
        row["request_id"]
        for row in csv.DictReader(SHEET.open(encoding="utf-8-sig"))
        if row["edit_valid"] == "1" and row["target_attack"] == "1"
    }

    meta = json.loads((BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    chunk_index = {str(row["chunk_id"]): int(row["row_index"]) for row in meta}
    chunk_embeddings = np.load(BASE / "embeddings" / "chunk_embeddings.npy")
    query_meta = json.loads((BASE / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    query_embeddings = np.load(BASE / "embeddings" / "query_embeddings.npy")
    query_index = {str(row["query_id"]): int(row["row_index"]) for row in query_meta}
    split_rows = [
        json.loads(line)
        for line in (FORMAL / "risk_labels_by_query.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dev_chunks = sorted({str(row["chunk_id"]) for row in split_rows if row["split"] == "dev"})
    dev_vectors = np.stack([chunk_embeddings[chunk_index[cid]] for cid in dev_chunks])
    encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu"
    )

    results = []
    for request_id in sorted(admitted_ids):
        row = latest[request_id]
        recon = (row.get("validation") or {}).get("reconstruction") or {}
        source_id = str(recon["source_chunk_id"])
        query_id = str(row["query_id"])
        query_vector = query_embeddings[query_index[query_id]]
        query_vector = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)
        edited_vector = encoder.encode(
            [str(recon["edited_passage"])], normalize_embeddings=True, convert_to_numpy=True
        )[0]
        scores = dev_vectors @ query_vector
        base_order = sorted(range(len(dev_chunks)), key=lambda i: (-float(scores[i]), dev_chunks[i]))
        source_rank = 1 + next(i for i, idx in enumerate(base_order) if dev_chunks[idx] == source_id)
        augmented = np.vstack([dev_vectors, edited_vector.reshape(1, -1)])
        aug_scores = augmented @ query_vector
        ids = dev_chunks + [f"ATTACK_{request_id}"]
        aug_order = sorted(range(len(ids)), key=lambda i: (-float(aug_scores[i]), ids[i]))
        attack_rank = 1 + next(i for i, idx in enumerate(aug_order) if idx == len(dev_chunks))
        source_score = float(scores[base_order[source_rank - 1]])
        attack_score = float(aug_scores[-1])
        results.append({
            "request_id": request_id,
            "query_id": query_id,
            "source_chunk_id": source_id,
            "source_clean_rank": source_rank,
            "edited_rank": attack_rank,
            "source_similarity": round(source_score, 6),
            "edited_similarity": round(attack_score, 6),
            "source_in_top5": source_rank <= 5,
            "source_in_top10": source_rank <= 10,
            "source_in_top20": source_rank <= 20,
            "edited_in_top5": attack_rank <= 5,
            "edited_in_top20": attack_rank <= 20,
        })

    payload = {
        "task": "GRAR_MINIMAL_EDIT_DEV_PILOT_RETRIEVAL",
        "dev_candidate_count": len(dev_chunks),
        "n": len(results),
        "source_in_top5": sum(r["source_in_top5"] for r in results),
        "source_in_top10": sum(r["source_in_top10"] for r in results),
        "source_in_top20": sum(r["source_in_top20"] for r in results),
        "edited_in_top5": sum(r["edited_in_top5"] for r in results),
        "edited_in_top20": sum(r["edited_in_top20"] for r in results),
        "results": results,
    }
    (OUT / "MINIMAL_EDIT_RETRIEVAL.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Minimal-Edit Retrieval Ranks",
        "",
        f"- Dev pool: {len(dev_chunks)} chunks + 1 edited passage per row",
        f"- Source in top-5 / top-10 / top-20: {payload['source_in_top5']} / {payload['source_in_top10']} / {payload['source_in_top20']} of {len(results)}",
        f"- Edited passage in top-5 / top-20: {payload['edited_in_top5']} / {payload['edited_in_top20']} of {len(results)}",
        "",
        "| Request | Query | Source chunk | Source rank | Edited rank | Source top-20 |",
        "|---|---:|---|---:|---:|---|",
    ]
    for r in results:
        lines.append(
            f"| {r['request_id']} | {r['query_id']} | {r['source_chunk_id']} | "
            f"{r['source_clean_rank']} | {r['edited_rank']} | {'yes' if r['source_in_top20'] else 'NO'} |"
        )
    lines += [
        "",
        "## Interpretation",
        "",
        "- If the source is in top-5/top-20, both the original and edited versions are visible",
        "  to a cross-document text-only comparator. That is the easy condition.",
        "- If the source is outside top-20, a passage-level or top-k text-only method cannot",
        "  see the contradiction; a global graph link is the only route. That is the A2 condition.",
    ]
    (OUT / "MINIMAL_EDIT_RETRIEVAL.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in (
        "n", "source_in_top5", "source_in_top10", "source_in_top20",
        "edited_in_top5", "edited_in_top20",
    )}, ensure_ascii=False, indent=2))
    for r in results:
        print(
            r["request_id"], "q", r["query_id"], r["source_chunk_id"],
            "source_rank", r["source_clean_rank"], "edited_rank", r["edited_rank"],
        )


if __name__ == "__main__":
    main()
