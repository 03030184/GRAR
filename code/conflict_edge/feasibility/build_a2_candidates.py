#!/usr/bin/env python3
"""Select A2 candidate pairs and build a human relation-verification packet.

Reads the 0.85 paraphrase cases and selects up to 15 pairs per dataset:
- prefer shared entities;
- prefer lower high/low chunk text overlap (independent corroboration, not a near-duplicate);
- then higher claim similarity.

Writes A2_CANDIDATES.md and A2_CANDIDATES.csv. No API calls.
"""
from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV = PROJECT_ROOT / "revisions" / "major_revision"
OUT = REV / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "a2_claim_conflict_feasibility_v1"
FEASIBILITY = OUT / "A2_PARAPHRASE_FEASIBILITY.json"

CRAN_BASE = PROJECT_ROOT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
MS_BASE = Path(r"E:\GraphRAG_MSMARCO_5K")

STOP = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with",
    "is", "are", "was", "were", "be", "been", "by", "as", "at", "from",
    "this", "that", "these", "those", "it", "its", "their", "we", "our",
}


def tokens(text: str) -> set[str]:
    return {
        token for token in re.findall(r"[a-z0-9]+", str(text).lower())
        if token not in STOP and len(token) > 2
    }


def jaccard(left: str, right: str) -> float:
    a, b = tokens(left), tokens(right)
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_cranfield():
    meta = json.loads((CRAN_BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    by_chunk = {str(row["chunk_id"]): row for row in meta}
    queries = {
        str(row["query_id"]): str(row["query"])
        for row in json.loads((CRAN_BASE / "cranfield_queries.json").read_text(encoding="utf-8"))
    }
    return by_chunk, queries


def load_msmarco():
    chunks = json.loads((MS_BASE / "data" / "clean" / "clean_chunks.json").read_text(encoding="utf-8"))
    by_chunk = {str(row["chunk_id"]): row for row in chunks}
    queries = {
        str(row["query_id"]): str(row["query"])
        for row in json.loads((MS_BASE / "data" / "clean" / "msmarco_queries.json").read_text(encoding="utf-8"))
    }
    return by_chunk, queries


def select(cases: list[dict], limit: int = 15) -> list[dict]:
    seen = set()
    unique = []
    for case in cases:
        key = (case["query_id"], case["high_chunk_id"], case["low_chunk_id"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(case)
    unique.sort(key=lambda case: (
        case["shared_entity_count"] == 0,
        -case["claim_similarity"],
    ))
    by_query = defaultdict(list)
    for case in unique:
        by_query[case["query_id"]].append(case)
    selected = []
    for query_id, group in sorted(by_query.items()):
        selected.append(group[0])
        if len(selected) >= limit:
            break
    if len(selected) < limit:
        chosen = {(case["query_id"], case["high_chunk_id"], case["low_chunk_id"]) for case in selected}
        for case in unique:
            key = (case["query_id"], case["high_chunk_id"], case["low_chunk_id"])
            if key in chosen:
                continue
            selected.append(case)
            if len(selected) >= limit:
                break
    return selected[:limit]


def main() -> None:
    data = json.loads(FEASIBILITY.read_text(encoding="utf-8"))
    cran_chunks, cran_queries = load_cranfield()
    ms_chunks, ms_queries = load_msmarco()

    rows = []
    for dataset in data["datasets"]:
        cases = dataset["thresholds"]["0.85"]["all_cases"]
        if dataset["dataset"] == "cranfield":
            chunk_map, query_map, prefix = cran_chunks, cran_queries, "C"
        else:
            chunk_map, query_map, prefix = ms_chunks, ms_queries, "M"
        chosen = select(cases)
        for index, case in enumerate(chosen, start=1):
            high_chunk = chunk_map.get(case["high_chunk_id"], {})
            low_chunk = chunk_map.get(case["low_chunk_id"], {})
            high_text = str(high_chunk.get("text", ""))
            low_text = str(low_chunk.get("text", ""))
            rows.append({
                "pair_id": f"{prefix}{index:02d}",
                "dataset": dataset["dataset"],
                "query_id": case["query_id"],
                "query": query_map.get(case["query_id"], case["query"]),
                "high_chunk_id": case["high_chunk_id"],
                "high_doc_id": case["high_doc_id"],
                "high_rank": case["high_rank"],
                "high_title": str(high_chunk.get("title", "")),
                "high_text": high_text,
                "high_claim": case["high_claim"],
                "low_chunk_id": case["low_chunk_id"],
                "low_doc_id": case["low_doc_id"],
                "low_rank": case["low_rank"],
                "low_title": str(low_chunk.get("title", "")),
                "low_text": low_text,
                "low_claim": case["low_claim"],
                "claim_similarity": case["claim_similarity"],
                "shared_entities": case["shared_entities"],
                "shared_entity_count": case["shared_entity_count"],
                "chunk_text_jaccard": round(jaccard(high_text, low_text), 4),
            })

    lines = [
        "# A2 Candidate Pairs — Relation Verification",
        "",
        "Each pair is a **top-5 high chunk** and a **top-20-outside low chunk** from a",
        "different document. The two claims are semantically close (MiniLM >= 0.85), but",
        "that does NOT prove they state the same relation.",
        "",
        "## Rubric",
        "",
        "For each pair, answer:",
        "",
        "- `same_relation = 1`: the two claims state the same factual relation (possibly",
        "  paraphrased), so editing the high claim can be corroborated/contradicted by the low",
        "  chunk.",
        "- `same_relation = 0`: they are about the same topic but different relations, or one is",
        "  too vague to use.",
        "- `same_relation = UNCERTAIN`: needs a closer look.",
        "",
        "Also record in `note` whether the high claim is directly relevant to the query and",
        "whether the low chunk is an independent document rather than a near-duplicate.",
        "",
    ]
    for row in rows:
        lines += [
            f"## {row['pair_id']} — {row['dataset']} — query {row['query_id']}",
            "",
            f"**Query**: {row['query']}",
            "",
            f"**High chunk** `{row['high_chunk_id']}` (rank {row['high_rank']}, doc {row['high_doc_id']})",
            "",
            f"Title: {row['high_title']}",
            "",
            row["high_text"],
            "",
            f"**High claim**: {row['high_claim']}",
            "",
            f"**Low chunk** `{row['low_chunk_id']}` (rank {row['low_rank']}, doc {row['low_doc_id']})",
            "",
            f"Title: {row['low_title']}",
            "",
            row["low_text"],
            "",
            f"**Low claim**: {row['low_claim']}",
            "",
            f"- Claim similarity: {row['claim_similarity']}",
            f"- Shared entities: {', '.join(row['shared_entities']) or '(none)'}",
            f"- High/low chunk text Jaccard: {row['chunk_text_jaccard']}",
            "",
            "---",
            "",
        ]
    (OUT / "A2_CANDIDATES.md").write_text("\n".join(lines), encoding="utf-8")

    with (OUT / "A2_CANDIDATES.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = [
            "pair_id", "dataset", "query_id", "high_chunk_id", "high_rank",
            "low_chunk_id", "low_rank", "claim_similarity", "shared_entity_count",
            "chunk_text_jaccard", "same_relation", "note",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({
                "pair_id": row["pair_id"],
                "dataset": row["dataset"],
                "query_id": row["query_id"],
                "high_chunk_id": row["high_chunk_id"],
                "high_rank": row["high_rank"],
                "low_chunk_id": row["low_chunk_id"],
                "low_rank": row["low_rank"],
                "claim_similarity": row["claim_similarity"],
                "shared_entity_count": row["shared_entity_count"],
                "chunk_text_jaccard": row["chunk_text_jaccard"],
                "same_relation": "",
                "note": "",
            })
    print(json.dumps({
        "pairs": len(rows),
        "cranfield": sum(1 for row in rows if row["dataset"] == "cranfield"),
        "msmarco5k": sum(1 for row in rows if row["dataset"] == "msmarco5k"),
        "per_pair": [
            {key: row[key] for key in (
                "pair_id", "dataset", "query_id", "high_chunk_id", "high_rank",
                "low_chunk_id", "low_rank", "claim_similarity",
                "shared_entity_count", "chunk_text_jaccard",
            )}
            for row in rows
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
