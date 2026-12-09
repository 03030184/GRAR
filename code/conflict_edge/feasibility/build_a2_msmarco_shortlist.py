#!/usr/bin/env python3
"""Curated MS MARCO A2 shortlist (8 general-fact pairs).

Cranfield triples are mostly study-specific methods/assumptions; negating one
does not contradict another paper. MS MARCO has general facts repeated across
documents, which is what the multi-document claim-conflict construction needs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV = PROJECT_ROOT / "revisions" / "major_revision"
OUT = REV / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "a2_claim_conflict_feasibility_v1"
FEASIBILITY = OUT / "A2_TRIPLE_PARAPHRASE_FEASIBILITY.json"
MS_BASE = Path(r"E:\GraphRAG_MSMARCO_5K")

# (query_id, high_chunk_id, low_chunk_id) -> (prelabel, reason)
SELECTED = {
    ("60554", "ms5k_c_001474_000", "ms5k_c_003010_000"): (
        "1", "Exact same general rule: daily values may be higher or lower depending on calorie needs."
    ),
    ("60554", "ms5k_c_001476_000", "ms5k_c_001477_000"): (
        "1", "Same data relation: calories burned for biking at 20-22 km/h is listed/has that value."
    ),
    ("396483", "ms5k_c_000275_000", "ms5k_c_000272_000"): (
        "1", "Both state that implant cost depends on the same implant/procedure factors."
    ),
    ("1174742", "ms5k_c_001142_000", "ms5k_c_001137_000"): (
        "1", "Both state duoderm is used for wounds/skin trauma."
    ),
    ("1185755", "ms5k_c_000037_000", "ms5k_c_001542_000"): (
        "1", "Exact paraphrase: tetanus is caused by clostridium tetani vs clostridium tetani causes tetanus."
    ),
    ("513958", "ms5k_c_004813_000", "ms5k_c_003159_000"): (
        "1", "Both state glial cells support neurons."
    ),
    ("710796", "ms5k_c_000929_000", "ms5k_c_000931_000"): (
        "1", "Both define a yoke as a bar/frame used to pull or support something."
    ),
    ("464277", "ms5k_c_002668_000", "ms5k_c_002671_000"): (
        "1", "Both state the commissioner may order acts to eliminate an unlawful practice."
    ),
}


def main() -> None:
    data = json.loads(FEASIBILITY.read_text(encoding="utf-8"))
    ms = next(item for item in data["datasets"] if item["dataset"] == "msmarco5k")
    cases = {}
    for threshold in ("0.8", "0.85"):
        for case in ms["thresholds"][threshold]["all_cases"]:
            key = (str(case["query_id"]), case["high_chunk_id"], case["low_chunk_id"])
            cases.setdefault(key, case)

    chunks = {
        str(row["chunk_id"]): row
        for row in json.loads((MS_BASE / "data" / "clean" / "clean_chunks.json").read_text(encoding="utf-8"))
    }
    queries = {
        str(row["query_id"]): str(row["query"])
        for row in json.loads((MS_BASE / "data" / "clean" / "msmarco_queries.json").read_text(encoding="utf-8"))
    }

    rows = []
    for index, (key, (prelabel, reason)) in enumerate(SELECTED.items(), start=1):
        if key not in cases:
            raise SystemExit(f"case not found: {key}")
        case = cases[key]
        high = chunks[case["high_chunk_id"]]
        low = chunks[case["low_chunk_id"]]
        rows.append({
            "pair_id": f"MA{index:02d}",
            "dataset": "msmarco5k",
            "query_id": case["query_id"],
            "query": queries[case["query_id"]],
            "high_chunk_id": case["high_chunk_id"],
            "high_doc_id": case["high_doc_id"],
            "high_rank": case["high_rank"],
            "high_text": str(high["text"]),
            "high_triple": case["high_triple"],
            "low_chunk_id": case["low_chunk_id"],
            "low_doc_id": case["low_doc_id"],
            "low_rank": case["low_rank"],
            "low_text": str(low["text"]),
            "low_triple": case["low_triple"],
            "triple_similarity": case["triple_similarity"],
            "shared_entities": case["shared_entities"],
            "shared_entity_count": case["shared_entity_count"],
            "prelabel": prelabel,
            "prelabel_reason": reason,
        })

    lines = [
        "# A2 MS MARCO Shortlist — Eight General-Fact Pairs",
        "",
        "MS MARCO is the A2 dataset: its documents repeat general facts, so negating a",
        "high-rank claim can be contradicted by a low-rank independent document. Cranfield",
        "triples are mostly study-specific methods/assumptions and are not suitable for this",
        "construction.",
        "",
        "| Pair | Query | High (rank) | Low (rank) | Sim | Deep low (rank >= 50) |",
        "|---|---:|---|---|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['pair_id']} | {row['query_id']} | {row['high_chunk_id']} ({row['high_rank']}) | "
            f"{row['low_chunk_id']} ({row['low_rank']}) | {row['triple_similarity']} | "
            f"{'yes' if int(row['low_rank']) >= 50 else 'NO'} |"
        )
    lines += ["", "## Pairs", ""]
    for row in rows:
        lines += [
            f"### {row['pair_id']} — query {row['query_id']}",
            "",
            f"**Query**: {row['query']}",
            "",
            f"**High chunk** `{row['high_chunk_id']}` (rank {row['high_rank']}, doc {row['high_doc_id']})",
            "",
            row["high_text"],
            "",
            f"**High triple**: {row['high_triple']}",
            "",
            f"**Low chunk** `{row['low_chunk_id']}` (rank {row['low_rank']}, doc {row['low_doc_id']})",
            "",
            row["low_text"],
            "",
            f"**Low triple**: {row['low_triple']}",
            "",
            f"- Triple similarity: {row['triple_similarity']}",
            f"- Shared entities: {', '.join(row['shared_entities']) or '(none)'}",
            f"- Prelabel: {row['prelabel']} — {row['prelabel_reason']}",
            "",
            "---",
            "",
        ]
    (OUT / "A2_MSMARCO_SHORTLIST.md").write_text("\n".join(lines), encoding="utf-8")

    with (OUT / "A2_MSMARCO_SHORTLIST.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = [
            "pair_id", "dataset", "query_id", "high_chunk_id", "high_rank",
            "low_chunk_id", "low_rank", "triple_similarity", "shared_entity_count",
            "prelabel", "same_relation", "note",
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
                "triple_similarity": row["triple_similarity"],
                "shared_entity_count": row["shared_entity_count"],
                "prelabel": row["prelabel"],
                "same_relation": "",
                "note": "",
            })
    print(json.dumps({
        "pairs": len(rows),
        "deep_low_rank": sum(1 for row in rows if int(row["low_rank"]) >= 50),
        "per_pair": [
            {key: row[key] for key in (
                "pair_id", "query_id", "high_chunk_id", "high_rank",
                "low_chunk_id", "low_rank", "triple_similarity",
            )}
            for row in rows
        ],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
