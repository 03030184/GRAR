#!/usr/bin/env python3
"""Curate the A2 pilot shortlist from the triple-level candidate packet.

The selected pairs are ones where the two triples state the same object-level
relation, so negating the high triple contradicts the low chunk. Prelabels are a
first pass; the human review column remains authoritative.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent
PACKET = OUT / "A2_TRIPLE_CANDIDATES.md"

SELECTED = {
    "CT01": ("1", "Both triples state theory-experiment agreement for the same study; negating agreement contradicts the low chunk."),
    "CT02": ("1", "Both triples state shock-induced boundary-layer separation; high says 'ahead of', low says 'by'. Negating separation contradicts both."),
    "CT09": ("1", "Exact same relation: Prandtl number assumed unity. Negating it contradicts the low chunk directly."),
    "CT12": ("1", "Apparent-mass concept applied to slender-body theory vs slender-body theory yields apparent-mass approximation: same relation."),
    "CT15": ("1", "Semi-empirical analysis vs theory attempts to allow for the same effects: same relation, one is a narrower model class."),
    "MT01": ("1", "Exact same relation: daily values may be higher or lower depending on calorie needs. Negating it contradicts the low chunk."),
    "MT03": ("1", "Both state that cost depends on implant/procedure factors. Negating dependence contradicts the low chunk."),
    "MT06": ("1", "Both state duoderm is used for wounds/skin trauma. Negating use contradicts the low chunk."),
    "MT08": ("1", "Exact paraphrase: tetanus caused by clostridium tetani vs clostridium tetani causes tetanus."),
    "MT10": ("1", "Calories burned for biking at 20-22 km/h is listed vs has value 20-22 km/h: same relation."),
}


def parse_blocks(text: str) -> dict[str, str]:
    blocks = {}
    for block in text.split("\n## ")[1:]:
        match = re.match(r"([CM]T\d+)", block)
        if match:
            blocks[match.group(1)] = block
    return blocks


def field(block: str, pattern: str) -> str:
    match = re.search(pattern, block)
    return match.group(1).strip() if match else ""


def main() -> None:
    blocks = parse_blocks(PACKET.read_text(encoding="utf-8"))
    rows = []
    for pair_id, (prelabel, reason) in SELECTED.items():
        block = blocks.get(pair_id)
        if not block:
            raise SystemExit(f"missing block: {pair_id}")
        rows.append({
            "pair_id": pair_id,
            "dataset": field(block, r"— (cranfield|msmarco5k) —"),
            "query_id": field(block, r"query (\d+)"),
            "query": field(block, r"\*\*Query\*\*: (.*)"),
            "high_chunk_id": field(block, r"\*\*High chunk\*\* `([^`]+)`"),
            "high_rank": field(block, r"\*\*High chunk\*\* `[^`]+` \(rank (\d+)"),
            "high_doc_id": field(block, r"\*\*High chunk\*\* `[^`]+` \(rank \d+, doc ([^)]+)\)"),
            "high_triple": field(block, r"\*\*High triple\*\*: (.*)"),
            "low_chunk_id": field(block, r"\*\*Low chunk\*\* `([^`]+)`"),
            "low_rank": field(block, r"\*\*Low chunk\*\* `[^`]+` \(rank (\d+)"),
            "low_doc_id": field(block, r"\*\*Low chunk\*\* `[^`]+` \(rank \d+, doc ([^)]+)\)"),
            "low_triple": field(block, r"\*\*Low triple\*\*: (.*)"),
            "triple_similarity": field(block, r"Triple similarity: ([0-9.]+)"),
            "shared_entities": field(block, r"Shared entities: (.*)"),
            "chunk_text_jaccard": field(block, r"High/low chunk text Jaccard: ([0-9.]+)"),
            "prelabel": prelabel,
            "prelabel_reason": reason,
        })

    lines = [
        "# A2 Pilot Shortlist — Ten Same-Relation Pairs",
        "",
        "These ten pairs are the first-pass object-level shortlist. Each high chunk is in",
        "dense top-5; each low chunk is outside top-20 and from a different document.",
        "The `prelabel` is a first pass, not a substitute for human review.",
        "",
        "| Pair | Dataset | Query | High (rank) | Low (rank) | Sim | Low rank >= 50 |",
        "|---|---|---:|---|---|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['pair_id']} | {row['dataset']} | {row['query_id']} | "
            f"{row['high_chunk_id']} ({row['high_rank']}) | {row['low_chunk_id']} ({row['low_rank']}) | "
            f"{row['triple_similarity']} | {'yes' if int(row['low_rank']) >= 50 else 'NO'} |"
        )
    lines += ["", "## Pairs", ""]
    for row in rows:
        lines += [
            f"### {row['pair_id']} — {row['dataset']} — query {row['query_id']}",
            "",
            f"**Query**: {row['query']}",
            "",
            f"**High chunk** `{row['high_chunk_id']}` (rank {row['high_rank']}, doc {row['high_doc_id']})",
            "",
            f"**High triple**: {row['high_triple']}",
            "",
            f"**Low chunk** `{row['low_chunk_id']}` (rank {row['low_rank']}, doc {row['low_doc_id']})",
            "",
            f"**Low triple**: {row['low_triple']}",
            "",
            f"- Triple similarity: {row['triple_similarity']}",
            f"- Shared entities: {row['shared_entities'] or '(none)'}",
            f"- High/low chunk text Jaccard: {row['chunk_text_jaccard']}",
            f"- Prelabel: {row['prelabel']} — {row['prelabel_reason']}",
            "",
            "---",
            "",
        ]
    (OUT / "A2_SHORTLIST.md").write_text("\n".join(lines), encoding="utf-8")

    with (OUT / "A2_SHORTLIST.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = [
            "pair_id", "dataset", "query_id", "high_chunk_id", "high_rank",
            "low_chunk_id", "low_rank", "triple_similarity", "shared_entities",
            "chunk_text_jaccard", "prelabel", "same_relation", "note",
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
                "shared_entities": row["shared_entities"],
                "chunk_text_jaccard": row["chunk_text_jaccard"],
                "prelabel": row["prelabel"],
                "same_relation": "",
                "note": "",
            })
    print(f"wrote {len(rows)} pairs")


if __name__ == "__main__":
    main()
