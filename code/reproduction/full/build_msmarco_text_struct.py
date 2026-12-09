# -*- coding: utf-8 -*-
"""Build a text-structure-only MS MARCO KG.

Keep only edges that can be derived from chunk/claim/triple text:
SEMANTIC_SIMILAR, HAS_CLAIM, HAS_TRIPLE, SUBJECT, OBJECT, SUPPORTED_BY.
Drop provider (UPLOADS), MENTIONS, candidate retrieval, target labels, document
containment, and all poison-construction relations. This isolates the
claim/triple graph from provenance and retrieval metadata.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

SRC_ROOT = Path("E:/GraphRAG_MSMARCO_5K/robustness/kg_qwen_v2")
OUT_ROOT = Path(__file__).resolve().parent / "msmarco" / "kg_text_struct"
RATES = ["poison_rate_01", "poison_rate_05", "poison_rate_10", "poison_rate_20", "poison_rate_30"]
KEEP = {
    "SEMANTIC_SIMILAR", "REV_SEMANTIC_SIMILAR",
    "HAS_CLAIM", "REV_HAS_CLAIM",
    "HAS_TRIPLE", "REV_HAS_TRIPLE",
    "SUBJECT", "REV_SUBJECT",
    "OBJECT", "REV_OBJECT",
    "SUPPORTED_BY", "REV_SUPPORTED_BY",
}


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rates", nargs="*", default=RATES)
    args = p.parse_args()
    for rate in args.rates:
        src = SRC_ROOT / rate
        dst = OUT_ROOT / rate
        nf, nrows = read_csv(src / "nodes.csv")
        write_csv(dst / "nodes.csv", nf, nrows)
        ef, erows = read_csv(src / "edges.csv")
        kept = [e for e in erows if e.get("edge_type") in KEEP]
        write_csv(dst / "edges.csv", ef, kept)
        print(f"{rate}: edges {len(erows)} -> {len(kept)}")


if __name__ == "__main__":
    main()
