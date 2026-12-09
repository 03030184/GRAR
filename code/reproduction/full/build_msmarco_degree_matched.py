# -*- coding: utf-8 -*-
"""Degree-matched MS MARCO text-structure control.

Poison chunks have exactly one claim and one triple; clean chunks average ~1.8.
To test whether the text-structure result is just that degree signature, keep at
most one HAS_CLAIM and one HAS_TRIPLE edge per chunk (both classes), then retrain.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_ROOT = HERE / "msmarco" / "kg_text_struct"
OUT_ROOT = HERE / "msmarco" / "kg_text_struct_matched"
RATES = ["poison_rate_01", "poison_rate_05", "poison_rate_10", "poison_rate_20", "poison_rate_30"]
NORMALIZE = {"HAS_CLAIM", "HAS_TRIPLE"}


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
        ef, erows = read_csv(src / "edges.csv")
        chunk_ids = {r["node_id"] for r in nrows if r.get("node_type") == "Chunk"}
        seen = set()
        kept = []
        dropped = 0
        for e in erows:
            et = e.get("edge_type", "")
            if et in NORMALIZE and e.get("source_id") in chunk_ids:
                key = (e["source_id"], et)
                if key in seen:
                    dropped += 1
                    continue
                seen.add(key)
            kept.append(e)
        write_csv(dst / "nodes.csv", nf, nrows)
        write_csv(dst / "edges.csv", ef, kept)
        print(f"{rate}: edges {len(erows)} -> {len(kept)} (degree-normalized {dropped})")


if __name__ == "__main__":
    main()
