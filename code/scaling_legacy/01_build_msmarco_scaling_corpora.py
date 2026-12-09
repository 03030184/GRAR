#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01_build_msmarco_scaling_corpora.py

Build the S (25K) and L (50K) clean MS MARCO corpora for the TJSC system
performance experiment (Package D of the revision checklist).

Sampling rule is IDENTICAL to the existing MS MARCO-5K subset builder
(E:/GraphRAG_MSMARCO_5K/data/raw/01_build_msmarco_5k_subset.py): iterate the
train parquet shards in order, normalize text, dedupe by md5 hash, collect
unique passages until the target size. Because the rule and iteration order are
the same, the resulting 25K corpus is a strict superset of the 5K subset and the
50K corpus is a strict superset of the 25K corpus, making the three scale tiers
directly comparable. Tier 1 (5K) reuses the existing MS MARCO-5K clean chunks;
only tiers 2/3 are built here.

Outputs (scaling/corpora/):
  clean_chunks_25k.json / clean_chunks_50k.json  (same schema as MS MARCO-5K clean chunks)
  target_queries.json   (300 evaluation queries copied from the MS MARCO project)
  manifest.json

Usage:
  python scaling/01_build_msmarco_scaling_corpora.py
"""

import hashlib
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MSMARCO_DIR = Path(r"E:\ms_marco")
TRAIN_FILES = [MSMARCO_DIR / f"train-{i:05d}-of-00007.parquet" for i in range(7)]
MSMARCO_PROJECT = Path(r"E:\GraphRAG_MSMARCO_5K")
OUT_DIR = PROJECT_ROOT / "scaling" / "corpora"

TIERS = {"25k": 25_000, "50k": 50_000}


def save_json(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)


def normalize_text(text):
    return " ".join(str(text).replace("\n", " ").replace("\r", " ").split())


def text_hash(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    max_n = max(TIERS.values())

    chunks_50k = []
    seen_hashes = set()
    doc_counter = 0

    for file in TRAIN_FILES:
        if len(chunks_50k) >= max_n:
            break
        if not file.exists():
            raise FileNotFoundError(f"Missing MS MARCO parquet file: {file}")
        print(f"Scanning: {file.name} (collected {len(chunks_50k)}/{max_n})")
        df = pd.read_parquet(file)
        for _, row in df.iterrows():
            if len(chunks_50k) >= max_n:
                break
            query_id = str(row["query_id"])
            query_text = normalize_text(row["query"])
            if not query_text:
                continue
            passages = row["passages"]
            for idx, text in enumerate(passages["passage_text"]):
                text = normalize_text(text)
                if not text:
                    continue
                h = text_hash(text)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                doc_counter += 1
                chunks_50k.append({
                    "chunk_id": f"ms_scaling_c_{doc_counter:06d}_000",
                    "doc_id": f"ms_scaling_doc_{doc_counter:06d}",
                    "title": f"MS MARCO scaling passage {doc_counter}",
                    "text": text,
                    "full_text": text,
                    "source": "clean",
                    "label": 0,
                    "is_poisoned": False,
                    "provider_id": "benign_provider",
                    "original_query_id": query_id,
                    "original_passage_index": int(idx),
                    "is_selected": int(passages["is_selected"][idx]),
                    "content_hash": h,
                })
                if len(chunks_50k) >= max_n:
                    break

    if len(chunks_50k) < max_n:
        raise RuntimeError(f"Only collected {len(chunks_50k)}/{max_n} unique passages")

    # Tier 2 (25K) is a prefix of tier 3 (50K): same sampling order, strictly nested.
    chunks_25k = chunks_50k[:TIERS["25k"]]

    for name, data in [("25k", chunks_25k), ("50k", chunks_50k)]:
        out = OUT_DIR / f"clean_chunks_{name}.json"
        save_json(data, out)
        print(f"[OK] {name}: {len(data)} chunks -> {out}")

    # Copy the 300 evaluation queries from the MS MARCO project (same queries as the main experiments).
    tq_src = MSMARCO_PROJECT / "data" / "clean" / "target_queries.json"
    if tq_src.exists():
        tq = json.load(open(tq_src, encoding="utf-8"))
        save_json(tq, OUT_DIR / "target_queries.json")
        print(f"[OK] target queries: {len(tq)} from {tq_src}")
    else:
        print(f"[WARN] target_queries.json not found at {tq_src}")

    manifest = {
        "tier1_5k": {"source": str(MSMARCO_PROJECT / "data" / "clean" / "clean_chunks.json"),
                     "num_chunks": 5000, "note": "reused from MS MARCO-5K project"},
        "tier2_25k": {"file": "clean_chunks_25k.json", "num_chunks": len(chunks_25k)},
        "tier3_50k": {"file": "clean_chunks_50k.json", "num_chunks": len(chunks_50k)},
        "sampling_rule": "ordered pass over train parquets, md5 dedup, prefix nesting",
        "nested": "5K subset <= 25K <= 50K (25K/50K are strict supersets of the 5K subset)",
    }
    save_json(manifest, OUT_DIR / "manifest.json")
    print(f"[OK] manifest -> {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
