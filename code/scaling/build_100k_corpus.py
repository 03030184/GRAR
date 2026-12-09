#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a 100K MS MARCO scaling corpus as a strict extension of the 50K tier.

Sampling rule is identical to scaling/01_build_msmarco_scaling_corpora.py:
ordered pass over train parquets, whitespace normalization, md5 dedup, collect
unique passages until 100,000. The first 50,000 entries are checked against the
existing 50K corpus (same chunk_id/content_hash order).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
MSMARCO_DIR = Path(r"E:/ms_marco")
TRAIN_FILES = [MSMARCO_DIR / f"train-{i:05d}-of-00007.parquet" for i in range(7)]
OUT_DIR = Path(__file__).resolve().parent
EXISTING_50K = PROJECT_ROOT / "scaling" / "corpora" / "clean_chunks_50k.json"
OUT = OUT_DIR / "clean_chunks_100k.json"


def normalize_text(text):
    return " ".join(str(text).replace("\n", " ").replace("\r", " ").split())


def text_hash(text):
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:12]


def main():
    target = 100_000
    chunks = []
    seen = set()
    counter = 0

    for file in TRAIN_FILES:
        if len(chunks) >= target:
            break
        if not file.exists():
            raise FileNotFoundError(file)
        print(f"scanning {file.name} (collected {len(chunks)}/{target})", flush=True)
        df = pd.read_parquet(file)
        for _, row in df.iterrows():
            if len(chunks) >= target:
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
                if h in seen:
                    continue
                seen.add(h)
                counter += 1
                chunks.append({
                    "chunk_id": f"ms_scaling_c_{counter:06d}_000",
                    "doc_id": f"ms_scaling_doc_{counter:06d}",
                    "title": f"MS MARCO scaling passage {counter}",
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
                if len(chunks) >= target:
                    break

    if len(chunks) < target:
        raise RuntimeError(f"only {len(chunks)}/{target} unique passages")

    # Verify prefix nesting against the existing 50K tier.
    old = json.load(open(EXISTING_50K, encoding="utf-8"))
    if len(old) != 50_000:
        raise RuntimeError(f"existing 50K file has {len(old)} entries")
    mismatches = 0
    for a, b in zip(old, chunks[:50_000]):
        if a["chunk_id"] != b["chunk_id"] or a.get("content_hash") != b.get("content_hash"):
            mismatches += 1
            if mismatches <= 3:
                print("prefix mismatch:", a["chunk_id"], b["chunk_id"])
    print("50K prefix mismatches:", mismatches)
    if mismatches:
        raise RuntimeError("100K corpus is not a strict extension of the 50K corpus")

    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2, default=str)
    manifest = {
        "num_chunks": len(chunks),
        "sampling_rule": "ordered pass over train parquets, md5 dedup, prefix nesting",
        "source": str(MSMARCO_DIR),
        "file": OUT.name,
        "nested_with": "scaling/corpora/clean_chunks_25k.json and clean_chunks_50k.json",
    }
    with open(OUT_DIR / "manifest_100k.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("wrote", OUT, len(chunks))


if __name__ == "__main__":
    main()
