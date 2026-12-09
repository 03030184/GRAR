#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a 500K MS MARCO corpus as a strict extension of the 100K tier (JSONL)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
MSMARCO = Path(r"E:/ms_marco")
OUT = HERE / "clean_chunks_500k.jsonl"
EXISTING_100K = HERE / "clean_chunks_100k.json"
TARGET = 500_000


def norm(t):
    return " ".join(str(t).replace("\n", " ").replace("\r", " ").split())


def h(t):
    return hashlib.md5(t.encode("utf-8")).hexdigest()[:12]


def main():
    seen = set()
    n = 0
    with OUT.open("w", encoding="utf-8") as f:
        for shard in range(7):
            if n >= TARGET:
                break
            p = MSMARCO / f"train-{shard:05d}-of-00007.parquet"
            if not p.exists():
                raise FileNotFoundError(p)
            print("scan", p.name, "collected", n, flush=True)
            df = pd.read_parquet(p)
            for _, row in df.iterrows():
                if n >= TARGET:
                    break
                qid = str(row["query_id"])
                passages = row["passages"]
                for idx, text in enumerate(passages["passage_text"]):
                    text = norm(text)
                    if not text:
                        continue
                    hh = h(text)
                    if hh in seen:
                        continue
                    seen.add(hh)
                    n += 1
                    rec = {
                        "chunk_id": f"ms_scaling_c_{n:06d}_000",
                        "doc_id": f"ms_scaling_doc_{n:06d}",
                        "text": text,
                        "content_hash": hh,
                        "original_query_id": qid,
                        "original_passage_index": int(idx),
                    }
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if n >= TARGET:
                        break
    print("wrote", OUT, n)
    # Verify 100K prefix against the existing 100K JSON (chunk_id + content_hash).
    old = json.load(open(EXISTING_100K, encoding="utf-8"))
    bad = 0
    with OUT.open(encoding="utf-8") as f:
        for i in range(100_000):
            rec = json.loads(next(f))
            if rec["chunk_id"] != old[i]["chunk_id"] or rec["content_hash"] != old[i].get("content_hash"):
                bad += 1
    print("100K prefix mismatches:", bad)
    if bad:
        raise SystemExit("500K corpus is not a strict extension of 100K")


if __name__ == "__main__":
    main()
