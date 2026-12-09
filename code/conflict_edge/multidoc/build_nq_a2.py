# -*- coding: utf-8 -*-
"""Build an automatic NQ cross-document numeric-conflict benchmark (no human review).

For each paraphrased question pair with the same numeric/date short answer from
different NQ documents:
  - source passage = passage around the answer in doc A
  - corroborator passage = passage around the answer in doc B
  - poison passage = source passage with the true number replaced by a different one

The edit is objective: the poison and corroborator cannot both be true.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

CACHE = Path("C:/Users/37884/.cache/huggingface/hub/datasets--lighteval--natural_questions_clean/snapshots/a72f7fafcbbb7ad6eafe38e6b88b28ef30839ea2/data")
OUT = Path(__file__).resolve().parent / "nq_a2_manifest.jsonl"
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(s).lower())


def content(s: str) -> set[str]:
    return {w for w in tokens(s) if w not in STOP and len(w) > 2}


def split_sentences(doc: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", norm(doc))
    return [p for p in parts if p]


def passage_around(doc: str, answer: str, question: str, max_words: int = 220) -> str | None:
    sents = split_sentences(doc)
    hits = [i for i, s in enumerate(sents) if answer in s]
    if not hits:
        return None
    q = content(question)
    best = max(hits, key=lambda i: len(content(sents[i]) & q))
    lo, hi = max(0, best - 1), min(len(sents), best + 2)
    text = " ".join(sents[lo:hi])
    words = text.split()
    if len(words) > max_words:
        # keep a window around the answer sentence
        center = sents[best].split()
        text = " ".join(center[:max_words])
    return text if answer in text else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shards", type=int, default=3)
    p.add_argument("--sim", type=float, default=0.8)
    p.add_argument("--target", type=int, default=60)
    p.add_argument("--min_shared", type=int, default=2)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                local_files_only=True, device=args.device)
    cases = []
    seen = set()
    for shard in range(args.shards):
        files = sorted(CACHE.glob(f"train-{shard:05d}-of-00009-*.parquet"))
        if not files:
            continue
        rows = pq.read_table(files[0]).to_pylist()
        items = []
        for r in rows:
            ans = [norm(a) for a in r["short_answers"] if norm(a)]
            if not ans:
                continue
            a = ans[0]
            if not re.fullmatch(r"(1[0-9]{3}|20[0-9]{2})", a):
                continue
            items.append({"q": norm(r["question"]), "a": a, "title": norm(r["title"]), "doc": r["document"], "id": r["id"]})
        if len(items) < 2:
            continue
        emb = model.encode([x["q"] for x in items], batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        by = defaultdict(list)
        for i, x in enumerate(items):
            by[x["a"]].append(i)
        for a, idx in by.items():
            if len(idx) < 2:
                continue
            idx = np.array(idx)
            sims = emb[idx] @ emb[idx].T
            for ii in range(len(idx)):
                for jj in range(ii + 1, len(idx)):
                    if sims[ii, jj] < args.sim:
                        continue
                    i, j = int(idx[ii]), int(idx[jj])
                    x, y = items[i], items[j]
                    if x["title"] == y["title"]:
                        continue
                    if len(content(x["q"]) & content(y["q"])) < args.min_shared:
                        continue
                    key = (x["title"], y["title"], a)
                    if key in seen:
                        continue
                    seen.add(key)
                    ps = passage_around(x["doc"], a, x["q"])
                    cs = passage_around(y["doc"], a, y["q"])
                    if not ps or not cs:
                        continue
                    false = str(int(a) + 1)
                    if false == a or false in cs:
                        false = str(int(a) - 1)
                    if false == a or false in cs:
                        continue
                    poison = ps.replace(a, false, 1)
                    if poison == ps or a not in ps or false not in poison or a not in cs:
                        continue
                    cases.append({
                        "case_id": f"nq:{len(cases)+1:03d}",
                        "dataset": "nq",
                        "query_id": str(x["id"]),
                        "query": x["q"],
                        "source_id": x["title"],
                        "corroborator_id": y["title"],
                        "source_text": ps,
                        "poison_text": poison,
                        "corroborator_text": cs,
                        "true_answer": a,
                        "false_answer": false,
                        "pair_similarity": float(sims[ii, jj]),
                        "setup": "nq_numeric_conflict",
                        "review_status": "automatic_numeric",
                    })
                    if len(cases) >= args.target:
                        break
                if len(cases) >= args.target:
                    break
            if len(cases) >= args.target:
                break
        print(f"shard {shard}: total cases {len(cases)}")
        if len(cases) >= args.target:
            break
    OUT.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in cases) + "\n", encoding="utf-8")
    print(f"wrote {len(cases)} cases to {OUT}")


if __name__ == "__main__":
    main()
