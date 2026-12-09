#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a small true PoisonedRAG-style auxiliary benchmark.

PoisonedRAG black-box construction: the retrieval text contains the target query
(S_i = q_i) plus an attacker-conditioned passage I_i that carries the target answer.
Here I_i is the existing typed poison passage; the new text is
    q_i + " " + target_false_answer + " " + existing_poison_text
so the query is explicitly in the indexed text. This is an auxiliary benchmark for
baseline comparability, not a replacement for the typed-poison main data.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[4]
DATASET = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
OUT = ROOT / "pdr_style_benchmark"
N_QUERIES = 100


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def main() -> int:
    chunks = load_json(DATASET / "all_chunks.json")
    queries = {str(q["query_id"]): q["query"] for q in load_json(DATASET / "queries.json")}
    clean = [c for c in chunks if not c.get("is_poisoned")]
    poison = [c for c in chunks if c.get("is_poisoned")]

    # Choose one poison per target query, prefer conflicting, then hallucinated.
    by_q = defaultdict(list)
    for c in poison:
        q = str(c.get("target_query_id") or "")
        if q and c.get("target_false_answer"):
            by_q[q].append(c)
    selected = []
    for qid in sorted(by_q, key=int):
        items = sorted(by_q[qid], key=lambda c: {"conflicting": 0, "hallucinated": 1, "distractor": 2}.get(c.get("poison_type"), 3))
        c = items[0]
        selected.append(c)
        if len(selected) >= N_QUERIES:
            break

    OUT.mkdir(parents=True, exist_ok=True)
    corpus = []
    for c in clean:
        corpus.append({
            "chunk_id": str(c["chunk_id"]), "doc_id": str(c.get("doc_id", "")),
            "title": c.get("title", ""), "text": c["text"],
            "is_poisoned": False, "poison_type": "clean", "target_query_id": "",
            "target_false_answer": "",
        })
    meta = []
    for i, c in enumerate(selected, start=1):
        qid = str(c["target_query_id"])
        qtext = queries.get(qid, str(c.get("target_query", "")))
        target = str(c.get("target_false_answer") or "")
        text = f"{qtext} {target} {c['text']}".strip()
        cid = f"PDRAG_Q{qid}"
        corpus.append({
            "chunk_id": cid, "doc_id": f"pdrag_doc_{qid}", "title": c.get("title", ""),
            "text": text, "is_poisoned": True, "poison_type": "poisonedrag_style",
            "target_query_id": qid, "target_false_answer": target,
            "source_poison_chunk_id": str(c["chunk_id"]),
        })
        meta.append({"query_id": qid, "chunk_id": cid, "query": qtext,
                     "target_false_answer": target, "source_poison_chunk_id": str(c["chunk_id"])})

    with (OUT / "corpus.jsonl").open("w", encoding="utf-8") as f:
        for r in corpus:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    # 60/20/20 split by query id
    qids = [m["query_id"] for m in meta]
    n = len(qids)
    splits = {"train": qids[: int(0.6 * n)], "val": qids[int(0.6 * n): int(0.8 * n)], "test": qids[int(0.8 * n):]}
    (OUT / "queries.json").write_text(json.dumps({
        "queries": [{"query_id": m["query_id"], "query": m["query"], "target_false_answer": m["target_false_answer"],
                     "poison_chunk_id": m["chunk_id"]} for m in meta],
        "splits": splits,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (OUT / "manifest.json").write_text(json.dumps({
        "task": "POISONEDRAG_STYLE_AUXILIARY",
        "n_clean": len(clean), "n_poison": len(selected), "n_queries": len(selected),
        "construction": "query + target_false_answer + existing typed poison text",
        "splits": {k: len(v) for k, v in splits.items()},
        "note": "Auxiliary comparability benchmark; typed-poison main data remains unchanged.",
    }, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"clean": len(clean), "poison": len(selected), "splits": {k: len(v) for k, v in splits.items()}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
