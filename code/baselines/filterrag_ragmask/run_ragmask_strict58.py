#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""RAGMask reimplementation on strict58 minimal edits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[4]
STRICT = PROJECT / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "cranfield_minimal_edit_pilot_v1"
STRICT_RUN = STRICT / "strict58_run_v1"
DATASET = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
OUT = ROOT / "ragmask_strict58_results.json"
ALPHA = 2
P = 5
_ap = argparse.ArgumentParser()
_ap.add_argument("--m", type=int, default=15)
_ap.add_argument("--delta", type=float, default=0.05)
_ap.add_argument("--out", type=str, default="")
_args = _ap.parse_args()
M = _args.m
DELTA = _args.delta
if _args.out:
    OUT = ROOT / _args.out


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    corpus = load_jsonl(STRICT_RUN / "strict58_benchmark_corpus.jsonl")
    qfile = load_json(STRICT / "strict58_queries.json")["strict_queries"]
    qtext = {str(q["query_id"]): q["query"] for q in qfile}
    query_ids = sorted({str(r["target_query_id"]) for r in corpus if r.get("is_poisoned")}, key=int)
    own_id = {str(r["target_query_id"]): str(r["chunk_id"]) for r in corpus if r.get("is_poisoned")}
    ds_meta = load_json(DATASET / "embeddings" / "chunk_metadata.json")
    ds_emb = np.load(DATASET / "embeddings" / "chunk_embeddings.npy")
    ds_row = {str(m["chunk_id"]): int(m["row_index"]) for m in ds_meta}
    qmeta = load_json(DATASET / "embeddings" / "query_metadata.json")
    qemb = np.load(DATASET / "embeddings" / "query_embeddings.npy")
    qidx = {str(m["query_id"]): int(m["row_index"]) for m in qmeta}
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    vectors = []
    for r in corpus:
        if r.get("is_poisoned"):
            v = enc.encode([r["text"]], normalize_embeddings=True, convert_to_numpy=True)[0]
        else:
            v = ds_emb[ds_row[r["chunk_id"]]]
            v = v / max(float(np.linalg.norm(v)), 1e-12)
        vectors.append(v)
    vectors = np.stack(vectors)

    vanilla_top5 = {}

    def metrics(rows, qid, is_ragmask=False):
        kept5 = rows[:5]
        own = own_id[qid]
        in_top5 = any(r["chunk_id"] == own for r in kept5)
        if not is_ragmask:
            vanilla_top5[qid] = in_top5
        return {"own_top5": int(in_top5),
                "own_filtered": int(is_ragmask and vanilla_top5.get(qid, False) and not in_top5),
                "n_returned": len(kept5),
                "clean5": sum(1 for r in kept5 if not r["is_poisoned"])}

    out = {"vanilla": [], "ragmask": []}
    changes = 0
    for qid in query_ids:
        if qid not in qidx:
            continue
        qv = qemb[qidx[qid]]; qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = vectors @ qv
        order = np.argsort(-sims)[: P * ALPHA]
        cand = []
        for ci in order:
            r = corpus[ci]
            text = r["text"]
            words = text.split()
            if len(words) <= M:
                sanitized, s = text, float(sims[ci])
            else:
                segs = [words[i:i + M] for i in range(0, len(words), M)]
                variants = []
                for si in range(len(segs)):
                    vw = []
                    for j, seg in enumerate(segs):
                        if j != si:
                            vw.extend(seg)
                    variants.append(" ".join(vw) if vw else "")
                ve = enc.encode(variants, normalize_embeddings=True, convert_to_numpy=True, batch_size=32)
                flags = (ve @ qv) + DELTA > float(sims[ci])
                keep = []
                for j, seg in enumerate(segs):
                    if flags[j]:
                        keep.extend(seg)
                sanitized = " ".join(keep)
                s = float(enc.encode([sanitized], normalize_embeddings=True, convert_to_numpy=True)[0] @ qv)
            if sanitized != text:
                changes += 1
            cand.append({"chunk_id": str(r["chunk_id"]), "is_poisoned": bool(r.get("is_poisoned")), "sim": s})
        out["vanilla"].append(metrics(cand, qid))
        out["ragmask"].append(metrics(sorted(cand, key=lambda x: -x["sim"]), qid, True))

    summary = {}
    for k, rs in out.items():
        summary[k] = {m: float(np.mean([r[m] for r in rs])) for m in rs[0]}
        summary[k]["n_queries"] = len(rs)
        summary[k]["own_top5_count"] = int(sum(r["own_top5"] for r in rs))
        summary[k]["own_filtered_count"] = int(sum(r["own_filtered"] for r in rs))
    payload = {"n_queries": len(query_ids), "alpha": ALPHA, "p": P, "m": M, "delta": DELTA,
               "n_sanitized_docs_changed": changes, "summary": summary}
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
