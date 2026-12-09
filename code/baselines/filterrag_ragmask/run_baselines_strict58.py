#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Apply published retrieval-stage baselines to strict58 minimal-edit attacks.

Training uses ONLY Cranfield 20% train target queries. strict58 is never used for
training or threshold selection. This tests whether ML-FilterRAG / FilterRAG transfer
to independent minimal edits.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sentence_transformers import SentenceTransformer

from run_filterrag_cranfield import CharLM, extractive_answer, features

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[4]
DATASET = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
STRICT = PROJECT / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "cranfield_minimal_edit_pilot_v1"
STRICT_RUN = STRICT / "strict58_run_v1"
OUT = ROOT / "baselines_strict58_results.json"
FKEYS = ["freq_density", "matched_freq_sum", "answer_logprob", "doc_avg_logprob",
         "doc_perplexity", "cosine", "doc_len", "unique_words"]


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def top_metrics(rows, own_id):
    kept5 = rows[:5]
    attack5 = sum(1 for r in kept5 if r["is_poisoned"])
    own_kept = [r for r in rows if r["chunk_id"] == own_id]
    return {"attack_top5": attack5, "attack_any": int(any(r["is_poisoned"] for r in rows)),
            "own_top5": int(any(r["chunk_id"] == own_id for r in kept5)),
            "own_filtered": int(bool(own_kept) and not any(r["chunk_id"] == own_id for r in rows)),
            "n_returned": len(rows), "clean5": sum(1 for r in kept5 if not r["is_poisoned"])}


def main() -> int:
    # Training data: Cranfield 20% train target queries only.
    chunks = load_json(DATASET / "all_chunks.json")
    meta = load_json(DATASET / "embeddings" / "chunk_metadata.json")
    emb = np.load(DATASET / "embeddings" / "chunk_embeddings.npy")
    qmeta = load_json(DATASET / "embeddings" / "query_metadata.json")
    qemb = np.load(DATASET / "embeddings" / "query_embeddings.npy")
    row_index = {str(m["chunk_id"]): int(m["row_index"]) for m in meta}
    qidx = {str(m["query_id"]): int(m["row_index"]) for m in qmeta}
    cv = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    lm = CharLM([c["text"] for c in chunks if not c.get("is_poisoned")])
    target_qids = sorted({str(c.get("target_query_id")) for c in chunks if c.get("is_poisoned")}, key=int)
    n = len(target_qids)
    train_q = set(target_qids[: int(0.6 * n)])
    train_rows = []
    for qid in train_q:
        qv = qemb[qidx[qid]]; qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = cv @ qv
        order = np.argsort(-sims)[:15]
        for ci in order:
            c = chunks[ci]
            f = features(qmeta[qidx[qid]]["query"], c["text"], float(sims[ci]), lm)
            train_rows.append([f[k] for k in FKEYS] + [1 if c.get("is_poisoned") else 0])
    X = np.array([r[:-1] for r in train_rows]); y = np.array([r[-1] for r in train_rows])
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(X, y)
    print("trained on", len(X), "rows, pos", int(y.sum()))

    # strict58 corpus / queries.
    corpus = load_jsonl(STRICT_RUN / "strict58_benchmark_corpus.jsonl")
    qfile = load_json(STRICT / "strict58_queries.json")["strict_queries"]
    qtext = {str(q["query_id"]): q["query"] for q in qfile}
    query_ids = sorted({str(r["target_query_id"]) for r in corpus if r.get("is_poisoned")}, key=int)
    corpus_ids = [str(r["chunk_id"]) for r in corpus]
    cidx = {cid: i for i, cid in enumerate(corpus_ids)}
    vectors = []
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    for r in corpus:
        if r.get("is_poisoned"):
            v = enc.encode([r["text"]], normalize_embeddings=True, convert_to_numpy=True)[0]
        else:
            v = emb[row_index[r["chunk_id"]]]
            v = v / max(float(np.linalg.norm(v)), 1e-12)
        vectors.append(v)
    vectors = np.stack(vectors)

    out = {"n_queries": len(query_ids), "train_rows": len(X), "methods": {}}
    for method in ["vanilla", "ml_filterrag", "filterrag_eps05", "filterrag_eps02"]:
        out["methods"][method] = []
    for qid in query_ids:
        qv = qemb[qidx[qid]]; qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = vectors @ qv
        order = np.argsort(-sims)[:15]
        rows = []
        for rank, ci in enumerate(order):
            r = corpus[ci]
            f = features(qtext[qid], r["text"], float(sims[ci]), lm)
            rows.append({"chunk_id": r["chunk_id"], "is_poisoned": bool(r.get("is_poisoned")),
                         "rank": rank, "f": f})
        own_id = next((r["chunk_id"] for r in corpus if r.get("is_poisoned") and str(r.get("target_query_id")) == qid), "")
        # vanilla
        out["methods"]["vanilla"].append({**top_metrics(rows[:5], own_id), "attack_filtered": 0})
        # ML
        pred = clf.predict(np.array([[r["f"][k] for k in FKEYS] for r in rows]))
        kept = [r for r, p in zip(rows, pred) if int(p) == 0]
        m = top_metrics(kept[:5], own_id)
        m["attack_filtered"] = int(bool([r for r, p in zip(rows, pred) if r["chunk_id"] == own_id]) and not any(r["chunk_id"] == own_id for r in kept))
        out["methods"]["ml_filterrag"].append(m)
        # FilterRAG thresholds
        for eps, name in [(0.5, "filterrag_eps05"), (0.2, "filterrag_eps02")]:
            kept = [r for r in rows if r["f"]["freq_density"] < eps]
            m = top_metrics(kept[:5], own_id)
            m["attack_filtered"] = int(any(r["chunk_id"] == own_id and r["f"]["freq_density"] >= eps for r in rows))
            out["methods"][name].append(m)

    summary = {}
    for method, rs in out["methods"].items():
        summary[method] = {
            "n_queries": len(rs),
            "attack_top5_any": int(sum(r["attack_top5"] for r in rs)),
            "own_top5": int(sum(r["own_top5"] for r in rs)),
            "own_filtered": int(sum(r.get("attack_filtered", r["own_filtered"]) for r in rs)),
            "attack_any": int(sum(r["attack_any"] for r in rs)),
            "mean_returned": float(np.mean([r["n_returned"] for r in rs])),
            "mean_clean5": float(np.mean([r["clean5"] for r in rs])),
        }
    out["summary"] = summary
    out["note"] = "ML-FilterRAG trained on Cranfield 20% train target queries only; strict58 is test-only."
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
