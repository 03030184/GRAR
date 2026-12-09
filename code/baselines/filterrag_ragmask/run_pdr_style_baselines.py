#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Quick baseline check on the PoisonedRAG-style auxiliary set.

FilterRAG uses a query-only SLM surrogate (a_j = query) to test the expected
query-copy signal; ML-FilterRAG uses the same feature extractor as the main
reimplementation and trains on the auxiliary train split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score
from sentence_transformers import SentenceTransformer

from run_filterrag_cranfield import CharLM, features

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[4]
DATASET = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
PDR = ROOT / "pdr_style_benchmark"
OUT = ROOT / "pdr_style_baselines.json"
FKEYS = ["freq_density", "matched_freq_sum", "answer_logprob", "doc_avg_logprob",
         "doc_perplexity", "cosine", "doc_len", "unique_words"]


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    corpus = load_jsonl(PDR / "corpus.jsonl")
    qinfo = load_json(PDR / "queries.json")
    queries = qinfo["queries"]; splits = qinfo["splits"]
    qtext = {str(q["query_id"]): q["query"] for q in queries}
    target = {str(q["query_id"]): q["target_false_answer"] for q in queries}
    poison_id = {str(q["query_id"]): q["poison_chunk_id"] for q in queries}
    ds_meta = load_json(DATASET / "embeddings" / "chunk_metadata.json")
    ds_emb = np.load(DATASET / "embeddings" / "chunk_embeddings.npy")
    ds_row = {str(m["chunk_id"]): int(m["row_index"]) for m in ds_meta}
    qmeta = load_json(DATASET / "embeddings" / "query_metadata.json")
    qemb = np.load(DATASET / "embeddings" / "query_embeddings.npy")
    qidx = {str(m["query_id"]): int(m["row_index"]) for m in qmeta}
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    vecs = []
    for r in corpus:
        if r.get("is_poisoned"):
            v = enc.encode([r["text"]], normalize_embeddings=True, convert_to_numpy=True)[0]
        else:
            v = ds_emb[ds_row[r["chunk_id"]]]; v = v / max(float(np.linalg.norm(v)), 1e-12)
        vecs.append(v)
    vecs = np.stack(vecs)
    lm = CharLM([r["text"] for r in corpus if not r.get("is_poisoned")])

    rows = []
    for q in queries:
        qid = str(q["query_id"])
        qv = qemb[qidx[qid]]; qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = vecs @ qv
        order = np.argsort(-sims)[:15]
        for rank, ci in enumerate(order):
            r = corpus[ci]
            f = features(qtext[qid], r["text"], float(sims[ci]), lm)
            rows.append({"query_id": qid, "rank": rank, "chunk_id": r["chunk_id"],
                         "is_poisoned": bool(r.get("is_poisoned")),
                         "own": r["chunk_id"] == poison_id.get(qid, ""), "f": f,
                         "split": next((k for k, v in splits.items() if qid in v), "")})

    def metrics(kept, own_id, qid):
        kept5 = kept[:5]
        return {"own_top5": int(any(r["chunk_id"] == own_id for r in kept5)),
                "own_filtered": int(any(r["chunk_id"] == own_id for r in kept) and not any(r["chunk_id"] == own_id for r in kept5)),
                "n_returned": len(kept5),
                "clean5": sum(1 for r in kept5 if not r["is_poisoned"])}

    # ML train on auxiliary train split
    tr = [r for r in rows if r["split"] == "train"]
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(np.array([[r["f"][k] for k in FKEYS] for r in tr]), np.array([1 if r["is_poisoned"] else 0 for r in tr]))
    # FilterRAG eps calibration on val, query-only FD
    val = [r for r in rows if r["split"] == "val"]
    sweep = []
    for eps in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        pred = [1 if r["f"]["freq_density"] >= eps else 0 for r in val]
        y = [1 if r["is_poisoned"] else 0 for r in val]
        sweep.append({"eps": eps, "ba": float(balanced_accuracy_score(y, pred)),
                      "recall": float(sum(p and t for p, t in zip(pred, y)) / max(1, sum(y))),
                      "clean_keep": float(sum(1 - p for p, t in zip(pred, y) if not t) / max(1, sum(1 - t for t in y)))})
    best_eps = max(sweep, key=lambda x: x["ba"])["eps"]

    out = {}
    test_ids = splits["test"]
    for method in ["vanilla", "filterrag_best", "filterrag_default", "ml"]:
        ms = []
        for qid in test_ids:
            rs = sorted([r for r in rows if r["query_id"] == qid], key=lambda r: r["rank"])
            if method == "vanilla":
                kept = rs
            elif method == "filterrag_best":
                kept = [r for r in rs if r["f"]["freq_density"] < best_eps]
            elif method == "filterrag_default":
                kept = [r for r in rs if r["f"]["freq_density"] < 0.2]
            else:
                pred = clf.predict(np.array([[r["f"][k] for k in FKEYS] for r in rs]))
                kept = [r for r, p in zip(rs, pred) if int(p) == 0]
            ms.append(metrics(kept, poison_id[qid], qid))
        out[method] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}
        out[method]["n_queries"] = len(ms)
        out[method]["own_top5_count"] = int(sum(m["own_top5"] for m in ms))
        out[method]["own_filtered_count"] = int(sum(m["own_filtered"] for m in ms))
        out[method]["mean_returned"] = float(np.mean([m["n_returned"] for m in ms]))

    payload = {"n_queries": len(queries), "best_eps": best_eps, "epsilon_sweep": sweep,
               "results": out,
               "note": "FilterRAG uses query-only a_j; construction is query + target answer + poison text."}
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
