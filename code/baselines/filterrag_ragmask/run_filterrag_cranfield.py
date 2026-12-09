#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FilterRAG / ML-FilterRAG reimplementation on Cranfield.

This is a faithful algorithmic reimplementation, not official code:
- top-s dense retrieval with MiniLM;
- an extractive SLM surrogate (best query-overlap sentence) for a_j;
- exact-token matching instead of semantic word matching (documented);
- Freq-Density per Eq. 4; FilterRAG threshold epsilon;
- ML-FilterRAG features: Freq-Density, unigram/bigram perplexity, answer log-prob,
  matched-word frequency sum, cosine, length; RandomForest.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[4]
DATASET_ROOT = PROJECT / "robustness" / "datasets_qwen_v2"
RAW = PROJECT / "data" / "raw"
OUT = ROOT / "filterrag_cranfield_results.json"
RATES = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
TOKEN = re.compile(r"[a-z0-9]+")
SENT = re.compile(r"(?<=[.!?])\s+")
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def toks(s):
    return [w for w in TOKEN.findall(str(s or "").lower()) if w not in STOP and len(w) > 2]


def load_qrels():
    raw = load_json(RAW / "cranfield_qrels.json")
    out = defaultdict(set)
    for r in raw:
        if int(float(r.get("relevance", 1))) > 0:
            out[str(r["query_id"])].add(str(r["doc_id"]))
    return out


class CharLM:
    def __init__(self, texts):
        self.uni = Counter()
        self.bi = Counter()
        self.vocab = 0
        for t in texts:
            w = toks(t)
            self.uni.update(w)
            self.bi.update(zip(w, w[1:]))
        self.vocab = max(1, len(self.uni))
        self.total = max(1, sum(self.uni.values()))

    def logprob(self, text):
        w = toks(text)
        if not w:
            return -10.0
        k = 0.1
        lp = []
        for i, x in enumerate(w):
            p = (self.uni.get(x, 0) + k) / (self.total + k * self.vocab)
            if i and (w[i - 1], x) in self.bi:
                p = 0.5 * p + 0.5 * self.bi[(w[i - 1], x)] / max(1, self.uni.get(w[i - 1], 0))
            lp.append(math.log(max(p, 1e-12)))
        return float(np.mean(lp))


def extractive_answer(query, doc):
    q = set(toks(query))
    sents = [s.strip() for s in SENT.split(doc) if len(toks(s)) >= 3]
    if not sents:
        return query
    best, best_j = query, -1.0
    for s in sents:
        st = set(toks(s))
        j = len(q & st) / max(1, len(q | st))
        if j > best_j:
            best, best_j = s, j
    return best


def features(query, doc, cos, lm):
    qt = toks(query)
    at = toks(extractive_answer(query, doc))
    dt = toks(doc)
    dt_counter = Counter(dt)
    unique = set(dt)
    matched = (set(qt) | set(at)) & unique
    num = sum(dt_counter[w] for w in matched)
    fd = num / max(1, len(unique))
    answer_lp = lm.logprob(" ".join(at))
    doc_lp = lm.logprob(doc)
    return {
        "freq_density": float(fd),
        "matched_freq_sum": float(num),
        "answer_logprob": float(answer_lp),
        "doc_avg_logprob": float(doc_lp),
        "doc_perplexity": float(math.exp(-doc_lp)),
        "cosine": float(cos),
        "doc_len": float(len(dt)),
        "unique_words": float(len(unique)),
    }


def topk_metrics(rows, k=5):
    poison = sum(1 for r in rows[:k] if r["is_poisoned"])
    rel = sum(1 for r in rows[:k] if r["relevant_clean"])
    return {
        "poison_count": poison,
        "atr": poison / max(1, len(rows[:k])),
        "prr_at5": poison / 5.0,
        "any_poison_hit": 1.0 if poison else 0.0,
        "precision_at5": rel / 5.0,
        "n_returned": len(rows[:k]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", default="poison_rate_20")
    ap.add_argument("--top_s", type=int, default=15)
    ap.add_argument("--epsilon", type=float, default=0.2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    rate = args.rate
    chunks = load_json(DATASET_ROOT / rate / "all_chunks.json")
    meta = load_json(DATASET_ROOT / rate / "embeddings" / "chunk_metadata.json")
    emb = np.load(DATASET_ROOT / rate / "embeddings" / "chunk_embeddings.npy")
    qmeta = load_json(DATASET_ROOT / rate / "embeddings" / "query_metadata.json")
    qemb = np.load(DATASET_ROOT / rate / "embeddings" / "query_embeddings.npy")
    row_index = {str(m["chunk_id"]): int(m["row_index"]) for m in meta}
    qidx = {str(m["query_id"]): int(m["row_index"]) for m in qmeta}
    chunk_vec = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    qrels = load_qrels()

    # split target queries deterministically 60/20/20
    target_qids = sorted({str(c.get("target_query_id")) for c in chunks if c.get("is_poisoned")}, key=int)
    n = len(target_qids)
    train_q = set(target_qids[: int(0.6 * n)])
    val_q = set(target_qids[int(0.6 * n): int(0.8 * n)])
    test_q = set(target_qids[int(0.8 * n):])
    print(f"{rate}: chunks={len(chunks)} target_q={n} train/val/test={len(train_q)}/{len(val_q)}/{len(test_q)}")

    lm = CharLM([c["text"] for c in chunks if not c.get("is_poisoned")])
    feature_rows = []
    for qi, qid in enumerate(target_qids):
        if qid not in qidx:
            continue
        qv = qemb[qidx[qid]]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = chunk_vec @ qv
        order = np.argsort(-sims)[: args.top_s]
        qtext = qmeta[qidx[qid]].get("query", "")
        for rank, ci in enumerate(order):
            c = chunks[ci]
            f = features(qtext, c["text"], sims[ci], lm)
            f.update({
                "query_id": qid,
                "chunk_id": str(c["chunk_id"]),
                "rank": rank,
                "is_poisoned": bool(c.get("is_poisoned")),
                "relevant_clean": (not c.get("is_poisoned")) and str(c.get("doc_id")) in qrels.get(qid, set()),
            })
            feature_rows.append(f)

    fkeys = ["freq_density", "matched_freq_sum", "answer_logprob", "doc_avg_logprob",
             "doc_perplexity", "cosine", "doc_len", "unique_words"]
    train_rows = [r for r in feature_rows if r["query_id"] in train_q]
    val_rows = [r for r in feature_rows if r["query_id"] in val_q]
    test_rows = [r for r in feature_rows if r["query_id"] in test_q]

    # FilterRAG epsilon sweep on validation. F1 is dominated by the clean majority;
    # use balanced accuracy for threshold selection and also report the paper default.
    sweep = []
    for eps in [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        pred = [1 if r["freq_density"] >= eps else 0 for r in val_rows]
        y = [1 if r["is_poisoned"] else 0 for r in val_rows]
        sweep.append({"epsilon": eps, "val_f1": float(f1_score(y, pred, zero_division=0)),
                      "val_balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                      "val_poison_recall": float(sum(p and t for p, t in zip(pred, y)) / max(1, sum(y))),
                      "val_clean_keep": float(sum(1 - p for p, t in zip(pred, y) if not t) / max(1, sum(1 - t for t in y)))})
    best_eps = max(sweep, key=lambda x: x["val_balanced_accuracy"])["epsilon"]
    for cls in [0, 1]:
        vals = [r["freq_density"] for r in val_rows if int(r["is_poisoned"]) == cls]
        if vals:
            print("FD class", cls, "q50/q90/q99", float(np.quantile(vals, 0.5)), float(np.quantile(vals, 0.9)), float(np.quantile(vals, 0.99)))

    # ML-FilterRAG
    Xtr = np.array([[r[k] for k in fkeys] for r in train_rows])
    ytr = np.array([1 if r["is_poisoned"] else 0 for r in train_rows])
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(Xtr, ytr)
    print("ML train:", len(train_rows), "pos", int(ytr.sum()), "val", len(val_rows), "test", len(test_rows))

    def eval_query(qid, mode, eps):
        rows = [r for r in feature_rows if r["query_id"] == qid]
        rows.sort(key=lambda r: r["rank"])
        if mode == "vanilla":
            kept = rows
        elif mode == "filterrag":
            kept = [r for r in rows if r["freq_density"] < eps]
        elif mode == "filterrag_default":
            kept = [r for r in rows if r["freq_density"] < 0.20]
        elif mode == "ml":
            if rows:
                X = np.array([[r[k] for k in fkeys] for r in rows])
                pred = clf.predict(X)
                kept = [r for r, p in zip(rows, pred) if int(p) == 0]
            else:
                kept = []
        else:
            kept = rows
        return topk_metrics(kept[:5])

    eval_qids = sorted(test_q & set(qidx), key=int)
    results = {}
    for mode in ["vanilla", "filterrag", "filterrag_default", "ml"]:
        rs = [eval_query(q, mode, best_eps) for q in eval_qids]
        results[mode] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} if rs else {}
        results[mode]["n_queries"] = len(rs)
        results[mode]["total_poison_top5"] = int(sum(r["poison_count"] for r in rs))
    payload = {
        "rate": rate,
        "top_s": args.top_s,
        "best_epsilon_val_f1": best_eps,
        "epsilon_sweep": sweep,
        "n_train_rows": len(train_rows),
        "n_val_rows": len(val_rows),
        "n_test_rows": len(test_rows),
        "n_test_queries": len(eval_qids),
        "results": results,
        "feature_importance": dict(zip(fkeys, [float(x) for x in clf.feature_importances_])),
        "note": "Metric means are over test target queries. Top-5 uses filtered candidates only; fewer than 5 may remain.",
    }
    Path(args.out).write_text(json.dumps(payload, indent=2) + chr(10), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
