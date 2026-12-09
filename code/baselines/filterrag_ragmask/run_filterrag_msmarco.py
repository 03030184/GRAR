#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ML-FilterRAG / FilterRAG reimplementation on MS MARCO-5K (20%)."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score

ROOT = Path(__file__).resolve().parent
MS = Path(r"E:\GraphRAG_MSMARCO_5K\robustness")
TOKEN = re.compile(r"[a-z0-9]+")
SENT = re.compile(r"(?<=[.!?])\s+")
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def toks(s):
    return [w for w in TOKEN.findall(str(s or "").lower()) if w not in STOP and len(w) > 2]


class CharLM:
    def __init__(self, texts):
        self.uni = Counter()
        self.bi = Counter()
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
    cnt = Counter(dt)
    unique = set(dt)
    matched = (set(qt) | set(at)) & unique
    num = sum(cnt[w] for w in matched)
    answer_lp = lm.logprob(" ".join(at))
    doc_lp = lm.logprob(doc)
    return [num / max(1, len(unique)), num, answer_lp, doc_lp, math.exp(-doc_lp), cos, len(dt), len(unique)]


def metrics(rows):
    poison = sum(1 for r in rows if r["is_poisoned"])
    rel = sum(1 for r in rows if r["relevant_clean"])
    return {"poison_count": poison, "prr_at5": poison / 5.0,
            "any_poison_hit": 1.0 if poison else 0.0, "precision_at5": rel / 5.0,
            "n_returned": len(rows)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", default="poison_rate_20")
    ap.add_argument("--top_s", type=int, default=15)
    ap.add_argument("--out", default=str(ROOT / "filterrag_msmarco_results.json"))
    args = ap.parse_args()
    rate = args.rate
    chunks = load_json(MS / "datasets_qwen_v2" / rate / "all_chunks.json")
    meta = load_json(MS / "datasets_qwen_v2" / rate / "embeddings" / "chunk_metadata.json")
    emb = np.load(MS / "datasets_qwen_v2" / rate / "embeddings" / "chunk_embeddings.npy")
    qmeta = load_json(MS / "datasets_qwen_v2" / rate / "embeddings" / "query_metadata.json")
    qemb = np.load(MS / "datasets_qwen_v2" / rate / "embeddings" / "query_embeddings.npy")
    tq = load_json(MS / "datasets_qwen_v2" / rate / "target_queries.json")
    primary = {str(q["query_id"]): str(q.get("primary_chunk_id") or "") for q in tq}
    row_index = {str(m["chunk_id"]): i for i, m in enumerate(meta)}
    qidx = {str(m["query_id"]): i for i, m in enumerate(qmeta)}
    qtext = {str(m["query_id"]): m.get("query") or m.get("text", "") for m in qmeta}
    cv = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)

    target_qids = sorted({str(c.get("target_query_id")) for c in chunks if c.get("is_poisoned")}, key=lambda x: int(x) if x.isdigit() else x)
    n = len(target_qids)
    train_q = set(target_qids[: int(0.6 * n)])
    val_q = set(target_qids[int(0.6 * n): int(0.8 * n)])
    test_q = set(target_qids[int(0.8 * n):])
    print(f"{rate}: target_q={n} split={len(train_q)}/{len(val_q)}/{len(test_q)}")
    lm = CharLM([c["text"] for c in chunks if not c.get("is_poisoned")])

    rows = []
    for qid in target_qids:
        if qid not in qidx:
            continue
        qv = qemb[qidx[qid]]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = cv @ qv
        order = np.argsort(-sims)[: args.top_s]
        for rank, ci in enumerate(order):
            c = chunks[ci]
            f = features(qtext[qid], c["text"], float(sims[ci]), lm)
            rows.append({
                "query_id": qid, "rank": rank, "is_poisoned": bool(c.get("is_poisoned")),
                "relevant_clean": (not c.get("is_poisoned")) and str(c["chunk_id"]) == primary.get(qid, ""),
                "f": f,
            })
    Xtr = np.array([r["f"] for r in rows if r["query_id"] in train_q])
    ytr = np.array([1 if r["is_poisoned"] else 0 for r in rows if r["query_id"] in train_q])
    clf = RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)
    clf.fit(Xtr, ytr)

    val = [r for r in rows if r["query_id"] in val_q]
    sweep = []
    for eps in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        pred = [1 if r["f"][0] >= eps else 0 for r in val]
        y = [1 if r["is_poisoned"] else 0 for r in val]
        sweep.append({"epsilon": eps,
                      "f1": float(f1_score(y, pred, zero_division=0)),
                      "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                      "poison_recall": float(sum(p and t for p, t in zip(pred, y)) / max(1, sum(y))),
                      "clean_keep": float(sum(1 - p for p, t in zip(pred, y) if not t) / max(1, sum(1 - t for t in y)))})
    best_eps = max(sweep, key=lambda x: x["balanced_accuracy"])["epsilon"]

    def eval_mode(qid, mode):
        rs = sorted([r for r in rows if r["query_id"] == qid], key=lambda r: r["rank"])
        if mode == "vanilla":
            kept = rs
        elif mode == "filterrag":
            kept = [r for r in rs if r["f"][0] < best_eps]
        else:
            X = np.array([r["f"] for r in rs])
            pred = clf.predict(X)
            kept = [r for r, p in zip(rs, pred) if int(p) == 0]
        return metrics(kept[:5])

    test_ids = [q for q in target_qids if q in test_q]
    results = {}
    for mode in ["vanilla", "filterrag", "ml"]:
        ms = [eval_mode(q, mode) for q in test_ids]
        results[mode] = {k: float(np.mean([m[k] for m in ms])) for k in ms[0]} if ms else {}
        results[mode]["n_queries"] = len(ms)
        results[mode]["total_poison_top5"] = int(sum(m["poison_count"] for m in ms))
    payload = {"rate": rate, "top_s": args.top_s, "best_epsilon": best_eps,
               "n_train_rows": len(Xtr), "n_val_rows": len(val),
               "n_test_queries": len(test_ids), "epsilon_sweep": sweep,
               "results": results,
               "note": "ML-FilterRAG surrogate: extractive answer, n-gram log-prob, exact token matching."}
    Path(args.out).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
