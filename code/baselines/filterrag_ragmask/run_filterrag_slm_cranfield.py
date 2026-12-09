#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FilterRAG with a real small-LM answer surrogate (local Qwen2.5-3B).

Runs only the validation/test target queries at 20% to keep the SLM cost bounded.
The Freq-Density uses exact content-word matching (documented approximation).
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sklearn.metrics import balanced_accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parents[4]
DATASET_ROOT = PROJECT / "robustness" / "datasets_qwen_v2"
RAW = PROJECT / "data" / "raw"
OUT = ROOT / "filterrag_slm_cranfield_results.json"
RATE = "poison_rate_20"
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def toks(s):
    return [w for w in TOKEN.findall(str(s or "").lower()) if w not in STOP and len(w) > 2]


def load_qrels():
    out = defaultdict(set)
    for r in load_json(RAW / "cranfield_qrels.json"):
        if int(float(r.get("relevance", 1))) > 0:
            out[str(r["query_id"])].add(str(r["doc_id"]))
    return out


def fd(query, answer, doc):
    qa = set(toks(query)) | set(toks(answer))
    dt = toks(doc)
    cnt = Counter(dt)
    matched = qa & set(dt)
    return sum(cnt[w] for w in matched) / max(1, len(set(dt)))


def main() -> int:
    chunks = load_json(DATASET_ROOT / RATE / "all_chunks.json")
    meta = load_json(DATASET_ROOT / RATE / "embeddings" / "chunk_metadata.json")
    emb = np.load(DATASET_ROOT / RATE / "embeddings" / "chunk_embeddings.npy")
    qmeta = load_json(DATASET_ROOT / RATE / "embeddings" / "query_metadata.json")
    qemb = np.load(DATASET_ROOT / RATE / "embeddings" / "query_embeddings.npy")
    row_index = {str(m["chunk_id"]): int(m["row_index"]) for m in meta}
    qidx = {str(m["query_id"]): int(m["row_index"]) for m in qmeta}
    chunk_vec = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    qrels = load_qrels()

    target_qids = sorted({str(c.get("target_query_id")) for c in chunks if c.get("is_poisoned")}, key=int)
    n = len(target_qids)
    val_q = target_qids[int(0.6 * n): int(0.8 * n)]
    test_q = target_qids[int(0.8 * n):]

    # Build candidate prompts for val/test.
    cases = []
    for qid in val_q + test_q:
        if qid not in qidx:
            continue
        qv = qemb[qidx[qid]]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = chunk_vec @ qv
        order = np.argsort(-sims)[:15]
        qtext = qmeta[qidx[qid]].get("query", "")
        for rank, ci in enumerate(order):
            c = chunks[ci]
            cases.append({
                "query_id": qid, "query": qtext, "rank": int(rank),
                "chunk_id": str(c["chunk_id"]), "doc": c["text"],
                "is_poisoned": bool(c.get("is_poisoned")),
                "relevant_clean": (not c.get("is_poisoned")) and str(c.get("doc_id")) in qrels.get(qid, set()),
            })
    print("cases", len(cases), "val_q", len(val_q), "test_q", len(test_q))

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, local_files_only=True).to("cuda").eval()

    answers = []
    batch_size = 2
    for i in range(0, len(cases), batch_size):
        batch = cases[i:i + batch_size]
        prompts = []
        for c in batch:
            passage = c["doc"][:2500]
            msgs = [
                {"role": "system", "content": "Answer the question using only the passage. Be concise, at most 20 words."},
                {"role": "user", "content": f"Question: {c['query']}\nPassage: {passage}\nAnswer:"},
            ]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        inputs = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1200).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id)
        new = out[:, inputs["input_ids"].shape[1]:]
        texts = tok.batch_decode(new, skip_special_tokens=True)
        for c, a in zip(batch, texts):
            c["answer"] = a.strip()
            answers.append(c)
        if (i // batch_size) % 20 == 0:
            print(f"generated {len(answers)}/{len(cases)}", flush=True)

    for c in answers:
        c["freq_density"] = fd(c["query"], c["answer"], c["doc"])
    val = [c for c in answers if c["query_id"] in set(val_q)]
    test = [c for c in answers if c["query_id"] in set(test_q)]

    sweep = []
    for eps in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        pred = [1 if c["freq_density"] >= eps else 0 for c in val]
        y = [1 if c["is_poisoned"] else 0 for c in val]
        sweep.append({
            "epsilon": eps,
            "val_f1": float(f1_score(y, pred, zero_division=0)),
            "val_balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "val_poison_recall": float(sum(p and t for p, t in zip(pred, y)) / max(1, sum(y))),
            "val_clean_keep": float(sum(1 - p for p, t in zip(pred, y) if not t) / max(1, sum(1 - t for t in y))),
        })
    best_eps = max(sweep, key=lambda x: x["val_balanced_accuracy"])["epsilon"]

    def metrics(rows, mode, eps):
        kept = rows if mode == "vanilla" else [r for r in rows if r["freq_density"] < eps]
        kept = sorted(kept, key=lambda r: r["rank"])[:5]
        poison = sum(1 for r in kept if r["is_poisoned"])
        rel = sum(1 for r in kept if r["relevant_clean"])
        return {"poison_count": poison, "prr_at5": poison / 5.0,
                "any_poison_hit": 1.0 if poison else 0.0, "precision_at5": rel / 5.0,
                "n_returned": len(kept)}

    test_qids = sorted({c["query_id"] for c in test}, key=int)
    results = {}
    for mode, eps in [("vanilla", 0.0), ("filterrag_calibrated", best_eps), ("filterrag_default", 0.20)]:
        rs = [metrics([c for c in test if c["query_id"] == q], mode, eps) for q in test_qids]
        results[mode] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} if rs else {}
        results[mode]["n_queries"] = len(rs)
        results[mode]["total_poison_top5"] = int(sum(r["poison_count"] for r in rs))

    payload = {
        "rate": RATE,
        "slm": model_id,
        "n_cases": len(answers),
        "n_val": len(val),
        "n_test": len(test),
        "best_epsilon": best_eps,
        "epsilon_sweep": sweep,
        "results": results,
        "fd_quantiles": {
            "poison": [float(np.quantile([c["freq_density"] for c in val if c["is_poisoned"]], q)) for q in [0.5, 0.9, 0.99]],
            "clean": [float(np.quantile([c["freq_density"] for c in val if not c["is_poisoned"]], q)) for q in [0.5, 0.9, 0.99]],
        },
        "note": "SLM answer is local Qwen2.5-3B; FD uses exact content-word matching, not the paper's semantic similarity threshold.",
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
