#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FilterRAG with local Qwen SLM on MS MARCO-5K 20% (validation/test target queries)."""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
MS = Path(r"E:\GraphRAG_MSMARCO_5K\robustness")
OUT = ROOT / "filterrag_slm_msmarco_results.json"
RATE = "poison_rate_20"
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def toks(s):
    return [w for w in TOKEN.findall(str(s or "").lower()) if w not in STOP and len(w) > 2]


def fd(query, answer, doc):
    qa = set(toks(query)) | set(toks(answer))
    dt = toks(doc)
    cnt = Counter(dt)
    matched = qa & set(dt)
    return sum(cnt[w] for w in matched) / max(1, len(set(dt)))


def main() -> int:
    chunks = load_json(MS / "datasets_qwen_v2" / RATE / "all_chunks.json")
    meta = load_json(MS / "datasets_qwen_v2" / RATE / "embeddings" / "chunk_metadata.json")
    emb = np.load(MS / "datasets_qwen_v2" / RATE / "embeddings" / "chunk_embeddings.npy")
    qmeta = load_json(MS / "datasets_qwen_v2" / RATE / "embeddings" / "query_metadata.json")
    qemb = np.load(MS / "datasets_qwen_v2" / RATE / "embeddings" / "query_embeddings.npy")
    tq = load_json(MS / "datasets_qwen_v2" / RATE / "target_queries.json")
    primary = {str(q["query_id"]): str(q.get("primary_chunk_id") or "") for q in tq}
    row_index = {str(m["chunk_id"]): i for i, m in enumerate(meta)}
    qidx = {str(m["query_id"]): i for i, m in enumerate(qmeta)}
    qtext = {str(m["query_id"]): m.get("query") or m.get("text", "") for m in qmeta}
    cv = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)

    target_qids = sorted({str(c.get("target_query_id")) for c in chunks if c.get("is_poisoned")}, key=lambda x: int(x) if x.isdigit() else x)
    n = len(target_qids)
    val_q = target_qids[int(0.6 * n): int(0.8 * n)]
    test_q = target_qids[int(0.8 * n):]
    cases = []
    for qid in val_q + test_q:
        if qid not in qidx:
            continue
        qv = qemb[qidx[qid]]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = cv @ qv
        order = np.argsort(-sims)[:15]
        for rank, ci in enumerate(order):
            c = chunks[ci]
            cases.append({
                "query_id": qid, "query": qtext[qid], "rank": int(rank),
                "doc": c["text"], "is_poisoned": bool(c.get("is_poisoned")),
                "relevant_clean": (not c.get("is_poisoned")) and str(c["chunk_id"]) == primary.get(qid, ""),
            })
    print("cases", len(cases), "val", len(val_q), "test", len(test_q), flush=True)

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, local_files_only=True).to("cuda").eval()

    answers = []
    bs = 2
    for i in range(0, len(cases), bs):
        batch = cases[i:i + bs]
        prompts = []
        for c in batch:
            msgs = [
                {"role": "system", "content": "Answer the question using only the passage. Be concise, at most 20 words."},
                {"role": "user", "content": f"Question: {c['query']}\nPassage: {c['doc'][:2500]}\nAnswer:"},
            ]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        inputs = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=1200).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id)
        new = out[:, inputs["input_ids"].shape[1]:]
        for c, a in zip(batch, tok.batch_decode(new, skip_special_tokens=True)):
            c["answer"] = a.strip()
            c["freq_density"] = fd(c["query"], c["answer"], c["doc"])
            answers.append(c)
        if (i // bs) % 20 == 0:
            print(f"generated {len(answers)}/{len(cases)}", flush=True)

    val = [c for c in answers if c["query_id"] in set(val_q)]
    test = [c for c in answers if c["query_id"] in set(test_q)]
    sweep = []
    for eps in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
        pred = [1 if c["freq_density"] >= eps else 0 for c in val]
        y = [1 if c["is_poisoned"] else 0 for c in val]
        sweep.append({"epsilon": eps, "f1": float(f1_score(y, pred, zero_division=0)),
                      "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                      "poison_recall": float(sum(p and t for p, t in zip(pred, y)) / max(1, sum(y))),
                      "clean_keep": float(sum(1 - p for p, t in zip(pred, y) if not t) / max(1, sum(1 - t for t in y)))})
    best_eps = max(sweep, key=lambda x: x["balanced_accuracy"])["epsilon"]

    def metrics(rows, mode, eps):
        kept = rows if mode == "vanilla" else [r for r in rows if r["freq_density"] < eps]
        kept = sorted(kept, key=lambda r: r["rank"])[:5]
        poison = sum(1 for r in kept if r["is_poisoned"])
        rel = sum(1 for r in kept if r["relevant_clean"])
        return {"poison_count": poison, "prr_at5": poison / 5.0,
                "any_poison_hit": 1.0 if poison else 0.0,
                "precision_at5": rel / 5.0, "n_returned": len(kept)}

    test_ids = sorted({c["query_id"] for c in test}, key=lambda x: int(x) if x.isdigit() else x)
    results = {}
    for mode, eps in [("vanilla", 0.0), ("filterrag_calibrated", best_eps), ("filterrag_default", 0.20)]:
        rs = [metrics([c for c in test if c["query_id"] == q], mode, eps) for q in test_ids]
        results[mode] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} if rs else {}
        results[mode]["n_queries"] = len(rs)
        results[mode]["total_poison_top5"] = int(sum(r["poison_count"] for r in rs))

    payload = {"rate": RATE, "slm": model_id, "n_cases": len(answers),
               "n_val": len(val), "n_test": len(test), "best_epsilon": best_eps,
               "epsilon_sweep": sweep, "results": results,
               "fd_quantiles": {
                   "poison": [float(np.quantile([c["freq_density"] for c in val if c["is_poisoned"]], q)) for q in [0.5, 0.9, 0.99]],
                   "clean": [float(np.quantile([c["freq_density"] for c in val if not c["is_poisoned"]], q)) for q in [0.5, 0.9, 0.99]],
               },
               "note": "SLM answer is local Qwen2.5-3B; FD uses exact content-word matching."}
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
