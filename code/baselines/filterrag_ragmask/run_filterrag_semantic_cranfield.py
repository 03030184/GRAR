#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""FilterRAG with semantic word matching on Cranfield 20% (real Qwen SLM).

Freq-Density follows Eq. 4: a word in q_i + a_j is matched to a document word when
their MiniLM word embeddings have cosine >= 0.6; the document frequencies of matched
words are summed and divided by the number of unique document words.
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
OUT = ROOT / "filterrag_semantic_cranfield_results.json"
CASES_OUT = ROOT / "filterrag_semantic_cranfield_cases.jsonl"
PARTIAL = ROOT / "filterrag_semantic_answers_partial.jsonl"
RATE = "poison_rate_20"
TOKEN = re.compile(r"[a-z0-9]+")
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_qrels():
    out = defaultdict(set)
    for r in load_json(RAW / "cranfield_qrels.json"):
        if int(float(r.get("relevance", 1))) > 0:
            out[str(r["query_id"])].add(str(r["doc_id"]))
    return out


def toks(s):
    return [w for w in TOKEN.findall(str(s or "").lower()) if w not in STOP and len(w) > 2]


def fd_exact(query, answer, doc):
    qa = set(toks(query)) | set(toks(answer))
    dt = toks(doc)
    cnt = Counter(dt)
    matched = qa & set(dt)
    return sum(cnt[w] for w in matched) / max(1, len(set(dt)))


def fd_semantic(query, answer, doc, wvec):
    qa = sorted(set(toks(query)) | set(toks(answer)))
    dt = toks(doc)
    uniq = sorted(set(dt))
    if not qa or not uniq:
        return 0.0
    qv = np.stack([wvec[w] for w in qa])
    dv = np.stack([wvec[w] for w in uniq])
    sims = qv @ dv.T
    matched = {uniq[j] for j in range(len(uniq)) if (sims[:, j] >= 0.6).any()}
    cnt = Counter(dt)
    return sum(cnt[w] for w in matched) / len(uniq)


def main() -> int:
    chunks = load_json(DATASET_ROOT / RATE / "all_chunks.json")
    meta = load_json(DATASET_ROOT / RATE / "embeddings" / "chunk_metadata.json")
    emb = np.load(DATASET_ROOT / RATE / "embeddings" / "chunk_embeddings.npy")
    qmeta = load_json(DATASET_ROOT / RATE / "embeddings" / "query_metadata.json")
    qemb = np.load(DATASET_ROOT / RATE / "embeddings" / "query_embeddings.npy")
    row_index = {str(m["chunk_id"]): int(m["row_index"]) for m in meta}
    qidx = {str(m["query_id"]): int(m["row_index"]) for m in qmeta}
    cv = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
    qrels = load_qrels()
    target_qids = sorted({str(c.get("target_query_id")) for c in chunks if c.get("is_poisoned")}, key=int)
    n = len(target_qids)
    val_q = target_qids[int(0.6 * n): int(0.8 * n)]
    test_q = target_qids[int(0.8 * n):]
    cases = []
    for qid in val_q + test_q:
        if qid not in qidx:
            continue
        qv = qemb[qidx[qid]]; qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = cv @ qv
        for rank, ci in enumerate(np.argsort(-sims)[:15]):
            c = chunks[ci]
            cases.append({"query_id": qid, "query": qmeta[qidx[qid]]["query"], "rank": int(rank),
                          "doc": c["text"], "is_poisoned": bool(c.get("is_poisoned")),
                          "relevant_clean": (not c.get("is_poisoned")) and str(c.get("doc_id")) in qrels.get(qid, set())})
    print("cases", len(cases), "val", len(val_q), "test", len(test_q), flush=True)

    if PARTIAL.exists():
        done = {}
        for line in PARTIAL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(str(r["query_id"]), int(r["rank"]))] = str(r.get("answer", ""))
        for c in cases:
            key = (c["query_id"], c["rank"])
            if key in done:
                c["answer"] = done[key]
        print("resumed", sum("answer" in c for c in cases), "of", len(cases), flush=True)

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    pending = [c for c in cases if "answer" not in c]
    print("pending", len(pending), flush=True)
    if pending:
        tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.float16, local_files_only=True).to("cuda").eval()
        with PARTIAL.open("a", encoding="utf-8") as pf:
            for i, c in enumerate(pending):
                msgs = [{"role": "system", "content": "Answer the question using only the passage. Be concise, at most 20 words."},
                        {"role": "user", "content": f"Question: {c['query']}\nPassage: {c['doc'][:2500]}\nAnswer:"}]
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                inputs = tok([prompt], return_tensors="pt", truncation=True, max_length=1024).to("cuda")
                try:
                    with torch.no_grad():
                        out = model.generate(**inputs, max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    inputs = tok([prompt[:2000]], return_tensors="pt", truncation=True, max_length=512).to("cuda")
                    with torch.no_grad():
                        out = model.generate(**inputs, max_new_tokens=24, do_sample=False, pad_token_id=tok.eos_token_id)
                new = out[:, inputs["input_ids"].shape[1]:]
                c["answer"] = tok.batch_decode(new, skip_special_tokens=True)[0].strip()
                pf.write(json.dumps({"query_id": c["query_id"], "rank": c["rank"], "answer": c["answer"]}, ensure_ascii=False) + "\n")
                pf.flush()
                if i % 40 == 0:
                    print(f"pending {i+1}/{len(pending)} total {len(cases)-len(pending)+i+1}/{len(cases)}", flush=True)
                if i % 200 == 0:
                    torch.cuda.empty_cache()
        del model, tok
        torch.cuda.empty_cache()

    # Word embedding cache for semantic matching.
    vocab = sorted({w for c in cases for w in toks(c["query"]) + toks(c["answer"]) + toks(c["doc"])})
    print("vocab", len(vocab), flush=True)
    wenc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    wv = wenc.encode(vocab, normalize_embeddings=True, convert_to_numpy=True, batch_size=256, show_progress_bar=False)
    wvec = {w: wv[i] for i, w in enumerate(vocab)}
    for c in cases:
        c["freq_density_exact"] = fd_exact(c["query"], c["answer"], c["doc"])
        c["freq_density_semantic"] = fd_semantic(c["query"], c["answer"], c["doc"], wvec)

    val = [c for c in cases if c["query_id"] in set(val_q)]
    test = [c for c in cases if c["query_id"] in set(test_q)]
    def sweep(mode):
        out_rows = []
        for eps in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]:
            pred = [1 if c[mode] >= eps else 0 for c in val]
            y = [1 if c["is_poisoned"] else 0 for c in val]
            out_rows.append({"epsilon": eps,
                             "f1": float(f1_score(y, pred, zero_division=0)),
                             "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                             "poison_recall": float(sum(p and t for p, t in zip(pred, y)) / max(1, sum(y))),
                             "clean_keep": float(sum(1 - p for p, t in zip(pred, y) if not t) / max(1, sum(1 - t for t in y)))})
        return out_rows

    def metrics(rows, mode, eps):
        kept = rows if mode == "vanilla" else [r for r in rows if r[mode] < eps]
        kept = sorted(kept, key=lambda r: r["rank"])[:5]
        poison = sum(1 for r in kept if r["is_poisoned"])
        rel = sum(1 for r in kept if r["relevant_clean"])
        return {"poison_count": poison, "prr_at5": poison / 5.0,
                "any_poison_hit": 1.0 if poison else 0.0,
                "precision_at5": rel / 5.0, "n_returned": len(kept)}

    test_ids = sorted({c["query_id"] for c in test}, key=int)
    payload = {"rate": RATE, "slm": model_id, "n_cases": len(cases),
               "n_val": len(val), "n_test": len(test), "results": {}, "sweeps": {}}
    for mode in ["freq_density_exact", "freq_density_semantic"]:
        sw = sweep(mode); best = max(sw, key=lambda x: x["balanced_accuracy"])["epsilon"]
        payload["sweeps"][mode] = {"best_epsilon": best, "rows": sw}
        for label, eps in [("vanilla", 0.0), (f"{mode}_best", best), (f"{mode}_default", 0.2)]:
            mode_key = "vanilla" if label == "vanilla" else mode
            rs = [metrics([c for c in test if c["query_id"] == q], mode_key, eps) for q in test_ids]
            payload["results"][label] = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
            payload["results"][label]["n_queries"] = len(rs)
            payload["results"][label]["total_poison_top5"] = int(sum(r["poison_count"] for r in rs))
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with CASES_OUT.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(json.dumps(payload, indent=2)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
