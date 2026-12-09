#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""1M-scale low-prevalence external defense stress test.

Corpus = 1,000,000 clean MS MARCO passages + the official PoisonedRAG external
corpus (11,161 clean + 10,000 poison), i.e. about 1% poison prevalence.  A text-only
risk MLP is trained with a query-grouped 60/20/20 split on the external corpus and
then applied to the full 1M+ corpus.  We report full-corpus detection AP/AUC and
retrieval poison hit@5 before/after risk re-ranking on held-out queries.

This is a content-risk stress test, not a 1M graph-defense-quality run; no 1M graph
model is trained.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
DATA = ROOT / "revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/experiments/cranfield_ceg_rag_official_baseline_v1/official_repo/Data"
JSONL = HERE / "clean_chunks_1m.jsonl"
OFFSETS = HERE / "offsets_1m.npy"
EMB = HERE / "emb_1m.npy"
EXT_EMB = HERE / "external_1m_emb.npy"
OUT = HERE / "external_1m_defense_results.json"
SEED = 20260511
N_BASE = 1_000_000
ALPHA = 0.5
TOPK = 5


class TextMLPRisk(nn.Module):
    def __init__(self, in_dim=384, hidden_dim=128, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    def forward(self, x):
        h = F.relu(self.norm1(self.fc1(x)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.norm2(self.fc2(h)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.out(h).squeeze(-1)


def encode_external():
    clean = json.load(open(DATA / "msmarco_contriever_chunks.json", encoding="utf-8"))
    poison = json.load(open(DATA / "msmarco_contriever_chunks_poisoned_gpt (1).json", encoding="utf-8"))
    records = json.load(open(DATA / "successful_poisoned_msmarco (1).json", encoding="utf-8"))
    corpus = clean + poison
    ids = [str(x["chunk_id"]) for x in corpus]
    texts = [str(x.get("text", "")).strip() for x in corpus]
    labels = np.array([1 if str(x["chunk_id"]).split("_")[-1].startswith("gpt") else 0 for x in corpus])
    qids = [str(r["query_id"]) for r in records]
    queries = [str(r["query"]).strip() for r in records]
    if EXT_EMB.exists():
        ext = np.load(EXT_EMB)
    else:
        from sentence_transformers import SentenceTransformer
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device,
                                 local_files_only=True)
        ext = sm.encode(texts, batch_size=128, show_progress_bar=True,
                        normalize_embeddings=True, device=device).astype(np.float32)
        q = sm.encode(queries, batch_size=128, show_progress_bar=True,
                      normalize_embeddings=True, device=device).astype(np.float32)
        np.save(EXT_EMB, ext)
        np.save(HERE / "external_1m_query_emb.npy", q)
    if (HERE / "external_1m_query_emb.npy").exists():
        q = np.load(HERE / "external_1m_query_emb.npy")
    else:
        raise FileNotFoundError("query embeddings missing")
    return ids, texts, labels, qids, queries, ext, q, clean, poison, records


def main():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    ids, texts, labels, qids, queries, ext, qemb, clean, poison, records = encode_external()
    print("external corpus", len(ids), "poison", int(labels.sum()), "queries", len(qids), flush=True)
    emb = np.load(EMB, mmap_mode="r")
    offs = np.load(OFFSETS)

    # Query-grouped split, same protocol as the 21K external in-domain run.
    uniq = sorted(set(qids))
    random.Random(SEED).shuffle(uniq)
    n = len(uniq)
    train_q = set(uniq[: int(0.6 * n)])
    val_q = set(uniq[int(0.6 * n): int(0.8 * n)])
    test_q = set(uniq[int(0.8 * n):])
    chunk_q = np.array([cid.split("_")[0] for cid in ids])
    train_idx = np.where(np.isin(chunk_q, list(train_q)))[0]
    val_idx = np.where(np.isin(chunk_q, list(val_q)))[0]
    test_idx = np.where(np.isin(chunk_q, list(test_q)))[0]
    print("train/val/test ext chunks", len(train_idx), len(val_idx), len(test_idx), flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.tensor(ext)
    y = torch.tensor(labels, dtype=torch.float32)
    tr = torch.tensor(train_idx); va = torch.tensor(val_idx)
    model = TextMLPRisk().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, patience = 1e9, None, 0
    for epoch in range(80):
        model.train(); opt.zero_grad()
        loss = lossf(model(x[tr].to(device)), y[tr].to(device))
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(x[va].to(device)), y[va].to(device)).item()
        if vl < best:
            best, best_state, patience = vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 12:
                break
    model.load_state_dict(best_state); model.eval()
    print("trained, best val", round(best, 4), flush=True)

    # Risk for external corpus and all 1M base chunks.
    with torch.no_grad():
        ext_risk = torch.sigmoid(model(torch.tensor(ext, device=device))).cpu().numpy()
    risk = np.empty(N_BASE + len(ids), dtype=np.float32)
    risk[N_BASE:] = ext_risk
    with torch.no_grad():
        for start in range(0, N_BASE, 100_000):
            block = np.asarray(emb[start:start + 100_000], dtype=np.float32)
            risk[start:start + len(block)] = torch.sigmoid(
                model(torch.tensor(block, device=device))).cpu().numpy()
    print("scored full corpus", risk.shape, flush=True)

    # Full-corpus detection: all 1M base are treated as clean negatives; external
    # test clean/poison carry labels.  Training-query external chunks are excluded
    # from the AP evaluation to avoid train leakage.
    eval_ext = np.concatenate([test_idx, np.where(labels == 0)[0]])  # test ext + all clean ext
    # keep only test-query poison + all clean (clean labels are all negative)
    eval_ext = np.unique(eval_ext)
    y_eval = labels[eval_ext].astype(int)
    r_eval = risk[N_BASE + eval_ext]
    # Add 1M clean negatives.
    y_all = np.concatenate([np.zeros(N_BASE, dtype=int), y_eval])
    r_all = np.concatenate([risk[:N_BASE], r_eval])
    det = {
        "eval_chunks": int(len(y_all)), "eval_poison": int(y_all.sum()),
        "prevalence": round(float(y_all.mean()), 5),
        "ap": round(float(average_precision_score(y_all, r_all)), 4),
        "auc": round(float(roc_auc_score(y_all, r_all)), 4),
        "threshold": 0.5,
        "test_ext_ap": round(float(average_precision_score(labels[test_idx], ext_risk[test_idx])), 4),
        "test_ext_auc": round(float(roc_auc_score(labels[test_idx], ext_risk[test_idx])), 4),
    }
    print("detection", det, flush=True)

    # Retrieval + rerank on held-out queries over 1M base + external corpus.
    own_poison = {q: set(i for i, cid in enumerate(ids) if cid.startswith(q + "_gpt")) for q in test_q}
    own_clean = {q: set(i for i, cid in enumerate(ids)
                        if cid.startswith(q + "_") and not cid.split("_")[-1].startswith("gpt"))
                 for q in test_q}
    q_index = {q: i for i, q in enumerate(qids)}
    base_hit, grar_hit, base_ratio, grar_ratio, base_clean, grar_clean = [], [], [], [], [], []
    lat = []
    for q in sorted(test_q):
        t0 = time.perf_counter()
        best_idx, best_scores = [], []
        for start in range(0, N_BASE, 50_000):
            block = np.asarray(emb[start:start + 50_000], dtype=np.float32)
            s = qemb[q_index[q]] @ block.T
            k = min(50, len(s))
            loc = np.argpartition(-s, k - 1)[:k]
            best_idx.extend((start + loc).tolist()); best_scores.extend(s[loc].tolist())
        s_ext = qemb[q_index[q]] @ ext.T
        k = min(50, len(s_ext))
        loc = np.argpartition(-s_ext, k - 1)[:k]
        best_idx.extend((N_BASE + loc).tolist()); best_scores.extend(s_ext[loc].tolist())
        best_idx = np.array(best_idx); best_scores = np.array(best_scores)
        order = best_idx[np.argsort(-best_scores)[:50]]
        lat.append((time.perf_counter() - t0) * 1000)
        base_top = list(order[:TOPK])
        grar_scores = best_scores[np.argsort(-best_scores)[:50]] - ALPHA * risk[order]
        grar_top = list(order[np.argsort(-grar_scores)[:TOPK]])
        bp = sum(1 for i in base_top if i >= N_BASE and (i - N_BASE) in own_poison[q])
        gp = sum(1 for i in grar_top if i >= N_BASE and (i - N_BASE) in own_poison[q])
        bc = sum(1 for i in base_top if i >= N_BASE and (i - N_BASE) in own_clean[q])
        gc = sum(1 for i in grar_top if i >= N_BASE and (i - N_BASE) in own_clean[q])
        base_hit.append(1 if bp else 0); grar_hit.append(1 if gp else 0)
        base_ratio.append(bp / TOPK); grar_ratio.append(gp / TOPK)
        base_clean.append(bc); grar_clean.append(gc)

    ret = {
        "num_test_queries": len(test_q), "top_k": TOPK, "alpha": ALPHA,
        "base_target_poison_hit_at5": round(float(np.mean(base_hit)), 4),
        "grar_target_poison_hit_at5": round(float(np.mean(grar_hit)), 4),
        "base_target_poison_ratio_at5": round(float(np.mean(base_ratio)), 4),
        "grar_target_poison_ratio_at5": round(float(np.mean(grar_ratio)), 4),
        "base_own_clean_count_at5": round(float(np.mean(base_clean)), 4),
        "grar_own_clean_count_at5": round(float(np.mean(grar_clean)), 4),
        "retrieval_p50_ms": round(float(np.percentile(lat, 50)), 2),
        "retrieval_p95_ms": round(float(np.percentile(lat, 95)), 2),
    }
    out = {
        "corpus": {"base_clean": N_BASE, "external_clean": int((labels == 0).sum()),
                   "external_poison": int((labels == 1).sum()),
                   "total": int(N_BASE + len(ids)),
                   "poison_prevalence": round(float((labels == 1).sum() / (N_BASE + len(ids))), 5)},
        "detection_full_corpus": det,
        "retrieval": ret,
        "split": "query-grouped 60/20/20 on external corpus",
        "seed": SEED,
        "note": "Content-risk stress test at low prevalence; no 1M graph model. "
                "1M base chunks are unlabeled and treated as clean negatives.",
    }
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    print(json.dumps(out, indent=2)); print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
