#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Label-efficiency on the external official PoisonedRAG MS MARCO corpus."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
DATA = ROOT / "revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/experiments/cranfield_ceg_rag_official_baseline_v1/official_repo/Data"
OUT = HERE / "label_efficiency_external_results.json"
FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]
SEEDS = [42, 123, 2026]
SPLIT_SEED = 20260511


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(384, 128); self.n1 = nn.LayerNorm(128)
        self.fc2 = nn.Linear(128, 128); self.n2 = nn.LayerNorm(128)
        self.out = nn.Linear(128, 1)

    def forward(self, x):
        h = F.relu(self.n1(self.fc1(x))); h = F.dropout(h, 0.2, self.training)
        h = F.relu(self.n2(self.fc2(h))); h = F.dropout(h, 0.2, self.training)
        return self.out(h).squeeze(-1)


def train(x, y, tr, va, te, seed, device):
    torch.manual_seed(seed); np.random.seed(seed)
    m = MLP().to(device); opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.tensor(x); yt = torch.tensor(y, dtype=torch.float32)
    tr_t = torch.tensor(tr); va_t = torch.tensor(va); te_t = torch.tensor(te)
    pos = float((y[tr] == 1).sum()); neg = float((y[tr] == 0).sum())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / max(1, pos)], device=device))
    best, state, bad = 1e9, None, 0
    for _ in range(80):
        m.train(); opt.zero_grad()
        loss = lossf(m(xt[tr_t].to(device)), yt[tr_t].to(device))
        loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            vl = lossf(m(xt[va_t].to(device)), yt[va_t].to(device)).item()
        if vl < best:
            best, state, bad = vl, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 12: break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        p = torch.sigmoid(m(xt.to(device))).cpu().numpy()
    pred = (p[te] >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y[te], pred, average="binary", zero_division=0)
    return p, {"ap": round(float(average_precision_score(y[te], p[te])), 4),
               "auc": round(float(roc_auc_score(y[te], p[te])), 4),
               "precision": round(float(pr), 4), "recall": round(float(rc), 4), "f1": round(float(f1), 4)}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clean = json.load(open(DATA / "msmarco_contriever_chunks.json", encoding="utf-8"))
    poison = json.load(open(DATA / "msmarco_contriever_chunks_poisoned_gpt (1).json", encoding="utf-8"))
    records = json.load(open(DATA / "successful_poisoned_msmarco (1).json", encoding="utf-8"))
    corpus = clean + poison
    ids = [str(x["chunk_id"]) for x in corpus]
    texts = [str(x.get("text", "")).strip() for x in corpus]
    y_all = np.array([1 if str(x["chunk_id"]).split("_")[-1].startswith("gpt") else 0 for x in corpus])
    qids = [str(r["query_id"]) for r in records]
    queries = [str(r["query"]).strip() for r in records]

    from sentence_transformers import SentenceTransformer
    sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=device)
    x = sm.encode(texts, batch_size=128, show_progress_bar=True, normalize_embeddings=True, device=device).astype(np.float32)
    qemb = sm.encode(queries, batch_size=128, show_progress_bar=True, normalize_embeddings=True, device=device).astype(np.float32)

    uniq = sorted(set(qids)); random.Random(SPLIT_SEED).shuffle(uniq); n = len(uniq)
    train_q = set(uniq[: int(0.6 * n)]); val_q = set(uniq[int(0.6 * n): int(0.8 * n)]); test_q = set(uniq[int(0.8 * n):])
    cq = np.array([cid.split("_")[0] for cid in ids])
    tr_all = np.where(np.isin(cq, list(train_q)))[0]
    va = np.where(np.isin(cq, list(val_q)))[0]
    te = np.where(np.isin(cq, list(test_q)))[0]
    pos_all = tr_all[y_all[tr_all] == 1]; neg_all = tr_all[y_all[tr_all] == 0]
    print("train pos/neg", len(pos_all), len(neg_all), "test pos/neg", int(y_all[te].sum()), int((1 - y_all[te]).sum()), flush=True)
    rows = []
    for frac in FRACTIONS:
        sup, pse = [], []
        for seed in SEEDS:
            rng = np.random.RandomState(seed)
            n_pos = max(1, int(round(frac * len(pos_all))))
            n_neg = max(1, int(round(frac * len(neg_all))))
            lab = np.concatenate([rng.choice(pos_all, n_pos, replace=False),
                                  rng.choice(neg_all, n_neg, replace=False)])
            p, m = train(x, y_all, lab, va, te, seed, device)
            sup.append(m)
            unl = np.setdiff1d(tr_all, lab)
            pseudo = np.concatenate([lab, unl[p[unl] >= 0.95], unl[p[unl] <= 0.05]])
            _, m2 = train(x, y_all, pseudo, va, te, seed + 1000, device)
            pse.append(m2)
        rows.append({"fraction": frac, "n_pos": int(max(1, int(round(frac * len(pos_all))))),
                     "n_neg": int(max(1, int(round(frac * len(neg_all))))),
                     "supervised": {k: round(float(np.mean([m[k] for m in sup])), 4) for k in sup[0]},
                     "pseudo": {k: round(float(np.mean([m[k] for m in pse])), 4) for k in pse[0]}})
        print(frac, rows[-1]["supervised"], rows[-1]["pseudo"], flush=True)
    json.dump(rows, open(OUT, "w", encoding="utf-8"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
