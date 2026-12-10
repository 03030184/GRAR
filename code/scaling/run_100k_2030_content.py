# -*- coding: utf-8 -*-
"""100K 20/30% content-risk boundary.

This is a real 100K defense-quality tier, but it is content-risk only, not a
heterogeneous-graph R-GCN run. It uses 100K clean MS MARCO passages plus a random
20K/30K subset of the 100K LoRA-generated poison. The text-only MLP is trained on
training-query poison + clean chunks and evaluated on held-out queries.
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
L = ROOT / "revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/experiments/llama_lora_poison_v1"
DATA = ROOT / "revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/experiments/cranfield_ceg_rag_official_baseline_v1/official_repo/Data"
EMB = HERE / "emb_1m.npy"
QEMB = HERE / "external_1m_query_emb.npy"
POISON = L / "generated_100k.jsonl"
PEMB = HERE / "poison_100k_emb.npy"
SEED = 20260511
TOPK = 5
ALPHA = 0.5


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


def run(rate: float, n_clean: int) -> dict:
    n_poison = int(round(n_clean * rate / (1 - rate)))
    print(f"== rate={rate} clean={n_clean} poison={n_poison} ==", flush=True)
    poison = [json.loads(l) for l in POISON.open(encoding="utf-8") if l.strip()]
    assert len(poison) == 100_000
    rng = np.random.default_rng(SEED)
    keep = np.sort(rng.choice(len(poison), size=n_poison, replace=False))
    poison = [poison[i] for i in keep]
    pemb = np.load(PEMB)[keep].astype(np.float32)

    records = json.load(open(DATA / "successful_poisoned_msmarco (1).json", encoding="utf-8"))
    qids = [str(r["query_id"]) for r in records]
    uniq = sorted(set(qids))
    random.Random(SEED).shuffle(uniq)
    n = len(uniq)
    train_q = set(uniq[: int(0.6 * n)])
    val_q = set(uniq[int(0.6 * n): int(0.8 * n)])
    test_q = set(uniq[int(0.8 * n):])

    emb = np.load(EMB, mmap_mode="r")
    qemb = np.load(QEMB).astype(np.float32)
    qidx = {q: i for i, q in enumerate(qids)}
    poison_q = np.array([x["qid"] for x in poison])
    train_poison = np.where(np.isin(poison_q, list(train_q)))[0]
    val_poison = np.where(np.isin(poison_q, list(val_q)))[0]
    test_poison = np.where(np.isin(poison_q, list(test_q)))[0]
    print("poison split", len(train_poison), len(val_poison), len(test_poison), flush=True)

    rng = np.random.default_rng(SEED)
    clean_train = np.sort(rng.choice(n_clean, size=min(40000, n_clean // 2), replace=False))
    clean_val = np.sort(rng.choice(n_clean, size=min(10000, n_clean // 5), replace=False))
    x_tr = torch.tensor(np.concatenate([pemb[train_poison], np.asarray(emb[clean_train])]))
    y_tr = torch.cat([torch.ones(len(train_poison)), torch.zeros(len(clean_train))])
    x_va = torch.tensor(np.concatenate([pemb[val_poison], np.asarray(emb[clean_val])]))
    y_va = torch.cat([torch.ones(len(val_poison)), torch.zeros(len(clean_val))])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = TextMLPRisk().to(device)
    x_tr, y_tr, x_va, y_va = x_tr.to(device), y_tr.to(device), x_va.to(device), y_va.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, patience = 1e9, None, 0
    for epoch in range(80):
        model.train(); opt.zero_grad()
        loss = lossf(model(x_tr), y_tr); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): vl = lossf(model(x_va), y_va).item()
        if vl < best:
            best, best_state, patience = vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= 12: break
    model.load_state_dict(best_state); model.eval()

    risk = np.empty(n_clean + n_poison, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_clean, 20000):
            b = np.asarray(emb[s:s + 20000], dtype=np.float32)
            risk[s:s + len(b)] = torch.sigmoid(model(torch.tensor(b, device=device))).cpu().numpy()
        risk[n_clean:] = torch.sigmoid(model(torch.tensor(pemb, device=device))).cpu().numpy()

    y = np.concatenate([np.ones(len(test_poison)), np.zeros(n_clean, dtype=int)])
    r = np.concatenate([risk[n_clean + test_poison], risk[:n_clean]])
    det = {"test_poison": int(len(test_poison)), "clean": int(n_clean),
           "prevalence": round(float(y.mean()), 5),
           "ap": round(float(average_precision_score(y, r)), 4),
           "auc": round(float(roc_auc_score(y, r)), 4)}

    own = {q: set((n_clean + int(i)) for i in test_poison if poison[int(i)]["qid"] == q) for q in test_q}
    base_hit, grar_hit, base_ratio, grar_ratio, lat = [], [], [], [], []
    for q in sorted(test_q):
        if q not in qidx: continue
        t = time.perf_counter()
        best_i, best_s = [], []
        for s in range(0, n_clean, 20000):
            b = np.asarray(emb[s:s + 20000], dtype=np.float32)
            sc = qemb[qidx[q]] @ b.T
            k = min(50, len(sc)); loc = np.argpartition(-sc, k - 1)[:k]
            best_i.extend((s + loc).tolist()); best_s.extend(sc[loc].tolist())
        scp = qemb[qidx[q]] @ pemb.T
        k = min(50, len(scp)); loc = np.argpartition(-scp, k - 1)[:k]
        best_i.extend((n_clean + loc).tolist()); best_s.extend(scp[loc].tolist())
        best_i = np.array(best_i); best_s = np.array(best_s)
        order = best_i[np.argsort(-best_s)[:50]]
        lat.append((time.perf_counter() - t) * 1000)
        base = list(order[:TOPK])
        rs = best_s[np.argsort(-best_s)[:50]] - ALPHA * risk[order]
        grar = list(order[np.argsort(-rs)[:TOPK]])
        bp = sum(1 for i in base if i in own[q]); gp = sum(1 for i in grar if i in own[q])
        base_hit.append(1 if bp else 0); grar_hit.append(1 if gp else 0)
        base_ratio.append(bp / TOPK); grar_ratio.append(gp / TOPK)
    ret = {"num_queries": len(base_hit), "top_k": TOPK, "alpha": ALPHA,
           "base_poison_hit_at5": round(float(np.mean(base_hit)), 4),
           "grar_poison_hit_at5": round(float(np.mean(grar_hit)), 4),
           "base_poison_ratio_at5": round(float(np.mean(base_ratio)), 4),
           "grar_poison_ratio_at5": round(float(np.mean(grar_ratio)), 4),
           "retrieval_p50_ms": round(float(np.percentile(lat, 50)), 2),
           "retrieval_p95_ms": round(float(np.percentile(lat, 95)), 2)}
    return {"corpus": {"clean": n_clean, "poison": n_poison, "total": n_clean + n_poison,
                       "poison_prevalence": round(n_poison / (n_clean + n_poison), 5)},
            "split": {"train_q": len(train_q), "val_q": len(val_q), "test_q": len(test_q)},
            "detection_test": det, "retrieval": ret,
            "note": "100K 20/30 content-risk boundary; text-only MLP, not a heterogeneous-graph R-GCN run."}


def main() -> None:
    out = {k: run(rate, n_clean) for k, rate, n_clean in [("20pct", 0.20, 80_000), ("30pct", 0.30, 70_000)]}
    path = HERE / "defense_100k_2030_content_results.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2)); print("wrote", path)


if __name__ == "__main__":
    main()
