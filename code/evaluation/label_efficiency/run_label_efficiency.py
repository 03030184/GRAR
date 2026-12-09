#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Label-efficiency / semi-supervised risk scoring on Cranfield qrels-free data.

For each poisoning rate and label fraction, train the text-only MLP on a
class-stratified subset of the training chunks, evaluate on the fixed test
split, and optionally add high-confidence pseudo-labels from the unlabeled
training chunks (self-training).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
PROC = ROOT / "revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/experiments/cranfield_no_qrels_ablation_v1/processed"
OUT = HERE / "label_efficiency_results.json"
FRACTIONS = [0.01, 0.05, 0.10, 0.25, 0.50, 1.0]
SEEDS = [42, 43, 44]


class TextMLP(nn.Module):
    def __init__(self, in_dim=384, hidden=128, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden); self.norm1 = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, hidden); self.norm2 = nn.LayerNorm(hidden)
        self.out = nn.Linear(hidden, 1); self.dropout = dropout

    def forward(self, x):
        h = F.relu(self.norm1(self.fc1(x)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        h = F.relu(self.norm2(self.fc2(h)))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return self.out(h).squeeze(-1)


def load(rate):
    d = PROC / f"poison_rate_{rate}_noqrels"
    x = np.load(d / "node_features.npy").astype(np.float32)[:, :384]
    y = np.load(d / "node_labels.npy").astype(int)
    cm = np.load(d / "chunk_mask.npy").astype(bool)
    tr = np.load(d / "train_mask.npy").astype(bool)
    va = np.load(d / "val_mask.npy").astype(bool)
    te = np.load(d / "test_mask.npy").astype(bool)
    ci = np.where(cm)[0]
    return x, y, ci, tr, va, te


def train_model(x, y, tr_idx, va_idx, te_idx, seed, device, epochs=80, patience=12):
    torch.manual_seed(seed); np.random.seed(seed)
    model = TextMLP().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    xt = torch.tensor(x); yt = torch.tensor(y, dtype=torch.float32)
    tr = torch.tensor(tr_idx); va = torch.tensor(va_idx); te = torch.tensor(te_idx)
    pos = float((y[tr_idx] == 1).sum()); neg = float((y[tr_idx] == 0).sum())
    pos_weight = torch.tensor([neg / max(1.0, pos)], device=device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    best, best_state, bad = 1e9, None, 0
    for epoch in range(epochs):
        model.train(); opt.zero_grad()
        loss = lossf(model(xt[tr].to(device)), yt[tr].to(device))
        loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vl = lossf(model(xt[va].to(device)), yt[va].to(device)).item()
        if vl < best:
            best, best_state, bad = vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(xt.to(device))).cpu().numpy()
    return prob, best


def metrics(y, p):
    pred = (p >= 0.5).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    return {"ap": round(float(average_precision_score(y, p)), 4),
            "auc": round(float(roc_auc_score(y, p)), 4),
            "precision": round(float(pr), 4), "recall": round(float(rc), 4),
            "f1": round(float(f1), 4)}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = []
    for rate in ["10", "20", "30"]:
        x, y, ci, tr, va, te = load(rate)
        tr_idx_all = ci[tr[ci]]
        va_idx = ci[va[ci]]
        te_idx = ci[te[ci]]
        pos_all = tr_idx_all[y[tr_idx_all] == 1]
        neg_all = tr_idx_all[y[tr_idx_all] == 0]
        print(f"rate {rate}: train pos/neg {len(pos_all)}/{len(neg_all)}, val {len(va_idx)}, test {len(te_idx)}", flush=True)
        rate_rows = []
        for frac in FRACTIONS:
            ap_sup, ap_pseudo = [], []
            for seed in SEEDS:
                rng = np.random.RandomState(seed)
                n_pos = max(1, int(round(frac * len(pos_all))))
                n_neg = max(1, int(round(frac * len(neg_all))))
                lab_pos = rng.choice(pos_all, n_pos, replace=False)
                lab_neg = rng.choice(neg_all, n_neg, replace=False)
                lab = np.concatenate([lab_pos, lab_neg])
                prob, _ = train_model(x, y, lab, va_idx, te_idx, seed, device)
                m = metrics(y[te_idx], prob[te_idx])
                ap_sup.append(m)
                # Self-training: add confident pseudo-labels from unlabeled train chunks.
                unl = np.setdiff1d(tr_idx_all, lab)
                conf_pos = unl[prob[unl] >= 0.95]
                conf_neg = unl[prob[unl] <= 0.05]
                pseudo = np.concatenate([lab, conf_pos, conf_neg])
                prob2, _ = train_model(x, y, pseudo, va_idx, te_idx, seed + 1000, device)
                m2 = metrics(y[te_idx], prob2[te_idx])
                ap_pseudo.append(m2)
            rate_rows.append({
                "rate": rate, "fraction": frac,
                "n_labeled_pos": int(max(1, int(round(frac * len(pos_all))))),
                "n_labeled_neg": int(max(1, int(round(frac * len(neg_all))))),
                "supervised": {k: round(float(np.mean([m[k] for m in ap_sup])), 4) for k in ap_sup[0]},
                "pseudo": {k: round(float(np.mean([m[k] for m in ap_pseudo])), 4) for k in ap_pseudo[0]},
            })
            print(rate, frac, rate_rows[-1]["supervised"], rate_rows[-1]["pseudo"], flush=True)
        out.extend(rate_rows)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
