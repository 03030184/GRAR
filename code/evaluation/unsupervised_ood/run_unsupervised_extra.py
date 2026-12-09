#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Additional label-free baselines: One-Class SVM and a clean-only autoencoder."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.svm import OneClassSVM

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
PROC = ROOT / "revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/experiments/cranfield_no_qrels_ablation_v1/processed"
OUT = HERE / "unsupervised_extra_results.json"


def load(rate):
    d = PROC / f"poison_rate_{rate}_noqrels"
    x = np.load(d / "node_features.npy").astype(np.float32)[:, :384]
    y = np.load(d / "node_labels.npy").astype(int)
    cm = np.load(d / "chunk_mask.npy").astype(bool)
    tr = np.load(d / "train_mask.npy").astype(bool)
    te = np.load(d / "test_mask.npy").astype(bool)
    ci = np.where(cm)[0]
    return x[ci[tr[ci] & (y[ci] == 0)]], x[ci[te[ci]]], y[ci[te[ci]]]


class AE(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(384, 128), nn.ReLU(), nn.Linear(128, 32), nn.ReLU())
        self.dec = nn.Sequential(nn.Linear(32, 128), nn.ReLU(), nn.Linear(128, 384))

    def forward(self, x):
        return self.dec(self.enc(x))


def main():
    out = []
    for rate in ["10", "20", "30"]:
        xtr, xte, yte = load(rate)
        row = {"rate": rate, "num_test": len(xte), "num_poison": int(yte.sum())}
        # One-Class SVM.
        svm = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale")
        svm.fit(xtr)
        s = -svm.score_samples(xte)
        row["ocsvm_ap"] = round(float(average_precision_score(yte, s)), 4)
        row["ocsvm_auc"] = round(float(roc_auc_score(yte, s)), 4)
        # Autoencoder.
        torch.manual_seed(42)
        ae = AE()
        opt = torch.optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-5)
        x = torch.tensor(xtr)
        for epoch in range(150):
            opt.zero_grad()
            loss = nn.functional.mse_loss(ae(x), x)
            loss.backward(); opt.step()
        ae.eval()
        with torch.no_grad():
            rec = ae(torch.tensor(xte)).numpy()
        err = ((rec - xte) ** 2).mean(axis=1)
        row["ae_ap"] = round(float(average_precision_score(yte, err)), 4)
        row["ae_auc"] = round(float(roc_auc_score(yte, err)), 4)
        print(row, flush=True)
        out.append(row)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
