# -*- coding: utf-8 -*-
"""Clean-only kNN distance baseline for label-free risk scoring.

Uses only clean training chunks as the reference set; test poison labels are used
for evaluation only, never for fitting or threshold selection.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3] / "gnn/unified_sparse_rgcn/processed"
OUT = Path(__file__).resolve().parent / "knn_label_free_results.json"


def main() -> None:
    rows = []
    for rate in ("10", "20", "30"):
        d = ROOT / f"poison_rate_{rate}"
        x = np.load(d / "node_features.npy")[:, :384].astype(np.float32)
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)
        labels = np.load(d / "node_labels.npy").astype(int)
        chunk = np.load(d / "chunk_mask.npy").astype(bool)
        train = np.load(d / "train_mask.npy").astype(bool)
        test = np.load(d / "test_mask.npy").astype(bool)
        ref = np.where(chunk & train & (labels == 0))[0]
        idx = np.where(chunk & test)[0]
        score = 1.0 - (x[idx] @ x[ref].T).max(axis=1)
        y = labels[idx]
        rows.append({
            "rate": int(rate),
            "n_test": int(len(idx)),
            "poison": int(y.sum()),
            "knn_ap": round(float(average_precision_score(y, score)), 4),
            "knn_auc": round(float(roc_auc_score(y, score)), 4),
        })
        print(rate, rows[-1])
    OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
