#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Label-free anomaly detection on Cranfield qrels-free features.

Train IsolationForest on clean training chunks only, score held-out test chunks.
Reports AP/AUC and threshold metrics at 95% clean specificity. This is the
unsupervised baseline requested by R4-1, not a replacement for supervised GRAR.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_fscore_support, confusion_matrix

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
PROC = ROOT / "revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1/experiments/cranfield_no_qrels_ablation_v1/processed"
OUT = HERE / "unsupervised_results.json"
SEEDS = [42, 43, 44]


def run_rate(rate: str):
    d = PROC / f"poison_rate_{rate}_noqrels"
    x = np.load(d / "node_features.npy").astype(np.float32)
    y = np.load(d / "node_labels.npy").astype(int)
    cm = np.load(d / "chunk_mask.npy").astype(bool)
    tr = np.load(d / "train_mask.npy").astype(bool)
    te = np.load(d / "test_mask.npy").astype(bool)
    ci = np.where(cm)[0]
    tr_clean = ci[tr[ci] & (y[ci] == 0)]
    test = ci[te[ci]]
    yt = y[test]
    print(f"rate {rate}: train_clean {len(tr_clean)}, test {len(test)}, poison {int(yt.sum())}")

    rows = []
    for seed in SEEDS:
        # Embedding-only and full-feature variants.
        for name, cols in [("embedding", slice(0, 384)), ("full", slice(None))]:
            model = IsolationForest(n_estimators=300, contamination="auto",
                                    random_state=seed, n_jobs=-1)
            model.fit(x[tr_clean, cols])
            # Higher = more anomalous.
            score = -model.score_samples(x[test, cols])
            ap = average_precision_score(yt, score)
            auc = roc_auc_score(yt, score)
            thr = np.percentile(-model.score_samples(x[tr_clean, cols]), 95)
            pred = (score >= thr).astype(int)
            p, r, f1, _ = precision_recall_fscore_support(yt, pred, average="binary", zero_division=0)
            tn, fp, fn, tp = confusion_matrix(yt, pred, labels=[0, 1]).ravel()
            rows.append({"seed": seed, "features": name, "ap": float(ap), "auc": float(auc),
                         "precision": float(p), "recall": float(r), "f1": float(f1),
                         "fpr": float(fp / max(1, fp + tn)), "fnr": float(fn / max(1, fn + tp)),
                         "threshold": float(thr)})
            print(f"  seed {seed} {name}: AP {ap:.4f} AUC {auc:.4f} F1 {f1:.4f} FPR {fp/max(1,fp+tn):.4f}")
    return {"rate": rate, "num_test": int(len(test)), "num_test_poison": int(yt.sum()), "rows": rows}


def main():
    out = [run_rate(r) for r in ["10", "20", "30"]]
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
