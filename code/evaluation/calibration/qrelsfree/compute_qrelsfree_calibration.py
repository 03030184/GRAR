#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Calibration of the qrels-free R-GCN risk scores (the model used in the main
results), not the qrels-bearing reference model.

Public archival copy. Set GRAR_PROJECT_ROOT and GRAR_NOQRELS_ABLATION_ROOT
(see configs/qrelsfree_paths.example.env); checkpoints and processed graphs are
not redistributed.

Reads the frozen qrels-free risk-score tables under
cranfield_no_qrels_ablation_v1/outputs/poison_rate_*_noqrels and the matching
processed masks. Reports all-chunk and test-only metrics for the seed-mean
scores and for each seed. No training, no API.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

PROJECT = os.environ.get(
    "GRAR_PROJECT_ROOT",
    str(Path(__file__).resolve().parents[4]),
)
ABL = os.environ.get(
    "GRAR_NOQRELS_ABLATION_ROOT",
    os.path.join(PROJECT, "data", "qrelsfree_ablation"),
)
OUT = os.environ.get("GRAR_CALIBRATION_OUT", os.path.dirname(os.path.abspath(__file__)))
RATES = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
SEEDS = ["seed_mean", "seed42", "seed43", "seed44"]


def ece(y, p, nb=10):
    bins = np.linspace(0, 1, nb + 1)
    idx = np.digitize(p, bins) - 1
    e = 0.0
    for b in range(nb):
        m = idx == b
        if m.any():
            e += abs(y[m].mean() - p[m].mean()) * m.mean()
    return float(e)


def metrics(y, p):
    return {
        "n": int(len(y)),
        "poison": int(y.sum()),
        "ap": float(average_precision_score(y, p)),
        "auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "ece10": ece(y, p),
        "clean_mean": float(p[y == 0].mean()),
        "poison_mean": float(p[y == 1].mean()),
        "clean_p95": float(np.percentile(p[y == 0], 95)),
        "poison_p05": float(np.percentile(p[y == 1], 5)),
    }


def main():
    rows = []
    payload = {"source_model": "qrels-free R-GCN (18 relations; RELEVANT_TO removed)",
               "source_root": os.path.join(ABL, "outputs"),
               "rates": {}}
    for rate in RATES:
        proc = os.path.join(ABL, "processed", rate + "_noqrels")
        with open(os.path.join(proc, "node_index.json"), encoding="utf-8") as f:
            ni = json.load(f)
        with open(os.path.join(proc, "chunk_ids.json"), encoding="utf-8") as f:
            chunk_ids = json.load(f)
        id2node = {cid: ni["chunk_node_indices"][i] for i, cid in enumerate(chunk_ids)}
        masks = {s: np.load(os.path.join(proc, f"{s}_mask.npy")).astype(bool)
                 for s in ["train", "val", "test"]}
        payload["rates"][rate] = {}
        for seed in SEEDS:
            fn = "risk_scores.csv" if seed == "seed_mean" else f"risk_scores_{seed}.csv"
            d = pd.read_csv(os.path.join(ABL, "outputs", rate + "_noqrels", fn))
            node = d["chunk_id"].map(id2node).to_numpy()
            y = d["label"].astype(int).to_numpy()
            p = d["risk_score"].astype(float).to_numpy()
            payload["rates"][rate][seed] = {}
            for sample in ["all chunks (train+val+test)", "train", "val", "test (held-out)"]:
                if sample.startswith("all"):
                    yy, pp = y, p
                else:
                    key = sample.split(" ")[0]
                    m = masks[key][node]
                    yy, pp = y[m], p[m]
                mm = metrics(yy, pp)
                payload["rates"][rate][seed][sample] = mm
                rows.append({"rate": rate, "scores": seed, "sample": sample, **mm})
    with open(os.path.join(OUT, "qrelsfree_calibration.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    with open(os.path.join(OUT, "qrelsfree_calibration.csv"), "w", newline="",
              encoding="utf-8") as f:
        cols = ["rate", "scores", "sample", "n", "poison", "ap", "auc", "brier",
                "ece10", "clean_mean", "poison_mean", "clean_p95", "poison_p05"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            rr = dict(r)
            for k in ["ap", "auc", "brier", "ece10", "clean_mean", "poison_mean",
                      "clean_p95", "poison_p05"]:
                rr[k] = f"{rr[k]:.6f}"
            w.writerow(rr)
    print("qrels-free calibration (seed-mean scores):")
    for rate in RATES:
        for sample in ["all chunks (train+val+test)", "train", "val", "test (held-out)"]:
            m = payload["rates"][rate]["seed_mean"][sample]
            print(f"{rate:>15} {sample:<32} n={m['n']:>5} poison={m['poison']:>4} "
                  f"AP={m['ap']:.4f} AUC={m['auc']:.4f} Brier={m['brier']:.4f} "
                  f"ECE={m['ece10']:.4f} clean={m['clean_mean']:.4f} poisonMean={m['poison_mean']:.4f}")
    print("\nper-seed test Brier/ECE:")
    for rate in RATES:
        vals = [payload["rates"][rate][s]["test (held-out)"] for s in ["seed42", "seed43", "seed44"]]
        print(f"{rate}: Brier " + "/".join(f"{v['brier']:.4f}" for v in vals) +
              " mean=%.4f" % np.mean([v['brier'] for v in vals]) +
              " | ECE " + "/".join(f"{v['ece10']:.4f}" for v in vals) +
              " mean=%.4f" % np.mean([v['ece10'] for v in vals]))


if __name__ == "__main__":
    main()
