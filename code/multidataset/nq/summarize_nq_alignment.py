# -*- coding: utf-8 -*-
"""Detection alignment table + calibration for NQ GRAR."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RATES = [("01", "1%"), ("05", "5%"), ("10", "10%"), ("20", "20%"), ("30", "30%")]
MODELS = {
    "R-GCN": lambda d: HERE / "outputs" / "rgcn" / d / "gnn_detection_summary.json",
    "MLP": lambda d: HERE / "outputs" / "mlp" / d / "mlp_textonly" / "gnn_detection_summary.json",
    "shuffled": lambda d: HERE / "outputs" / "rgcn_shuffled" / f"{d}_shuffled" / "gnn_detection_summary.json",
    "no-mask": lambda d: HERE / "outputs" / "rgcn_nomask" / d / "gnn_detection_summary.json",
}


def mean_std(path):
    d = json.loads(path.read_text(encoding="utf-8"))
    ap = [s["split_metrics"]["test"]["ap"] for s in d["seed_summaries"]]
    auc = [s["split_metrics"]["test"]["auc"] for s in d["seed_summaries"]]
    return float(np.mean(ap)), float(np.std(ap, ddof=1)), float(np.mean(auc)), len(ap)


def ece(y, p, bins=10):
    y = np.asarray(y); p = np.asarray(p)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= 1)
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def calibration(dataset):
    path = HERE / "outputs" / "rgcn" / dataset / "risk_scores.csv"
    y, p = [], []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            y.append(int(r["label"])); p.append(float(r["risk_score"]))
    y = np.array(y); p = np.array(p)
    return {"brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p), "n": len(y), "pos": int(y.sum())}


def main():
    lines = ["# NQ GRAR Detection Alignment", "", "| Rate | model | AP (mean±sd) | AUC |", "|---|---|---:|---:|"]
    out = {}
    for rate, label in RATES:
        ds = f"nq_pilot_{rate}"
        out[label] = {}
        for model, fn in MODELS.items():
            path = fn(ds)
            if not path.exists():
                continue
            ap, sd, auc, n = mean_std(path)
            out[label][model] = {"ap": ap, "sd": sd, "auc": auc, "seeds": n}
            lines.append(f"| {label} | {model} | {ap:.3f} ± {sd:.3f} | {auc:.3f} |")
        cal = calibration(ds)
        out[label]["calibration"] = cal
        lines.append(f"| {label} | calibration | Brier {cal['brier']:.3f}, ECE {cal['ece']:.3f} | - |")
    (HERE / "NQ_ALIGNMENT_DETECTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "NQ_ALIGNMENT_DETECTION.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote NQ_ALIGNMENT_DETECTION.md")


if __name__ == "__main__":
    main()
