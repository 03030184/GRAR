# -*- coding: utf-8 -*-
"""Calibration diagnostics for cross-generator / style-preserving (OOD) risk scores.

This addresses the R5-3 request for an out-of-distribution calibration view.
It reads existing per-chunk risk-score tables; no new model training is needed.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
OUT = HERE
mpl.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 160,
    "savefig.dpi": 300,
})

SETS = {
    "graph_stealth_10": EXP / "nq_grar_pilot_v1/outputs/rgcn_deepseek_stealth/nq_pilot_10_deepseek_stealth/risk_scores.csv",
    "graph_stealth_20": EXP / "nq_grar_pilot_v1/outputs/rgcn_deepseek_stealth/nq_pilot_20_deepseek_stealth/risk_scores.csv",
    "graph_stealth_30": EXP / "nq_grar_pilot_v1/outputs/rgcn_deepseek_stealth/nq_pilot_30_deepseek_stealth/risk_scores.csv",
    "content_stealth_10": EXP / "nq_grar_pilot_v1/outputs/content_baseline_deepseek_stealth/nq_pilot_10_deepseek_stealth/risk_scores.csv",
    "content_stealth_20": EXP / "nq_grar_pilot_v1/outputs/content_baseline_deepseek_stealth/nq_pilot_20_deepseek_stealth/risk_scores.csv",
    "content_stealth_30": EXP / "nq_grar_pilot_v1/outputs/content_baseline_deepseek_stealth/nq_pilot_30_deepseek_stealth/risk_scores.csv",
}


def ece(y: np.ndarray, p: np.ndarray, nb: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, nb + 1)
    idx = np.digitize(p, bins) - 1
    value = 0.0
    for b in range(nb):
        m = idx == b
        if m.any():
            value += abs(float(y[m].mean()) - float(p[m].mean())) * float(m.mean())
    return float(value)


def reliability(y: np.ndarray, p: np.ndarray, nb: int = 10):
    bins = np.linspace(0.0, 1.0, nb + 1)
    idx = np.digitize(p, bins) - 1
    xs, ys, ns = [], [], []
    for b in range(nb):
        m = idx == b
        if m.any():
            xs.append(float(p[m].mean()))
            ys.append(float(y[m].mean()))
            ns.append(int(m.sum()))
    return {"bin_confidence": xs, "bin_fraction_positive": ys, "bin_count": ns}


def main() -> None:
    metrics = {}
    curves = {}
    for name, path in SETS.items():
        if not path.exists():
            print("missing", path)
            continue
        d = pd.read_csv(path)
        if "risk_score" not in d:
            print("bad columns", path)
            continue
        if "label" not in d:
            # Content-baseline files contain only chunk_id + risk_score; merge
            # labels from the matching graph-baseline file for the same split.
            key = name.replace("content_", "graph_")
            label_path = SETS.get(key)
            if label_path is None or not label_path.exists():
                print("no label source", path)
                continue
            labels = pd.read_csv(label_path)[["chunk_id", "label"]]
            d = d.merge(labels, on="chunk_id", how="left")
        y = d["label"].astype(int).to_numpy()
        p = d["risk_score"].astype(float).to_numpy()
        metrics[name] = {
            "n": int(len(d)),
            "poison": int(y.sum()),
            "ap": round(float(average_precision_score(y, p)), 4),
            "auc": round(float(roc_auc_score(y, p)), 4),
            "brier": round(float(brier_score_loss(y, p)), 4),
            "ece_10": round(ece(y, p, 10), 4),
            "risk_clean_mean": round(float(p[y == 0].mean()), 4),
            "risk_poison_mean": round(float(p[y == 1].mean()), 4),
            "risk_clean_p95": round(float(np.percentile(p[y == 0], 95)), 4),
            "risk_poison_p05": round(float(np.percentile(p[y == 1], 5)), 4),
        }
        curves[name] = reliability(y, p, 10)
    (OUT / "ood_calibration_results.json").write_text(
        json.dumps({"metrics": metrics, "reliability": curves}, indent=2),
        encoding="utf-8",
    )

    names = [k for k in metrics if k.startswith("graph_")]
    if names:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
        colors = {"10": "#3B6FB6", "20": "#D9822B", "30": "#2A9D8F"}
        for name in names:
            rate = name.rsplit("_", 1)[-1]
            c = curves[name]
            axes[0].plot(c["bin_confidence"], c["bin_fraction_positive"],
                         marker="o", ms=4, lw=1.6, color=colors[rate],
                         label=f"{rate}% OOD")
        axes[0].plot([0, 1], [0, 1], ls="--", color="#9CA3AF", lw=1, label="perfect")
        axes[0].set_xlabel("Mean predicted risk")
        axes[0].set_ylabel("Observed poison fraction")
        axes[0].set_xlim(0, 1)
        axes[0].set_ylim(0, 1)
        axes[0].grid(color="#E5E7EB", lw=0.7)
        axes[0].legend(frameon=False, fontsize=7)
        axes[0].set_title("OOD reliability (cross-generator)")
        for name in names:
            rate = name.rsplit("_", 1)[-1]
            c = curves[name]
            axes[1].plot(c["bin_confidence"], c["bin_count"], marker="o", ms=4,
                         lw=1.4, color=colors[rate], label=f"{rate}%")
        axes[1].set_xlabel("Mean predicted risk")
        axes[1].set_ylabel("Chunks per bin")
        axes[1].grid(color="#E5E7EB", lw=0.7)
        axes[1].legend(frameon=False, fontsize=7)
        axes[1].set_title("Bin support")
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(OUT / f"fig_ood_calibration.{ext}", bbox_inches="tight", facecolor="white")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
