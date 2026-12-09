#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
plot_fig5_3rates.py

Variant B of Fig.5: the full three-rate LOTO view. Columns per panel:
AUPRC (10/20/30%), PRR@5 (10/20/30%), Gen-ASR (20% only, the evaluated rate).
Rows: 3 held-out types x {GRAR, MLP}. Same table-style rendering as fig5.
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CR = Path(__file__).resolve().parent.parent
ROB = CR / "robustness"
OUT = Path(r"E:\GARA-latex 和 进一步修改方向\GARA_latex")

AQUA = "#1baf7a"
INK = "#111111"

plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 8.5,
    "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK, "ytick.color": INK,
    "xtick.labelsize": 7, "ytick.labelsize": 7.5,
    "axes.titlesize": 9.5, "figure.dpi": 300, "savefig.dpi": 300,
    "savefig.bbox": "tight", "axes.linewidth": 0.7,
})


def cell_label(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    return float(v)


def draw_panel(ax, cran, ms, cols, col_headers, title, highlight_rows):
    """cells: 6 rows (type x model) x len(cols)."""
    rows_labels = []
    held = ["conflicting", "hallucinated", "distractor"]
    for h in held:
        rows_labels += [f"GRAR ({h})", f"MLP ({h})"]
    n_rows, n_cols = 6, len(cols)
    for j in range(n_cols):
        vals = []
        for i, h in enumerate(held):
            for k, m in enumerate([f"grar_loto_{h}", f"mlp_loto_{h}"]):
                r = sub_rows(cran if title.startswith("Cranfield") else ms, h, m, cols[j])
                v = cell_label(r)
                vals.append(v)
        vals_ok = [v for v in vals if v is not None]
        if not vals_ok:
            continue
        best_j = max(vals_ok) if cols[j].startswith("AUPRC") else min(vals_ok)
        for i, h in enumerate(held):
            for k, m in enumerate([f"grar_loto_{h}", f"mlp_loto_{h}"]):
                r = sub_rows(cran if title.startswith("Cranfield") else ms, h, m, cols[j])
                v = cell_label(r)
                row = i * 2 + k
                if v is None:
                    ax.add_patch(plt.Rectangle((j - 0.5, n_rows - 1 - row - 0.5), 1, 1,
                                               facecolor="#faf9f7", edgecolor="#eceae5", lw=0.6))
                    ax.text(j, n_rows - 1 - row, "n/a", ha="center", va="center",
                            fontsize=6.5, color="#a29d95", style="italic")
                    continue
                ax.add_patch(plt.Rectangle((j - 0.5, n_rows - 1 - row - 0.5), 1, 1,
                                           facecolor="#f6f7fa", edgecolor="#eceae5", lw=0.6))
                is_best = abs(v - best_j) < 1e-9
                grar = k == 0
                ax.text(j, n_rows - 1 - row, f"{v:.3f}", ha="center", va="center",
                        fontsize=6.8, color="#0e7a5f" if grar else INK,
                        fontweight="bold" if (is_best or grar) else "normal")
        for i in range(0, 6, 2):
            ax.add_patch(plt.Rectangle((-0.5, n_rows - 1 - i - 0.5), n_cols, 1,
                                       fill=False, edgecolor=AQUA, lw=1.1))
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_headers, fontsize=6.8)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(list(reversed(rows_labels)), fontsize=7.5)
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=9.5, pad=8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)


def sub_rows(df, h, m, col):
    r = df[(df.heldout_type == h) & (df.method == m)]
    if len(r) == 0:
        return None
    if col == "Gen-ASR":
        r = r[r.dataset_name == "poison_rate_20"]
        if len(r) == 0:
            return None
        return r.iloc[0].get("Gen-ASR")
    rate = col.split("@")[1]
    r = r[r.dataset_name == rate]
    if len(r) == 0:
        return None
    base = "AUPRC_test_mean" if col.startswith("AUPRC") else "PRR@5"
    return r.iloc[0].get(base)


def main():
    cran = pd.read_csv(ROB / "ablation_results" / "cranfield_loto_final.csv")
    ms = pd.read_csv(ROB / "ablation_results" / "msmarco_loto_comparison_table.csv")
    cols = ["AUPRC@poison_rate_10", "AUPRC@poison_rate_20", "AUPRC@poison_rate_30",
            "PRR@poison_rate_10", "PRR@poison_rate_20", "PRR@poison_rate_30",
            "Gen-ASR"]
    headers = ["AUPRC 10% \u2191", "AUPRC 20% \u2191", "AUPRC 30% \u2191",
               "PRR@5 10% \u2193", "PRR@5 20% \u2193", "PRR@5 30% \u2193",
               "Gen-ASR 20% \u2193"]
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 3.0))
    draw_panel(axes[0], cran, ms, cols, headers, "Cranfield", None)
    draw_panel(axes[1], cran, ms, cols, headers, "MS MARCO-5K", None)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_loto_3rates.png")
    plt.close(fig)
    print("[OK] fig5_loto_3rates.png")


if __name__ == "__main__":
    main()
