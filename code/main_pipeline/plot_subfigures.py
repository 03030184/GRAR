#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
plot_subfigures.py

Export each panel of the paper figures as an individual PNG so the panels can be
composed back into one figure with LaTeX subfigure/subcaption blocks.

The combined figures are still produced by plot_revision_figures.py and
plot_fig5_3rates.py; this script writes standalone sub-panels only.

Output: EN实验章节图片/subfigures/
"""

import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

CR = Path(__file__).resolve().parent.parent
ROB = CR / "robustness"
MM = Path(r"E:\GraphRAG_MSMARCO_5K") / "robustness"
OUT = CR / "EN实验章节图片" / "subfigures"

sys.path.insert(0, str(ROB))

# Reuse the shared data readers and style constants from the combined-figure
# script so the sub-panels match the paper figures exactly.
from plot_revision_figures import (  # noqa: E402
    style_ax,
    read_table,
    ci95,
    cranfield_grar_prr_per_seed,
    cranfield_ndcg_per_seed,
    msmarco_ndcg,
    msmarco_genasr,
    AQUA,
    BLUE,
    GRAY,
    INK,
)

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 8.5,
    "axes.edgecolor": "#9a968f",
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.linewidth": 0.7,
})


def draw_heatmap(ax, cells, rows, cols, highlight_rows=(), better=(1, -1, -1)):
    """Table-style panel (same look as the paper), with the GRAR-row outline bug
    fixed: every row in highlight_rows is outlined exactly once."""
    n_rows, n_cols = len(rows), len(cols)
    for j in range(n_cols):
        vals = [cells[i][j] for i in range(n_rows) if cells[i][j] is not None]
        if not vals:
            continue
        best_j = max(vals) if better[j] > 0 else min(vals)
        for i in range(n_rows):
            v = cells[i][j]
            if v is None:
                ax.add_patch(plt.Rectangle((j - 0.5, n_rows - 1 - i - 0.5), 1, 1,
                                           facecolor="#faf9f7", edgecolor="#eceae5", lw=0.6))
                ax.text(j, n_rows - 1 - i, "n/a", ha="center", va="center",
                        fontsize=7, color="#a29d95", style="italic")
                continue
            ax.add_patch(plt.Rectangle((j - 0.5, n_rows - 1 - i - 0.5), 1, 1,
                                       facecolor="#f6f7fa", edgecolor="#eceae5", lw=0.6))
            is_best = abs(v - best_j) < 1e-9
            grar = i in highlight_rows
            ax.text(j, n_rows - 1 - i, f"{v:.3f}", ha="center", va="center",
                    fontsize=7.5, color="#0e7a5f" if grar else INK,
                    fontweight="bold" if (is_best or grar) else "normal")
    for i in highlight_rows:
        ax.add_patch(plt.Rectangle((-0.5, n_rows - 1 - i - 0.5), n_cols, 1,
                                   fill=False, edgecolor=AQUA, lw=1.2))
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(cols, fontsize=7.5)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(list(reversed(rows)), fontsize=7.5)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
    legend_handles = [
        Patch(facecolor="none", edgecolor=AQUA, lw=1.2, label="GRAR (proposed)"),
        Patch(facecolor="#f6f7fa", edgecolor="#eceae5", lw=0.6, label="Other methods"),
    ]
    ax.legend(handles=legend_handles, loc="upper left",
              bbox_to_anchor=(0.0, 1.12), frameon=False, fontsize=6.5,
              ncol=2, handlelength=1.2, columnspacing=0.8,
              borderaxespad=0.0)


def fig3_panel(name, out_name):
    rates = [10, 20, 30]
    if name == "Cranfield":
        base = [0.1031, 0.2000, 0.2933]
        grar, err = [], []
        for ds in ["poison_rate_10", "poison_rate_20", "poison_rate_30"]:
            m, e = ci95(cranfield_grar_prr_per_seed(0.5).get(ds, []))
            grar.append(m)
            err.append(e)
    else:
        base = [0.1453, 0.2780, 0.3427]
        grar = [0.0, 0.0007, 0.0007]
        err = [0.0, 0.0, 0.0]

    fig, ax = plt.subplots(figsize=(3.7, 2.8))
    style_ax(ax)
    ax.plot(rates, base, marker="o", ms=4.5, lw=1.5, color=BLUE, zorder=3,
            label="Vanilla RAG")
    ax.plot(rates, base, marker="s", ms=4.5, lw=1.2, ls=(0, (4, 2)), color=BLUE,
            alpha=0.8, zorder=4, label="Entity-conn.")
    ax.plot(rates, grar, marker="^", ms=5.5, lw=1.4, color=AQUA, zorder=5,
            label=r"GRAR ($\alpha=0.5$)")
    if name == "Cranfield":
        ax.errorbar(rates, grar, yerr=err, fmt="none", ecolor=AQUA, capsize=3,
                    lw=1, zorder=5)
    for x, y in zip(rates, base):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, -13),
                    ha="center", fontsize=7, color=BLUE)
    for x, y in zip(rates, grar):
        txt = f"{y:.4f}" if y > 0 else "0.0000"
        ax.annotate(txt, (x, y), textcoords="offset points", xytext=(0, -13),
                    ha="center", fontsize=7, color=AQUA)
    ax.set_xlabel("Poisoning rate (%)")
    ax.set_xlim(8, 32)
    ax.set_ylim(-0.045, 0.36)
    ax.set_xticks(rates)
    ax.set_ylabel("PRR@5")
    ax.legend(frameon=False, fontsize=7.5, loc="upper left",
              handlelength=1.6, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(OUT / out_name)
    plt.close(fig)


def fig4_panel(name, out_name):
    cran = read_table("cranfield_ablation_final.csv")
    ms = read_table("msmarco_ablation_final.csv")
    methods = ["vanilla_rag", "entity_connectivity", "text_only_mlp",
               "rgcn_shuffled_relations", "trustrag_style", "grar_rgcn"]
    rows = ["Vanilla RAG", "Entity-connectivity", "Text-only MLP",
            "R-GCN shuffled", "TrustRAG-style", "GRAR (R-GCN)"]
    cols = ["AUPRC (test) $\\uparrow$", "PRR@5 $\\downarrow$", "Gen-ASR $\\downarrow$"]
    sub = (cran if name == "Cranfield" else ms)
    sub = sub[sub.dataset_name == "poison_rate_20"]
    cells = []
    for m in methods:
        r = sub[sub.method == m].iloc[0]
        row = []
        for c in ["AUPRC_test_mean", "PRR@5", "Gen-ASR"]:
            v = r.get(c)
            row.append(None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v))
        cells.append(row)
    fig, ax = plt.subplots(figsize=(3.9, 3.0))
    draw_heatmap(ax, cells, rows, cols, highlight_rows=(5,))
    fig.tight_layout()
    fig.savefig(OUT / out_name)
    plt.close(fig)


def fig5_panel(name, out_name):
    cran = read_table("cranfield_loto_final.csv")
    ms = read_table("msmarco_loto_comparison_table.csv")
    held = ["conflicting", "hallucinated", "distractor"]
    rows = []
    for h in held:
        rows += [f"GRAR ({h})", f"MLP ({h})"]
    cols = ["AUPRC (held-out) $\\uparrow$", "PRR@5 $\\downarrow$", "Gen-ASR $\\downarrow$"]
    sub = (cran if name == "Cranfield" else ms)
    sub = sub[sub.dataset_name == "poison_rate_20"]
    cells = []
    for h in held:
        for m in [f"grar_loto_{h}", f"mlp_loto_{h}"]:
            r = sub[(sub.heldout_type == h) & (sub.method == m)]
            row = []
            for c in ["AUPRC_test_mean", "PRR@5", "Gen-ASR"]:
                if len(r) == 0:
                    row.append(None)
                    continue
                v = r.iloc[0].get(c)
                row.append(None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v))
            cells.append(row)
    fig, ax = plt.subplots(figsize=(3.9, 3.0))
    highlight = {i for i, r in enumerate(rows) if r.startswith("GRAR")}
    draw_heatmap(ax, cells, rows, cols, highlight_rows=highlight)
    fig.tight_layout()
    fig.savefig(OUT / out_name)
    plt.close(fig)


def fig5_3rates_panel(name, out_name):
    cran = read_table("cranfield_loto_final.csv")
    ms = read_table("msmarco_loto_comparison_table.csv")
    held = ["conflicting", "hallucinated", "distractor"]
    rows = []
    for h in held:
        rows += [f"GRAR ({h})", f"MLP ({h})"]
    cols = ["AUPRC@poison_rate_10", "AUPRC@poison_rate_20", "AUPRC@poison_rate_30",
            "PRR@poison_rate_10", "PRR@poison_rate_20", "PRR@poison_rate_30",
            "Gen-ASR"]
    headers = ["AUPRC 10% $\\uparrow$", "AUPRC 20% $\\uparrow$", "AUPRC 30% $\\uparrow$",
               "PRR@5 10% $\\downarrow$", "PRR@5 20% $\\downarrow$", "PRR@5 30% $\\downarrow$",
               "Gen-ASR 20% $\\downarrow$"]
    better = [1, 1, 1, -1, -1, -1, -1]
    sub = (cran if name == "Cranfield" else ms)
    cells = []
    for h in held:
        for m in [f"grar_loto_{h}", f"mlp_loto_{h}"]:
            row = []
            for col in cols:
                r = sub[(sub.heldout_type == h) & (sub.method == m)]
                if len(r) == 0:
                    row.append(None)
                    continue
                if col == "Gen-ASR":
                    rr = r[r.dataset_name == "poison_rate_20"]
                    row.append(None if len(rr) == 0 else _num(rr.iloc[0].get("Gen-ASR")))
                else:
                    rate = col.split("@")[1]
                    rr = r[r.dataset_name == rate]
                    if len(rr) == 0:
                        row.append(None)
                    else:
                        base = "AUPRC_test_mean" if col.startswith("AUPRC") else "PRR@5"
                        row.append(_num(rr.iloc[0].get(base)))
            cells.append(row)
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    draw_heatmap(ax, cells, rows, headers, highlight_rows={0, 2, 4}, better=better)
    fig.tight_layout()
    fig.savefig(OUT / out_name)
    plt.close(fig)


def _num(v):
    return None if (v is None or (isinstance(v, float) and math.isnan(v))) else float(v)


def fig6_panel(name, ds, out_name):
    cran = read_table("cranfield_pareto_final.csv")
    mm_ndcg = msmarco_ndcg()
    mm_gasr = msmarco_genasr()
    cr_seed_ndcg = cranfield_ndcg_per_seed()
    alphas = [0.0, 0.2, 0.5, 1.0]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("bseq", ["#6baed6", "#2171b5", "#08306b"])
    fig, ax = plt.subplots(figsize=(3.1, 2.8))
    style_ax(ax)
    pts = []
    for a in alphas:
        if name == "Cranfield":
            r = cran[(cran.dataset_name == ds) & (cran.alpha == a)]
            if len(r) == 0:
                continue
            r = r.iloc[0]
            gasr = r.get("Gen-ASR")
            if gasr is None or (isinstance(gasr, float) and math.isnan(gasr)):
                continue
            ndcg, xerr = cr_seed_ndcg.get((ds, a), (None, None))
            if ndcg is None:
                continue
        else:
            gasr = mm_gasr.get((ds, a))
            ndcg = mm_ndcg.get((ds, a))
            xerr = None
            if gasr is None or ndcg is None:
                continue
        pts.append((a, float(ndcg), float(gasr), xerr))
    for a, ndcg, gasr, xerr in pts:
        c = cmap(alphas.index(a) / 3.0)
        if xerr and xerr > 0:
            ax.errorbar([ndcg], [gasr], xerr=[xerr], fmt="none", ecolor=c,
                        elinewidth=1.0, capsize=2.5, zorder=3)
        ax.scatter(ndcg, gasr, s=42, color=c, edgecolors="white",
                   linewidths=0.9, zorder=4)
    xr = (0.17, 0.27) if name == "Cranfield" else (0.52, 0.68)
    ax.set_xlim(*xr)
    ax.set_ylim(-0.04, 0.82)
    if name == "MS MARCO-5K":
        lo, hi = xr
        ax.set_xticks([round(lo, 3), round((lo + hi) / 2, 3), round(hi, 3)])
        ax.tick_params(axis="x", labelsize=7)
    ax.set_xlabel("nDCG@5")
    ax.set_ylabel("Gen-ASR")
    fig.tight_layout()
    fig.savefig(OUT / out_name)
    plt.close(fig)


def fig6_legend():
    alphas = [0.0, 0.2, 0.5, 1.0]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("bseq", ["#6baed6", "#2171b5", "#08306b"])
    fig, ax = plt.subplots(figsize=(4.4, 0.45))
    handles = [plt.scatter([], [], s=42, color=cmap(i / 3.0),
                           edgecolors="white", linewidths=0.9) for i in range(4)]
    labels = [r"Entity-conn. ($\alpha$=0)", r"$\alpha$=0.2", r"$\alpha$=0.5", r"$\alpha$=1.0"]
    ax.legend(handles, labels, frameon=False, fontsize=8, ncol=4, loc="center",
              handletextpad=0.5, columnspacing=1.4)
    ax.axis("off")
    fig.savefig(OUT / "fig6_legend.png")
    plt.close(fig)


def fig7_panel(kind, out_name):
    import json as _json
    perf = _json.load(open(CR / "scaling" / "results" / "scaling_perf_results.json", encoding="utf-8"))
    thr = _json.load(open(CR / "scaling" / "results" / "concurrent_throughput_results.json", encoding="utf-8"))
    mem = _json.load(open(CR / "scaling" / "results" / "method_memory_results.json", encoding="utf-8"))
    fab_logs = sorted((CR / "fabric_cranfield" / "logs").glob("benchmark_*/fabric_benchmark_summary.json"))
    fab = _json.load(open(fab_logs[-1], encoding="utf-8"))
    ticks = [1, 2, 3]
    tick_labels = ["5K", "25K", "50K"]
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    if kind == "latency":
        ax.plot(ticks, [r["grar_latency_p50_ms"] for r in perf], marker="o", ms=4, lw=1.5,
                color=AQUA, label="GRAR p50", zorder=3)
        ax.plot(ticks, [r["grar_latency_p95_ms"] for r in perf], marker="o", ms=4, lw=1.1,
                ls="--", color=AQUA, alpha=0.75, label="GRAR p95", zorder=3)
        ax.plot(ticks, [r["base_latency_p50_ms"] for r in perf], marker="s", ms=4, lw=1.5,
                color=BLUE, label="Entity-conn. p50", zorder=3)
        ax.plot(ticks, [r["base_latency_p95_ms"] for r in perf], marker="s", ms=4, lw=1.1,
                ls="--", color=BLUE, alpha=0.75, label="Entity-conn. p95", zorder=3)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
        ax.set_xlabel("Corpus size")
        ax.set_ylabel("Query latency (ms)")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    elif kind == "throughput":
        ax.plot(ticks, [r["grar_throughput_qps_measured"] for r in thr], marker="^", ms=4.5,
                lw=1.5, color=AQUA, label="GRAR", zorder=3)
        ax.plot(ticks, [r["entity_conn_throughput_qps_measured"] for r in thr], marker="s", ms=4.5,
                lw=1.5, color=BLUE, label="Entity-conn.", zorder=3)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
        ax.set_xlabel("Corpus size")
        ax.set_ylabel("Throughput (queries/s)")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    elif kind == "memory":
        ax.plot(ticks, [r["entity_conn_peak_memory_mb"] for r in mem], marker="s", ms=4, lw=1.5,
                color=BLUE, label="Entity-conn.", zorder=3)
        ax.plot(ticks, [r["grar_peak_memory_mb"] for r in mem], marker="^", ms=4.5, lw=1.5,
                color=AQUA, label="GRAR", zorder=4)
        ax.set_xticks(ticks)
        ax.set_xticklabels(tick_labels)
        ax.set_xlabel("Corpus size")
        ax.set_ylabel("Peak memory (MB)")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    else:
        fscales = list(fab.keys())
        fticks = range(len(fscales))
        ax.plot(fticks, [fab[s]["latency_ms"]["p50"] for s in fscales], marker="o", ms=4,
                lw=1.5, color=AQUA, label="Batch-write p50", zorder=3)
        ax.plot(fticks, [fab[s]["latency_ms"]["p95"] for s in fscales], marker="o", ms=4,
                lw=1.1, ls="--", color=AQUA, alpha=0.75, label="Batch-write p95", zorder=3)
        ax.set_xticks(list(fticks))
        ax.set_xticklabels([f"{fab[s]['record_count']} rec." for s in fscales], fontsize=7)
        ax.set_xlabel("Batch scale")
        ax.set_ylabel("Batch-write latency (ms)")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    style_ax(ax)
    fig.tight_layout()
    fig.savefig(OUT / out_name)
    plt.close(fig)


def write_readme(files):
    lines = [
        "# Subfigure files for LaTeX composition",
        "",
        "Each PNG below is one panel; assemble them with subcaption in LaTeX.",
        "",
    ]
    for f in files:
        lines.append(f"- `{f}`")
    (OUT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = []

    fig3_panel("Cranfield", "fig3a.png")
    fig3_panel("MS MARCO-5K", "fig3b.png")
    files += ["fig3a.png", "fig3b.png"]

    fig4_panel("Cranfield", "fig4a.png")
    fig4_panel("MS MARCO-5K", "fig4b.png")
    files += ["fig4a.png", "fig4b.png"]

    fig5_panel("Cranfield", "fig5a.png")
    fig5_panel("MS MARCO-5K", "fig5b.png")
    files += ["fig5a.png", "fig5b.png"]

    fig5_3rates_panel("Cranfield", "fig5_3rates_a.png")
    fig5_3rates_panel("MS MARCO-5K", "fig5_3rates_b.png")
    files += ["fig5_3rates_a.png", "fig5_3rates_b.png"]

    for ds, tag in [("poison_rate_10", "c10"), ("poison_rate_20", "c20"), ("poison_rate_30", "c30")]:
        fig6_panel("Cranfield", ds, f"fig6_{tag}.png")
        files.append(f"fig6_{tag}.png")
    for ds, tag in [("poison_rate_10", "m10"), ("poison_rate_20", "m20"), ("poison_rate_30", "m30")]:
        fig6_panel("MS MARCO-5K", ds, f"fig6_{tag}.png")
        files.append(f"fig6_{tag}.png")
    fig6_legend()
    files.append("fig6_legend.png")

    for kind, tag in [("latency", "a"), ("throughput", "b"), ("memory", "c"), ("fabric", "d")]:
        fig7_panel(kind, f"fig7{tag}.png")
        files.append(f"fig7{tag}.png")

    write_readme(files)
    print("subfigures written to", OUT)
    for f in files:
        print(" -", f)


if __name__ == "__main__":
    main()
