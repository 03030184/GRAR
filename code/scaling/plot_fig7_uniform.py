#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Regenerate Fig. 7a-c for four corpus tiers from the uniform measurement."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = Path(r"e:/GARA-latex 和 进一步修改方向/GARA_latex/subfigures")
AQUA, BLUE, GRAY, INK = "#1baf7a", "#2a78d6", "#6b675f", "#111111"

perf = json.load(open(HERE / "uniform_results.json", encoding="utf-8"))
thr = json.load(open(HERE / "concurrent_throughput_uniform.json", encoding="utf-8"))
mem = json.load(open(HERE / "method_memory_uniform.json", encoding="utf-8"))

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
    "legend.fontsize": 7.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.linewidth": 0.7,
})

ticks = [1, 2, 3, 4]
labels = ["5K", "25K", "50K", "100K"]


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="#d9d6cf", lw=0.5, alpha=0.7)
    ax.set_axisbelow(True)


def panel(kind, name):
    fig, ax = plt.subplots(figsize=(3.8, 2.9))
    if kind == "latency":
        ax.plot(ticks, [r["grar_p50_ms"] for r in perf], marker="o", ms=4, lw=1.5,
                color=AQUA, label="GRAR p50", zorder=3)
        ax.plot(ticks, [r["grar_p95_ms"] for r in perf], marker="o", ms=4, lw=1.1,
                ls="--", color=AQUA, alpha=0.75, label="GRAR p95", zorder=3)
        ax.plot(ticks, [r["base_p50_ms"] for r in perf], marker="s", ms=4, lw=1.5,
                color=BLUE, label="Entity-conn. p50", zorder=3)
        ax.plot(ticks, [r["base_p95_ms"] for r in perf], marker="s", ms=4, lw=1.1,
                ls="--", color=BLUE, alpha=0.75, label="Entity-conn. p95", zorder=3)
        ax.set_ylabel("Query latency (ms)")
        ax.legend(frameon=False, fontsize=7, loc="upper left")
    elif kind == "throughput":
        ax.plot(ticks, [r["grar_throughput_qps_measured"] for r in thr], marker="^", ms=4.5,
                lw=1.5, color=AQUA, label="GRAR", zorder=3)
        ax.plot(ticks, [r["entity_conn_throughput_qps_measured"] for r in thr], marker="s", ms=4.5,
                lw=1.5, color=BLUE, label="Entity-conn.", zorder=3)
        ax.set_ylabel("Throughput (queries/s)")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    else:
        ax.plot(ticks, [r["entity_conn_peak_memory_mb"] for r in mem], marker="s", ms=4, lw=1.5,
                color=BLUE, label="Entity-conn.", zorder=3)
        ax.plot(ticks, [r["grar_peak_memory_mb"] for r in mem], marker="^", ms=4.5, lw=1.5,
                color=AQUA, label="GRAR", zorder=4)
        ax.set_ylabel("Peak memory (MB)")
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Corpus size")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / name)
    plt.close(fig)
    print("wrote", OUT / name)


panel("latency", "fig7a.png")
panel("throughput", "fig7b.png")
panel("memory", "fig7c.png")
