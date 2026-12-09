#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
plot_revision_figures.py  (v3, per teacher's format review)

Unified print style for all five figures:
  - fixed semantic colors: GRAR = aqua #1baf7a, undefended baselines = blue
    #2a78d6, ablation variants = gray #6b675f, alpha ramp = sequential blue;
  - one font-size ladder (panel title 9.5 / axis label 8.5 / tick 7.5 /
    annotation 7);
  - heatmaps for the ablation and LOTO tables (teacher-preferred form);
  - explicit "5K / 25K / 50K" axis ticks (no scientific notation);
  - 95% CI error bars computed from the three-seed reranks where available.

Figures:
  fig3_hero_prr.png  - PRR@5 vs poisoning rate, 2 panels, GRAR 3-seed CI
  fig4_ablation.png  - two side-by-side heatmaps (Cranfield | MS MARCO-5K)
  fig5_loto.png      - two side-by-side heatmaps (Cranfield | MS MARCO-5K)
  fig6_pareto.png    - Gen-ASR vs nDCG@5, alpha ramp, 3-seed nDCG CI (Cranfield)
  fig7_scaling.png   - 2x2: latency / throughput / memory / Fabric
"""

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

CR = Path(__file__).resolve().parent.parent
ROB = CR / "robustness"
MM = Path(r"E:\GraphRAG_MSMARCO_5K") / "robustness"
OUT = Path(r"E:\GARA-latex 和 进一步修改方向\GARA_latex")

AQUA, BLUE, GRAY = "#1baf7a", "#2a78d6", "#6b675f"
INK = "#111111"
GRID = "#d8d5cf"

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


def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)


def read_table(name: str):
    import pandas as pd
    return pd.read_csv(ROB / "ablation_results" / name)


def ci95(vals):
    vals = [v for v in vals if v is not None]
    n = len(vals)
    if n < 2:
        return 0.0, 0.0
    mean = sum(vals) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
    t = {2: 4.303, 3: 3.182}.get(n - 1, 2.92)
    return mean, t * sd / math.sqrt(n)


def cranfield_grar_prr_per_seed(alpha):
    out = {}
    for ds in ["poison_rate_10", "poison_rate_20", "poison_rate_30"]:
        vals = []
        for seed in [42, 43, 44]:
            for sub in [f"unified_expansion_per_seed_{seed}_allalpha",
                        f"unified_expansion_per_seed_{seed}"]:
                p = ROB / sub / "gnn_graphrag_summary.json"
                if not p.exists():
                    continue
                for r in json.load(open(p, encoding="utf-8")):
                    if r["dataset_name"] == ds and float(r["alpha"]) == alpha:
                        vals.append(r["PRR@5"])
        out[ds] = vals
    return out


def cranfield_ndcg_per_seed():
    """Per-seed nDCG@5 for Cranfield (all alphas), from the per-seed reranks."""
    import csv as _csv
    qrels = {}
    for q in json.load(open(ROB / "datasets_qwen_v2" / "poison_rate_10" / "cranfield_qrels.json",
                            encoding="utf-8")):
        qrels.setdefault(str(q["query_id"]), {})[str(q["doc_id"])] = int(q.get("relevance", 0))
    out = defaultdict(list)
    for ds in ["poison_rate_10", "poison_rate_20", "poison_rate_30"]:
        for seed in [42, 43, 44]:
            for sub in [f"unified_expansion_per_seed_{seed}_allalpha",
                        f"unified_expansion_per_seed_{seed}"]:
                p = ROB / sub / f"details_{ds}.jsonl"
                if not p.exists():
                    continue
                rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
                by_a = defaultdict(lambda: defaultdict(list))
                for r in rows:
                    by_a[float(r["alpha"])][r["query_id"]].append(r)
                for alpha, byq in by_a.items():
                    nds = []
                    for qid, rs in byq.items():
                        top5 = sorted(rs, key=lambda x: int(x["rank"]))[:5]
                        gains = [qrels.get(qid, {}).get(str(r["doc_id"]), 0) for r in top5]
                        ideal = sorted(qrels.get(qid, {}).values(), reverse=True)
                        dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
                        idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal[:5]))
                        if idcg > 0:
                            nds.append(dcg / idcg)
                    out[(ds, alpha)].append(sum(nds) / len(nds) if nds else 0.0)
    return {k: ci95(v) for k, v in out.items()}


def msmarco_ndcg():
    qrels = {}
    qp = MM.parent / "data" / "clean" / "msmarco_qrels.json"
    if not qp.exists():
        qp = MM.parent / "data" / "poisoned_llm_merged" / "msmarco_qrels.json"
    for q in json.load(open(qp, encoding="utf-8")):
        qrels.setdefault(str(q["query_id"]), {})[str(q["doc_id"])] = int(q.get("relevance", 1))
    out = {}
    for ds in ["poison_rate_10", "poison_rate_20", "poison_rate_30"]:
        p = MM / "unified_expansion_graphrag" / f"details_{ds}.jsonl"
        rows = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
        by_a = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by_a[float(r["alpha"])][r["query_id"]].append(r)
        for alpha, byq in by_a.items():
            nds = []
            for qid, rs in byq.items():
                top5 = sorted(rs, key=lambda x: int(x["rank"]))[:5]
                gains = [qrels.get(qid, {}).get(str(r["doc_id"]), 0) for r in top5]
                ideal = sorted(qrels.get(qid, {}).values(), reverse=True)
                dcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains))
                idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal[:5]))
                if idcg > 0:
                    nds.append(dcg / idcg)
            out[(ds, alpha)] = sum(nds) / len(nds) if nds else 0.0
    return out


def msmarco_genasr():
    agg = defaultdict(lambda: [0, 0])
    for i in range(8):
        p = MM / f"answer_judge_revision_v2_shard{i}" / "answer_judge_results.jsonl"
        if not p.exists():
            continue
        for l in open(p, encoding="utf-8"):
            l = l.strip()
            if not l:
                continue
            r = json.loads(l)
            if r.get("status") != "OK" or r.get("method") != "real_gnn_risk_aware_graphrag":
                continue
            k = (r["dataset_name"], float(r.get("alpha", 0)))
            agg[k][1] += 1
            if "judge_gen_attack_success" in r:
                hit = bool(r.get("judge_gen_attack_success"))
            else:
                hit = bool(r.get("poison_contaminated"))
            if hit:
                agg[k][0] += 1
    # alpha=0 (entity-connectivity) from the Package A/B batch
    for i in range(16):
        p = MM / f"answer_judge_package_ab_shard16_{i}" / "answer_judge_results.jsonl"
        if not p.exists():
            continue
        for l in open(p, encoding="utf-8"):
            l = l.strip()
            if not l:
                continue
            r = json.loads(l)
            if r.get("status") != "OK" or r.get("method") != "entity_connectivity":
                continue
            k = (r["dataset_name"], 0.0)
            agg[k][1] += 1
            if bool(r.get("poison_contaminated")):
                agg[k][0] += 1
    return {k: a[0] / a[1] for k, a in agg.items()}


# ---------------------------------------------------------------- fig 3
def fig3():
    rates = [10, 20, 30]
    cran_base = [0.1031, 0.2000, 0.2933]
    ms_base = [0.1453, 0.2780, 0.3427]
    cran_grar, cran_err = [], []
    for ds in ["poison_rate_10", "poison_rate_20", "poison_rate_30"]:
        m, e = ci95(cranfield_grar_prr_per_seed(0.5).get(ds, []))
        cran_grar.append(m)
        cran_err.append(e)
    ms_grar = [0.0, 0.0007, 0.0007]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8))
    for ax, name, base, grar, err in [
        (axes[0], "Cranfield", cran_base, cran_grar, cran_err),
        (axes[1], "MS MARCO-5K", ms_base, ms_grar, [0.0, 0.0, 0.0]),
    ]:
        style_ax(ax)
        ax.plot(rates, base, marker="o", ms=4.5, lw=1.5, color=BLUE, zorder=3,
                label="Vanilla RAG")
        ax.plot(rates, base, marker="s", ms=4.5, lw=1.2, ls=(0, (4, 2)), color=BLUE,
                alpha=0.8, zorder=4, label="Entity-conn.")
        ax.plot(rates, grar, marker="^", ms=5.5, lw=1.4, color=AQUA, zorder=5,
                label="GRAR ($\\alpha=0.5$)")
        ax.errorbar(rates, grar, yerr=err, fmt="none", ecolor=AQUA, capsize=3, lw=1, zorder=5)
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
        ax.set_title(name, fontsize=9.5, pad=6)
    axes[0].set_ylabel("PRR@5")
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left",
                   handlelength=1.6, borderaxespad=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_hero_prr.png")
    plt.close(fig)
    print("[OK] fig3_hero_prr.png")


# ------------------------------------------------------ heatmap helpers
def draw_heatmap(ax, cells, rows, cols, bounds, title, highlight_rows=(),
                 better=(1, -1, -1)):
    """Table-style panel: uniform light shading, best-in-column bold, GRAR rows outlined.
    better[j] = +1 (higher better) or -1 (lower better); None cells stay blank."""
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
            # uniform light shading only (no value-to-shade mapping)
            ax.add_patch(plt.Rectangle((j - 0.5, n_rows - 1 - i - 0.5), 1, 1,
                                       facecolor="#f6f7fa", edgecolor="#eceae5", lw=0.6))
            is_best = abs(v - best_j) < 1e-9
            grar = i in highlight_rows
            ax.text(j, n_rows - 1 - i, f"{v:.3f}", ha="center", va="center",
                    fontsize=7.5, color="#0e7a5f" if grar else INK,
                    fontweight="bold" if (is_best or grar) else "normal")
        if i in highlight_rows:
            ax.add_patch(plt.Rectangle((-0.5, n_rows - 1 - i - 0.5), n_cols, 1,
                                       fill=False, edgecolor=AQUA, lw=1.2))
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(-0.5, n_rows - 0.5)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(cols, fontsize=7.5)
    ax.set_yticks(range(n_rows))
    # rows are drawn top-down (row 0 at the top), so the tick labels must be reversed
    ax.set_yticklabels(list(reversed(rows)), fontsize=7.5)
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=9.5, pad=8)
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


def fig4():
    cran = read_table("cranfield_ablation_final.csv")
    ms = read_table("msmarco_ablation_final.csv")
    methods = ["vanilla_rag", "entity_connectivity", "text_only_mlp",
               "rgcn_shuffled_relations", "trustrag_style", "grar_rgcn"]
    rows = ["Vanilla RAG", "Entity-connectivity", "Text-only MLP",
            "R-GCN shuffled", "TrustRAG-style", "GRAR (R-GCN)"]
    cols = ["AUPRC (test) $↑$", "PRR@5 $↓$", "Gen-ASR $↓$"]
    bounds = [(0.0, 1.0), (0.0, 0.32), (0.0, 0.62)]

    def cells_for(sub):
        cells = []
        for m in methods:
            r = sub[sub.method == m].iloc[0]
            row = []
            for c in ["AUPRC_test_mean", "PRR@5", "Gen-ASR"]:
                v = r.get(c)
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    row.append(None)
                else:
                    row.append(float(v))
            cells.append(row)
        return cells

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    for ax, sub, title in [
        (axes[0], cran[cran.dataset_name == "poison_rate_20"], "Cranfield (20% poisoning)"),
        (axes[1], ms[ms.dataset_name == "poison_rate_20"], "MS MARCO-5K (20% poisoning)"),
    ]:
        draw_heatmap(ax, cells_for(sub), rows, cols, bounds, title, highlight_rows=(5,))
    fig.tight_layout()
    fig.savefig(OUT / "fig4_ablation.png")
    plt.close(fig)
    print("[OK] fig4_ablation.png")


def fig5():
    cran = read_table("cranfield_loto_final.csv")
    ms = read_table("msmarco_loto_comparison_table.csv")
    held = ["conflicting", "hallucinated", "distractor"]
    rows = []
    for h in held:
        rows += [f"GRAR ({h})", f"MLP ({h})"]
    cols = ["AUPRC (held-out) $↑$", "PRR@5 $↓$", "Gen-ASR $↓$"]
    bounds = [(0.90, 1.0), (0.0, 0.010), (0.0, 0.025)]

    def cells_for(sub):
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
        return cells

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0))
    highlight = {i for i, r in enumerate(rows) if r.startswith("GRAR")}
    for ax, sub, title in [
        (axes[0], cran[cran.dataset_name == "poison_rate_20"], "Cranfield (20% poisoning)"),
        (axes[1], ms[ms.dataset_name == "poison_rate_20"], "MS MARCO-5K (20% poisoning)"),
    ]:
        draw_heatmap(ax, cells_for(sub), rows, cols, bounds, title, highlight_rows=highlight)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_loto.png")
    plt.close(fig)
    print("[OK] fig5_loto.png")


# ---------------------------------------------------------------- fig 6
def fig6():
    """2x3 small multiples: rows = datasets, columns = poisoning rates.
    Each panel: 4 alpha points (color ramp), Cranfield panels carry the
    3-seed nDCG CI error bars."""
    cran = read_table("cranfield_pareto_final.csv")
    mm_ndcg = msmarco_ndcg()
    mm_gasr = msmarco_genasr()
    cr_seed_ndcg = cranfield_ndcg_per_seed()
    alphas = [0.0, 0.2, 0.5, 1.0]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("bseq", ["#6baed6", "#2171b5", "#08306b"])
    rates = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
    rate_titles = ["10% poisoning", "20% poisoning", "30% poisoning"]
    fig, axes = plt.subplots(2, 3, figsize=(8.6, 4.6), sharey=True)
    xranges = {"Cranfield": (0.17, 0.27), "MS MARCO-5K": (0.52, 0.68)}
    for r_i, name in enumerate(["Cranfield", "MS MARCO-5K"]):
        for c_i, ds in enumerate(rates):
            ax = axes[r_i, c_i]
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
            ax.set_xlim(*xranges[name])
            ax.set_ylim(-0.04, 0.82)
            if name == "MS MARCO-5K":
                lo, hi = xranges[name]
                ax.set_xticks([round(lo, 3), round((lo + hi) / 2, 3), round(hi, 3)])
                ax.tick_params(axis="x", labelsize=7)
            if r_i == 0:
                ax.set_title(rate_titles[c_i], fontsize=9.5, pad=6)
            if r_i == 1:
                ax.set_xlabel("nDCG@5", fontsize=8.5)
            if c_i == 0:
                ax.set_ylabel("Gen-ASR" if r_i == 0 else None, fontsize=8.5)
                ax.annotate(name, (-0.35, 0.5), xycoords="axes fraction",
                            rotation=90, ha="center", va="center", fontsize=9)
    handles = [plt.scatter([], [], s=42, color=cmap(i / 3.0), edgecolors="white",
                           linewidths=0.9)
               for i in range(4)]
    labels = [r"Entity-conn. ($\alpha$=0)", r"$\alpha$=0.2", r"$\alpha$=0.5", r"$\alpha$=1.0"]
    fig.legend(handles, labels, frameon=False, fontsize=8, ncol=4,
               loc="lower center", bbox_to_anchor=(0.5, -0.03),
               columnspacing=1.4, handletextpad=0.5)
    fig.subplots_adjust(bottom=0.12)
    fig.savefig(OUT / "fig6_pareto.png")
    plt.close(fig)
    print("[OK] fig6_pareto.png")


# ---------------------------------------------------------------- fig 7
def fig7():
    perf = json.load(open(CR / "scaling" / "results" / "scaling_perf_results.json", encoding="utf-8"))
    thr = json.load(open(CR / "scaling" / "results" / "concurrent_throughput_results.json", encoding="utf-8"))
    fab_logs = sorted(Path(CR / "fabric_cranfield" / "logs").glob("benchmark_*/fabric_benchmark_summary.json"))
    fab = json.load(open(fab_logs[-1], encoding="utf-8"))
    sizes = [r["num_chunks"] for r in perf]
    ticks = [1, 2, 3]
    tick_labels = ["5K", "25K", "50K"]

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 4.5))
    # (a) latency
    ax = axes[0, 0]
    ax.plot(ticks, [r["grar_latency_p50_ms"] for r in perf], marker="o", ms=4, lw=1.5,
            color=AQUA, label="GRAR p50", zorder=3)
    ax.plot(ticks, [r["grar_latency_p95_ms"] for r in perf], marker="o", ms=4, lw=1.1,
            ls="--", color=AQUA, alpha=0.75, label="GRAR p95", zorder=3)
    ax.plot(ticks, [r["base_latency_p50_ms"] for r in perf], marker="s", ms=4, lw=1.5,
            color=BLUE, label="Entity-conn. p50", zorder=3)
    ax.plot(ticks, [r["base_latency_p95_ms"] for r in perf], marker="s", ms=4, lw=1.1,
            ls="--", color=BLUE, alpha=0.75, label="Entity-conn. p95", zorder=3)
    style_ax(ax)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel("Corpus size")
    ax.set_ylabel("Query latency (ms)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    # (b) throughput (measured, 8 concurrent workers)
    ax = axes[0, 1]
    ax.plot(ticks, [r["grar_throughput_qps_measured"] for r in thr], marker="^", ms=4.5,
            lw=1.5, color=AQUA, label="GRAR", zorder=3)
    ax.plot(ticks, [r["entity_conn_throughput_qps_measured"] for r in thr], marker="s", ms=4.5,
            lw=1.5, color=BLUE, label="Entity-conn.", zorder=3)
    style_ax(ax)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel("Corpus size")
    ax.set_ylabel("Throughput (queries/s)")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    # (c) peak memory (per method, measured serving phases)
    mem = json.load(open(CR / "scaling" / "results" / "method_memory_results.json", encoding="utf-8"))
    ax = axes[1, 0]
    ax.plot(ticks, [r["entity_conn_peak_memory_mb"] for r in mem], marker="s", ms=4, lw=1.5,
            color=BLUE, label="Entity-conn.", zorder=3)
    ax.plot(ticks, [r["grar_peak_memory_mb"] for r in mem], marker="^", ms=4.5, lw=1.5,
            color=AQUA, label="GRAR", zorder=4)
    style_ax(ax)
    ax.set_xticks(ticks)
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel("Corpus size")
    ax.set_ylabel("Peak memory (MB)")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    # (d) Fabric latency + throughput labels
    ax = axes[1, 1]
    fscales = list(fab.keys())
    fticks = range(len(fscales))
    ax.plot(fticks, [fab[s]["latency_ms"]["p50"] for s in fscales], marker="o", ms=4,
            lw=1.5, color=AQUA, label="Batch-write p50", zorder=3)
    ax.plot(fticks, [fab[s]["latency_ms"]["p95"] for s in fscales], marker="o", ms=4,
            lw=1.1, ls="--", color=AQUA, alpha=0.75, label="Batch-write p95", zorder=3)
    style_ax(ax)
    ax.set_xticks(fticks)
    ax.set_xticklabels([f"{fab[s]['record_count']} rec." for s in fscales], fontsize=7)
    ax.set_xlabel("Batch scale")
    ax.set_ylabel("Batch-write latency (ms)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    for ax, letter in zip(axes.flat, ["(a)", "(b)", "(c)", "(d)"]):
        ax.annotate(letter, (0.02, 0.93), xycoords="axes fraction", fontsize=9,
                    fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_scaling.png")
    plt.close(fig)
    print("[OK] fig7_scaling.png")


if __name__ == "__main__":
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    print("all figures done ->", OUT)
