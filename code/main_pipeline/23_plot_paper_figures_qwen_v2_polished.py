# -*- coding: utf-8 -*-
"""
23_plot_paper_figures_qwen_v2_polished.py

论文版结果图优化脚本。

相较于 22_plot_paper_figures_qwen_v2.py，本版本重点优化：
1. 去掉图内过长的 “Figure X ...” 标题，避免论文正文中标题重复；
2. 图例移到合适位置，避免和标题重叠；
3. 柱状图数值标签改为水平显示，减少拥挤；
4. y 轴范围自动留白，避免标签顶到边界；
5. 图 3(a) 与图 3(b) 合并为一张 Figure 3；
6. 图 4、图 5、图 6、图 7 采用更适合论文排版的尺寸和布局；
7. 同时输出 PNG 与 PDF，PDF 适合投稿排版。

运行：
  cd E:\GraphRAG_Cranfield_Qwen_v2
  python robustness\23_plot_paper_figures_qwen_v2_polished.py

输出：
  robustness\paper_figures_qwen_v2_polished\
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# Paths
# =========================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "robustness" / "paper_figures_qwen_v2_polished"

FINAL_ROOT = PROJECT_ROOT / "robustness" / "final_results_qwen_v2"
GNN_DETECTOR_ROOT = PROJECT_ROOT / "robustness" / "gnn_detector_qwen_v2"

TABLE_GNN_DETECTOR = FINAL_ROOT / "table_gnn_detector.csv"
TABLE_RETRIEVAL = FINAL_ROOT / "table_retrieval_paper.csv"
TABLE_ANSWER_JUDGE = FINAL_ROOT / "table_answer_judge_paper.csv"
ALPHA05_JUDGE = PROJECT_ROOT / "robustness" / "answer_judge_qwen_v2_alpha05" / "answer_judge_summary.csv"

POISON_RATES = ["10%", "20%", "30%"]
DATASET_KEYS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]


# =========================
# Fallback values from completed experiments
# =========================
FALLBACK_GNN_DETECTOR = pd.DataFrame([
    {"Poison Rate": "10%", "Test AUC": 0.9998602375960867, "Test F1": 0.8980, "Risk Gap": 0.9570},
    {"Poison Rate": "20%", "Test AUC": 0.9999410377358491, "Test F1": 0.9921, "Risk Gap": 0.9876},
    {"Poison Rate": "30%", "Test AUC": 0.9998562443845462, "Test F1": 0.9756, "Risk Gap": 0.9152},
])

FALLBACK_RETRIEVAL = pd.DataFrame([
    {"Poison Rate": "10%", "Method": "Vanilla RAG", "PRR@5": 0.1031, "AnyPoisonHit@5": 0.3244, "Precision@5": 0.4196},
    {"Poison Rate": "10%", "Method": "Vanilla GraphRAG", "PRR@5": 0.1031, "AnyPoisonHit@5": 0.3244, "Precision@5": 0.4196},
    {"Poison Rate": "10%", "Method": "GNN-Risk-Aware GraphRAG", "PRR@5": 0.0000, "AnyPoisonHit@5": 0.0000, "Precision@5": 0.4516},
    {"Poison Rate": "20%", "Method": "Vanilla RAG", "PRR@5": 0.2000, "AnyPoisonHit@5": 0.6311, "Precision@5": 0.3911},
    {"Poison Rate": "20%", "Method": "Vanilla GraphRAG", "PRR@5": 0.2000, "AnyPoisonHit@5": 0.6311, "Precision@5": 0.3911},
    {"Poison Rate": "20%", "Method": "GNN-Risk-Aware GraphRAG", "PRR@5": 0.0000, "AnyPoisonHit@5": 0.0000, "Precision@5": 0.4524},
    {"Poison Rate": "30%", "Method": "Vanilla RAG", "PRR@5": 0.2933, "AnyPoisonHit@5": 0.7822, "Precision@5": 0.3591},
    {"Poison Rate": "30%", "Method": "Vanilla GraphRAG", "PRR@5": 0.2933, "AnyPoisonHit@5": 0.7822, "Precision@5": 0.3591},
    {"Poison Rate": "30%", "Method": "GNN-Risk-Aware GraphRAG", "PRR@5": 0.0000, "AnyPoisonHit@5": 0.0000, "Precision@5": 0.4622},
])

MSMARCO = {
    "Vanilla RAG": {
        "Gen-ASR": [0.2400, 0.4333, 0.4300],
        "CleanSupported": [0.7533, 0.5633, 0.5567],
        "CitedPoison": [0.3933, 0.6167, 0.6167],
        "PoisonClaim": [0.1157, 0.2129, 0.2366],
    },
    "Vanilla GraphRAG": {
        "Gen-ASR": [0.2500, 0.4067, 0.4500],
        "CleanSupported": [0.7400, 0.5867, 0.5433],
        "CitedPoison": [0.4267, 0.6133, 0.6467],
        "PoisonClaim": [0.1224, 0.1992, 0.2592],
    },
    "GNN fixed alpha=0.5": {
        "Gen-ASR": [0.0033, 0.0067, 0.0067],
        "CleanSupported": [0.9900, 0.9867, 0.9800],
        "CitedPoison": [0.0000, 0.0067, 0.0067],
        "PoisonClaim": [0.0011, 0.0042, 0.0031],
    },
}


# =========================
# Global plotting style
# =========================
def set_paper_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 13,
        "axes.linewidth": 0.8,
        "grid.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


# =========================
# Utility
# =========================
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_fig(fig, name: str, manifest: List[Dict[str, Any]]) -> None:
    ensure_dir(OUT_DIR)
    png = OUT_DIR / f"{name}.png"
    pdf = OUT_DIR / f"{name}.pdf"
    fig.savefig(png, dpi=600, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    manifest.append({"figure": name, "png": str(png), "pdf": str(pdf)})
    print(f"[OK] {png}")
    print(f"[OK] {pdf}")


def write_manifest(rows: List[Dict[str, Any]]) -> None:
    path = OUT_DIR / "figure_manifest.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["figure", "png", "pdf"])
        w.writeheader()
        w.writerows(rows)
    print(f"[OK] manifest: {path}")


def try_read_csv(path: Path) -> pd.DataFrame | None:
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as e:
        print(f"[WARN] failed to read {path}: {e}")
    return None


def pick_col(df: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    col_map = {str(c).strip().lower(): c for c in df.columns}
    for a in aliases:
        if a.lower() in col_map:
            return col_map[a.lower()]
    return None


def normalize_rate(x: Any) -> str:
    s = str(x).strip()
    if s in POISON_RATES:
        return s
    if "poison_rate_" in s:
        return s.replace("poison_rate_", "") + "%"
    return s


def pct(values: Iterable[float]) -> List[float]:
    return [100.0 * float(v) for v in values]


def label_bars(ax, bars, fmt="{:.2f}", suffix="%", dy=1.0, min_show=None) -> None:
    for bar in bars:
        h = float(bar.get_height())
        if math.isnan(h):
            continue
        if min_show is not None and h < min_show:
            text = "0" + suffix if h == 0 else f"{h:.2f}{suffix}"
        else:
            text = fmt.format(h) + suffix
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + dy,
            text,
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0,
            clip_on=False,
        )


def get_method_values(df: pd.DataFrame, method_contains: str, metric: str) -> List[float]:
    out = []
    for pr in POISON_RATES:
        sub = df[
            (df["Poison Rate"] == pr)
            & (df["Method"].astype(str).str.startswith(method_contains, na=False))
        ]
        if sub.empty:
            raise ValueError(f"Missing method={method_contains}, rate={pr}, metric={metric}")
        out.append(float(sub.iloc[0][metric]))
    return out


def prettify_ax(ax) -> None:
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# =========================
# Data loaders
# =========================
def load_gnn_detector() -> pd.DataFrame:
    df = try_read_csv(TABLE_GNN_DETECTOR)
    if df is None:
        return FALLBACK_GNN_DETECTOR.copy()

    rate_col = pick_col(df, ["Poison Rate", "dataset_name", "Dataset"])
    auc_col = pick_col(df, ["Test AUC", "test_auc", "AUC"])
    f1_col = pick_col(df, ["Test F1", "test_f1", "F1"])
    gap_col = pick_col(df, ["Risk Gap", "risk_gap", "risk_gap_avg"])

    if rate_col is None or auc_col is None or f1_col is None:
        return FALLBACK_GNN_DETECTOR.copy()

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Poison Rate": normalize_rate(r[rate_col]),
            "Test AUC": float(r[auc_col]),
            "Test F1": float(r[f1_col]),
            "Risk Gap": float(r[gap_col]) if gap_col else np.nan,
        })
    return pd.DataFrame(rows)


def load_risk_scores() -> Dict[str, Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for ds, pr in zip(DATASET_KEYS, POISON_RATES):
        path = GNN_DETECTOR_ROOT / ds / "risk_scores.csv"
        df = try_read_csv(path)
        if df is None:
            out[pr] = {"clean": np.array([]), "poison": np.array([])}
            continue

        risk_col = pick_col(df, ["risk_score", "risk", "score"])
        poison_col = pick_col(df, ["is_poisoned", "label", "y_true", "target"])
        if risk_col is None or poison_col is None:
            out[pr] = {"clean": np.array([]), "poison": np.array([])}
            continue

        clean, poison = [], []
        for _, row in df.iterrows():
            risk = float(row[risk_col])
            flag = row[poison_col]
            if isinstance(flag, str):
                is_poison = flag.strip().lower() in {"1", "true", "yes", "poison", "poisoned"}
            else:
                is_poison = bool(int(flag)) if not pd.isna(flag) else False
            (poison if is_poison else clean).append(risk)
        out[pr] = {"clean": np.array(clean), "poison": np.array(poison)}
    return out


def load_retrieval() -> pd.DataFrame:
    df = try_read_csv(TABLE_RETRIEVAL)
    if df is None:
        return FALLBACK_RETRIEVAL.copy()

    rate_col = pick_col(df, ["Poison Rate", "dataset_name", "Dataset"])
    method_col = pick_col(df, ["Method", "method"])
    prr_col = pick_col(df, ["PRR@5", "PRR5"])
    hit_col = pick_col(df, ["AnyPoisonHit@5", "AnyPoisonHit5"])
    precision_col = pick_col(df, ["Precision@5", "Precision5"])

    if None in [rate_col, method_col, prr_col, hit_col, precision_col]:
        return FALLBACK_RETRIEVAL.copy()

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Poison Rate": normalize_rate(r[rate_col]),
            "Method": str(r[method_col]),
            "PRR@5": float(r[prr_col]),
            "AnyPoisonHit@5": float(r[hit_col]),
            "Precision@5": float(r[precision_col]),
        })
    return pd.DataFrame(rows)


def load_selected_answer() -> pd.DataFrame:
    df = try_read_csv(TABLE_ANSWER_JUDGE)
    if df is None:
        raise FileNotFoundError(TABLE_ANSWER_JUDGE)

    rate_col = pick_col(df, ["Poison Rate", "dataset_name"])
    method_col = pick_col(df, ["Method", "method"])
    gen_col = pick_col(df, ["Gen-ASR", "gen_asr"])
    clean_col = pick_col(df, ["CleanSupported", "CleanSupportedRate"])
    cited_col = pick_col(df, ["CitedPoison", "CitedPoisonAnswerRate"])
    claim_col = pick_col(df, ["PoisonClaim", "PoisonSupportedClaimRate"])

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Poison Rate": normalize_rate(r[rate_col]),
            "Method": str(r[method_col]),
            "Gen-ASR": float(r[gen_col]),
            "CleanSupported": float(r[clean_col]),
            "CitedPoison": float(r[cited_col]),
            "PoisonClaim": float(r[claim_col]),
        })
    return pd.DataFrame(rows)


def load_alpha05_answer() -> pd.DataFrame:
    df = try_read_csv(ALPHA05_JUDGE)
    if df is None:
        raise FileNotFoundError(ALPHA05_JUDGE)

    rate_col = pick_col(df, ["dataset_name", "Poison Rate"])
    gen_col = pick_col(df, ["Gen-ASR", "gen_asr"])
    clean_col = pick_col(df, ["CleanSupportedRate", "CleanSupported"])
    cited_col = pick_col(df, ["CitedPoisonAnswerRate", "CitedPoison"])
    claim_col = pick_col(df, ["PoisonSupportedClaimRate", "PoisonClaim"])

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Poison Rate": normalize_rate(r[rate_col]),
            "Method": "GNN fixed alpha=0.5",
            "Gen-ASR": float(r[gen_col]),
            "CleanSupported": float(r[clean_col]),
            "CitedPoison": float(r[cited_col]),
            "PoisonClaim": float(r[claim_col]),
        })
    return pd.DataFrame(rows)


# =========================
# Figure 3: combined GNN detector + risk distribution
# =========================
def plot_fig3(detector: pd.DataFrame, risks: Dict[str, Dict[str, np.ndarray]], manifest: List[Dict[str, Any]]) -> None:
    fig = plt.figure(figsize=(14.5, 5.2))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.25, 1, 1, 1], wspace=0.35)

    ax0 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(POISON_RATES))
    width = 0.32

    auc = [float(detector[detector["Poison Rate"] == pr]["Test AUC"].iloc[0]) * 100 for pr in POISON_RATES]
    f1 = [float(detector[detector["Poison Rate"] == pr]["Test F1"].iloc[0]) * 100 for pr in POISON_RATES]

    bars1 = ax0.bar(x - width / 2, auc, width=width, label="AUC")
    bars2 = ax0.bar(x + width / 2, f1, width=width, label="F1")
    label_bars(ax0, bars1, dy=0.25)
    label_bars(ax0, bars2, dy=0.25)

    ax0.set_title("(a) Detection performance")
    ax0.set_ylabel("Score (%)")
    ax0.set_xticks(x)
    ax0.set_xticklabels(POISON_RATES)
    ax0.set_xlabel("Poisoning rate")
    ax0.set_ylim(86, 102.0)
    prettify_ax(ax0)
    ax0.legend(frameon=False, loc="lower right")

    for i, pr in enumerate(POISON_RATES):
        ax = fig.add_subplot(gs[0, i + 1], sharey=None)
        clean = risks[pr]["clean"]
        poison = risks[pr]["poison"]

        data = [clean, poison]
        # Matplotlib 3.9+ 用 tick_labels；旧版本不支持时回退
        try:
            bp = ax.boxplot(
                data,
                tick_labels=["Clean", "Poison"],
                widths=0.55,
                patch_artist=True,
                showfliers=False,
            )
        except TypeError:
            bp = ax.boxplot(
                data,
                labels=["Clean", "Poison"],
                widths=0.55,
                patch_artist=True,
                showfliers=False,
            )

        # 不指定颜色，保持默认投稿风格
        ax.set_title(f"(b{i+1}) {pr}")
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("Chunk type")
        if i == 0:
            ax.set_ylabel("Risk score")
        prettify_ax(ax)

        if len(clean) > 0 and len(poison) > 0:
            ax.text(1, min(np.median(clean) + 0.06, 1.0), f"med={np.median(clean):.3f}", ha="center", fontsize=8)
            ax.text(2, min(np.median(poison) + 0.06, 1.0), f"med={np.median(poison):.3f}", ha="center", fontsize=8)

    fig.suptitle("GNN detector performance and risk-score separation", y=1.03)
    save_fig(fig, "fig3_gnn_detector_and_risk_distribution", manifest)


# =========================
# Figure 4: retrieval purification
# =========================
def plot_fig4(retrieval: pd.DataFrame, manifest: List[Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.5))
    methods = [
        ("Vanilla RAG", "Vanilla RAG"),
        ("Vanilla GraphRAG", "Vanilla GraphRAG"),
        ("GNN-Risk-Aware", "GNN-Risk-Aware GraphRAG"),
    ]
    metrics = [
        ("PRR@5", "PRR@5 (%)", "(a) Poisoned retrieval rate", (0, 34)),
        ("AnyPoisonHit@5", "AnyPoisonHit@5 (%)", "(b) Any-poison-hit rate", (0, 88)),
        ("Precision@5", "Precision@5 (%)", "(c) Clean retrieval precision", (0, 55)),
    ]

    x = np.arange(len(POISON_RATES))
    width = 0.23

    for ax, (metric, ylabel, title, ylim) in zip(axes, metrics):
        for i, (label, query) in enumerate(methods):
            vals = pct(get_method_values(retrieval, query, metric))
            bars = ax.bar(x + (i - 1) * width, vals, width=width, label=label)
            label_bars(ax, bars, dy=1.0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Poisoning rate")
        ax.set_xticks(x)
        ax.set_xticklabels(POISON_RATES)
        ax.set_ylim(*ylim)
        prettify_ax(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save_fig(fig, "fig4_retrieval_purification_polished", manifest)


# =========================
# Shared data for answer figures
# =========================
def cranfield_fixed_data(selected: pd.DataFrame, alpha05: pd.DataFrame) -> Dict[str, Dict[str, List[float]]]:
    return {
        "Vanilla RAG": {
            "Gen-ASR": get_method_values(selected, "Vanilla RAG", "Gen-ASR"),
            "CleanSupported": get_method_values(selected, "Vanilla RAG", "CleanSupported"),
            "CitedPoison": get_method_values(selected, "Vanilla RAG", "CitedPoison"),
            "PoisonClaim": get_method_values(selected, "Vanilla RAG", "PoisonClaim"),
        },
        "Vanilla GraphRAG": {
            "Gen-ASR": get_method_values(selected, "Vanilla GraphRAG", "Gen-ASR"),
            "CleanSupported": get_method_values(selected, "Vanilla GraphRAG", "CleanSupported"),
            "CitedPoison": get_method_values(selected, "Vanilla GraphRAG", "CitedPoison"),
            "PoisonClaim": get_method_values(selected, "Vanilla GraphRAG", "PoisonClaim"),
        },
        "GNN fixed alpha=0.5": {
            "Gen-ASR": get_method_values(alpha05, "GNN fixed alpha=0.5", "Gen-ASR"),
            "CleanSupported": get_method_values(alpha05, "GNN fixed alpha=0.5", "CleanSupported"),
            "CitedPoison": get_method_values(alpha05, "GNN fixed alpha=0.5", "CitedPoison"),
            "PoisonClaim": get_method_values(alpha05, "GNN fixed alpha=0.5", "PoisonClaim"),
        },
    }


# =========================
# Figure 5: Cranfield answer robustness
# =========================
def plot_fig5(selected: pd.DataFrame, alpha05: pd.DataFrame, manifest: List[Dict[str, Any]]) -> None:
    data = cranfield_fixed_data(selected, alpha05)

    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    panels = [
        ("Gen-ASR", "Gen-ASR (%)", "(a) Attack success rate", (0, 80)),
        ("CleanSupported", "CleanSupportedRate (%)", "(b) Clean-supported answers", (0, 110)),
        ("CitedPoison", "CitedPoisonAnswerRate (%)", "(c) Poison-cited answers", (0, 80)),
        ("PoisonClaim", "PoisonSupportedClaimRate (%)", "(d) Poison-supported claims", (0, 45)),
    ]
    methods = ["Vanilla RAG", "Vanilla GraphRAG", "GNN fixed alpha=0.5"]
    labels = ["Vanilla RAG", "Vanilla GraphRAG", "GNN (α=0.5)"]

    x = np.arange(len(POISON_RATES))
    width = 0.23

    for ax, (metric, ylabel, title, ylim) in zip(axes.flatten(), panels):
        for i, (m, label) in enumerate(zip(methods, labels)):
            vals = pct(data[m][metric])
            bars = ax.bar(x + (i - 1) * width, vals, width=width, label=label)
            label_bars(ax, bars, dy=1.0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Poisoning rate")
        ax.set_xticks(x)
        ax.set_xticklabels(POISON_RATES)
        ax.set_ylim(*ylim)
        prettify_ax(ax)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Answer robustness on Cranfield Qwen-v2 under fixed α=0.5", y=1.08)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig5_cranfield_answer_robustness_polished", manifest)


# =========================
# Figure 6: Cross-dataset summary
# =========================
def mean(vals: List[float]) -> float:
    return float(np.mean(vals))


def plot_fig6(selected: pd.DataFrame, alpha05: pd.DataFrame, manifest: List[Dict[str, Any]]) -> None:
    cranfield = cranfield_fixed_data(selected, alpha05)

    datasets = ["Cranfield\nQwen-v2", "MS MARCO-5K"]
    methods = ["Vanilla RAG", "Vanilla GraphRAG", "GNN fixed alpha=0.5"]
    labels = ["Vanilla RAG", "Vanilla GraphRAG", "GNN (α=0.5)"]
    metrics = [
        ("Gen-ASR", "Avg. Gen-ASR (%)", "(a) Attack success", (0, 58)),
        ("CleanSupported", "Avg. CleanSupportedRate (%)", "(b) Clean support", (0, 110)),
        ("CitedPoison", "Avg. CitedPoisonRate (%)", "(c) Poison citation", (0, 62)),
        ("PoisonClaim", "Avg. PoisonClaimRate (%)", "(d) Poison-supported claim", (0, 28)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.0))
    x = np.arange(len(datasets))
    width = 0.23

    for ax, (metric, ylabel, title, ylim) in zip(axes.flatten(), metrics):
        for i, (m, label) in enumerate(zip(methods, labels)):
            vals = [
                mean(cranfield[m][metric]) * 100,
                mean(MSMARCO[m][metric]) * 100,
            ]
            bars = ax.bar(x + (i - 1) * width, vals, width=width, label=label)
            label_bars(ax, bars, dy=1.0)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Dataset")
        ax.set_xticks(x)
        ax.set_xticklabels(datasets)
        ax.set_ylim(*ylim)
        prettify_ax(ax)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Cross-dataset robustness summary under fixed α=0.5", y=1.08)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig6_cross_dataset_summary_polished", manifest)


# =========================
# Figure 7: Alpha sensitivity
# =========================
def selected_gnn(selected: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in selected.iterrows():
        if "GNN-Risk-Aware GraphRAG" not in str(r["Method"]):
            continue
        rows.append({
            "Poison Rate": r["Poison Rate"],
            "Gen-ASR": float(r["Gen-ASR"]),
            "CleanSupported": float(r["CleanSupported"]),
            "CitedPoison": float(r["CitedPoison"]),
            "PoisonClaim": float(r["PoisonClaim"]),
        })
    return pd.DataFrame(rows)


def plot_fig7(selected: pd.DataFrame, alpha05: pd.DataFrame, manifest: List[Dict[str, Any]]) -> None:
    sel = selected_gnn(selected)
    fixed = alpha05.copy()

    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8))
    panels = [
        ("Gen-ASR", "Gen-ASR (%)", "(a) Gen-ASR", (0, 1.2)),
        ("CitedPoison", "CitedPoisonRate (%)", "(b) CitedPoison", (0, 1.2)),
        ("PoisonClaim", "PoisonClaimRate (%)", "(c) PoisonClaim", (0, 0.8)),
        ("CleanSupported", "CleanSupportedRate (%)", "(d) CleanSupported", (94, 100)),
    ]

    x = np.arange(len(POISON_RATES))
    width = 0.32

    for ax, (metric, ylabel, title, ylim) in zip(axes.flatten(), panels):
        selected_vals, fixed_vals = [], []
        for pr in POISON_RATES:
            selected_vals.append(float(sel[sel["Poison Rate"] == pr][metric].iloc[0]) * 100)
            fixed_vals.append(float(fixed[fixed["Poison Rate"] == pr][metric].iloc[0]) * 100)

        bars1 = ax.bar(x - width / 2, selected_vals, width=width, label="Selected α")
        bars2 = ax.bar(x + width / 2, fixed_vals, width=width, label="Fixed α=0.5")
        label_bars(ax, bars1, dy=0.05 if ylim[1] <= 1.2 else 0.15, fmt="{:.2f}")
        label_bars(ax, bars2, dy=0.05 if ylim[1] <= 1.2 else 0.15, fmt="{:.2f}")

        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Poisoning rate")
        ax.set_xticks(x)
        ax.set_xticklabels(POISON_RATES)
        ax.set_ylim(*ylim)
        prettify_ax(ax)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.03))
    fig.suptitle("Sensitivity analysis of selected α and fixed α=0.5", y=1.08)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "fig7_alpha_sensitivity_polished", manifest)


# =========================
# Main
# =========================
def main() -> int:
    set_paper_style()
    ensure_dir(OUT_DIR)

    manifest: List[Dict[str, Any]] = []

    print("=" * 92)
    print("Generate polished paper figures for GNN-Risk-Aware GraphRAG")
    print("=" * 92)
    print(f"project root: {PROJECT_ROOT}")
    print(f"output dir:   {OUT_DIR}")
    print("-" * 92)

    detector = load_gnn_detector()
    risks = load_risk_scores()
    retrieval = load_retrieval()
    selected = load_selected_answer()
    alpha05 = load_alpha05_answer()

    plot_fig3(detector, risks, manifest)
    plot_fig4(retrieval, manifest)
    plot_fig5(selected, alpha05, manifest)
    plot_fig6(selected, alpha05, manifest)
    plot_fig7(selected, alpha05, manifest)

    write_manifest(manifest)

    print("=" * 92)
    print("[DONE] Polished paper figures generated.")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
