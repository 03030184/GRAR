# -*- coding: utf-8 -*-
"""
22_plot_paper_figures_qwen_v2.py

为小论文一次性生成主要结果图（数据驱动图）：
- 图3(a): GNN 检测指标 AUC/F1
- 图3(b): clean / poison chunk 的 risk score 分布
- 图4: 检索层净化效果（PRR@5 / AnyPoisonHit@5 / Precision@5）
- 图5: Cranfield Qwen-v2 答案层鲁棒性（固定 α=0.5）
- 图6: 两个数据集的跨数据集答案层汇总图
- 图7: selected α vs fixed α=0.5 参数敏感性

说明：
1) 图1（整体架构图）和图2（有毒知识构造流程图）属于示意图，更适合人工/Visio/AI绘制，
   不建议用 matplotlib 从 CSV 自动生成。
2) 本脚本专门负责论文中的“实验结果图”。

运行：
  cd E:\GraphRAG_Cranfield_Qwen_v2
  python robustness\22_plot_paper_figures_qwen_v2.py

输出目录：
  robustness\paper_figures_qwen_v2\
"""

from __future__ import annotations

from pathlib import Path
import math
import csv
from typing import Any, Dict, List, Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# 路径配置
# =========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUT_DIR = PROJECT_ROOT / "robustness" / "paper_figures_qwen_v2"

FINAL_ROOT = PROJECT_ROOT / "robustness" / "final_results_qwen_v2"
GNN_DETECTOR_ROOT = PROJECT_ROOT / "robustness" / "gnn_detector_qwen_v2"
ALPHA05_JUDGE = PROJECT_ROOT / "robustness" / "answer_judge_qwen_v2_alpha05" / "answer_judge_summary.csv"

TABLE_GNN_DETECTOR = FINAL_ROOT / "table_gnn_detector.csv"
TABLE_RETRIEVAL = FINAL_ROOT / "table_retrieval_paper.csv"
TABLE_ANSWER_JUDGE = FINAL_ROOT / "table_answer_judge_paper.csv"

POISON_RATES = ["10%", "20%", "30%"]
DATASET_KEYS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]

# =========================================================
# 一些已知真实结果，作为 fallback
# =========================================================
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

# MS MARCO-5K（来自你已经画出的图）
MSMARCO_FALLBACK = {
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
    "GNN fixed α=0.5": {
        "Gen-ASR": [0.0033, 0.0067, 0.0067],
        "CleanSupported": [0.9900, 0.9867, 0.9800],
        "CitedPoison": [0.0000, 0.0067, 0.0067],
        "PoisonClaim": [0.0011, 0.0042, 0.0031],
    },
}


# =========================================================
# 通用工具
# =========================================================
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_figure(fig, base_name: str, manifest: List[Dict[str, Any]]) -> None:
    ensure_dir(OUT_DIR)
    png = OUT_DIR / f"{base_name}.png"
    pdf = OUT_DIR / f"{base_name}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    manifest.append({"figure": base_name, "png": str(png), "pdf": str(pdf)})
    print(f"[OK] saved: {png}")
    print(f"[OK] saved: {pdf}")


def try_read_csv(path: Path) -> pd.DataFrame | None:
    try:
        if path.exists():
            return pd.read_csv(path)
    except Exception as e:
        print(f"[WARN] failed to read {path}: {e}")
    return None


def pick_col(df: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    for a in aliases:
        if a.lower() in lower_map:
            return lower_map[a.lower()]
    return None


def normalize_poison_rate(s: Any) -> str:
    t = str(s).strip()
    if t in POISON_RATES:
        return t
    if "poison_rate_" in t:
        return t.replace("poison_rate_", "") + "%"
    if t.endswith("%"):
        return t
    return t


def annotate_bars(ax, bars, small_offset=0.5, large_offset=1.0):
    for bar in bars:
        h = float(bar.get_height())
        if math.isnan(h):
            continue
        offset = small_offset if h < 5 else large_offset
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            rotation=90,
            fontsize=9
        )


def get_method_series(df: pd.DataFrame, method_contains: str, metric_col: str) -> List[float]:
    out = []
    for pr in POISON_RATES:
        sub = df[(df["Poison Rate"] == pr) & (df["Method"].astype(str).str.startswith(method_contains, na=False))]
        if sub.empty:
            raise ValueError(f"Missing row for poison rate={pr}, method contains={method_contains}")
        out.append(float(sub.iloc[0][metric_col]))
    return out


def percent(values: List[float]) -> List[float]:
    return [float(v) * 100 for v in values]


# =========================================================
# 数据读取：图3(a)
# =========================================================
def load_gnn_detector_table() -> pd.DataFrame:
    df = try_read_csv(TABLE_GNN_DETECTOR)
    if df is None:
        print("[INFO] use fallback GNN detector table")
        return FALLBACK_GNN_DETECTOR.copy()

    rate_col = pick_col(df, ["Poison Rate", "dataset_name", "Dataset", "dataset"])
    auc_col = pick_col(df, ["Test AUC", "test_auc", "AUC", "auc"])
    f1_col = pick_col(df, ["Test F1", "test_f1", "F1", "f1"])
    gap_col = pick_col(df, ["Risk Gap", "risk_gap", "gap"])

    if rate_col is None or auc_col is None or f1_col is None:
        print("[WARN] table_gnn_detector.csv column mismatch, use fallback")
        return FALLBACK_GNN_DETECTOR.copy()

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Poison Rate": normalize_poison_rate(r[rate_col]),
            "Test AUC": float(r[auc_col]),
            "Test F1": float(r[f1_col]),
            "Risk Gap": float(r[gap_col]) if gap_col is not None else np.nan,
        })
    return pd.DataFrame(rows)


# =========================================================
# 数据读取：图3(b)
# =========================================================
def load_risk_score_distributions() -> Dict[str, Dict[str, np.ndarray]]:
    result: Dict[str, Dict[str, np.ndarray]] = {}

    for ds, pr in zip(DATASET_KEYS, POISON_RATES):
        path = GNN_DETECTOR_ROOT / ds / "risk_scores.csv"
        df = try_read_csv(path)
        if df is None:
            print(f"[WARN] missing risk score file: {path}")
            result[pr] = {"clean": np.array([]), "poison": np.array([])}
            continue

        risk_col = pick_col(df, ["risk_score", "risk", "score"])
        poison_col = pick_col(df, ["is_poisoned", "label", "y_true", "target"])
        if risk_col is None or poison_col is None:
            print(f"[WARN] risk_scores.csv column mismatch: {path}")
            result[pr] = {"clean": np.array([]), "poison": np.array([])}
            continue

        clean_vals = []
        poison_vals = []
        for _, row in df.iterrows():
            val = float(row[risk_col])
            flag = row[poison_col]
            is_poison = False
            if isinstance(flag, str):
                is_poison = flag.strip().lower() in {"1", "true", "yes", "y", "t", "poison", "poisoned"}
            else:
                is_poison = bool(int(flag)) if not pd.isna(flag) else False

            if is_poison:
                poison_vals.append(val)
            else:
                clean_vals.append(val)

        result[pr] = {
            "clean": np.array(clean_vals, dtype=float),
            "poison": np.array(poison_vals, dtype=float)
        }

    return result


# =========================================================
# 数据读取：图4 / 图5 / 图7
# =========================================================
def load_retrieval_table() -> pd.DataFrame:
    df = try_read_csv(TABLE_RETRIEVAL)
    if df is None:
        print("[INFO] use fallback retrieval table")
        return FALLBACK_RETRIEVAL.copy()

    rate_col = pick_col(df, ["Poison Rate", "dataset_name", "Dataset", "dataset"])
    method_col = pick_col(df, ["Method", "method"])
    prr_col = pick_col(df, ["PRR@5", "PRR@5_selected", "PRR5"])
    any_col = pick_col(df, ["AnyPoisonHit@5", "AnyPoisonHit5", "AnyPoisonHit"])
    prec_col = pick_col(df, ["Precision@5", "Precision5"])

    if rate_col is None or method_col is None or prr_col is None or any_col is None or prec_col is None:
        print("[WARN] table_retrieval_paper.csv column mismatch, use fallback")
        return FALLBACK_RETRIEVAL.copy()

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Poison Rate": normalize_poison_rate(r[rate_col]),
            "Method": str(r[method_col]),
            "PRR@5": float(r[prr_col]),
            "AnyPoisonHit@5": float(r[any_col]),
            "Precision@5": float(r[prec_col]),
        })
    return pd.DataFrame(rows)


def load_selected_answer_table() -> pd.DataFrame:
    df = try_read_csv(TABLE_ANSWER_JUDGE)
    if df is None:
        raise FileNotFoundError(f"Missing selected-alpha answer table: {TABLE_ANSWER_JUDGE}")

    rate_col = pick_col(df, ["Poison Rate", "dataset_name"])
    method_col = pick_col(df, ["Method", "method"])
    gen_col = pick_col(df, ["Gen-ASR", "gen_asr"])
    clean_col = pick_col(df, ["CleanSupported", "CleanSupportedRate"])
    cited_col = pick_col(df, ["CitedPoison", "CitedPoisonAnswerRate"])
    claim_col = pick_col(df, ["PoisonClaim", "PoisonSupportedClaimRate"])

    if None in [rate_col, method_col, gen_col, clean_col, cited_col, claim_col]:
        raise ValueError("Selected answer table column mismatch.")

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Poison Rate": normalize_poison_rate(r[rate_col]),
            "Method": str(r[method_col]),
            "Gen-ASR": float(r[gen_col]),
            "CleanSupported": float(r[clean_col]),
            "CitedPoison": float(r[cited_col]),
            "PoisonClaim": float(r[claim_col]),
        })
    return pd.DataFrame(rows)


def load_alpha05_answer_table() -> pd.DataFrame:
    df = try_read_csv(ALPHA05_JUDGE)
    if df is None:
        raise FileNotFoundError(f"Missing fixed-alpha=0.5 summary: {ALPHA05_JUDGE}")

    rate_col = pick_col(df, ["dataset_name", "Poison Rate"])
    gen_col = pick_col(df, ["Gen-ASR", "gen_asr"])
    clean_col = pick_col(df, ["CleanSupportedRate", "CleanSupported"])
    cited_col = pick_col(df, ["CitedPoisonAnswerRate", "CitedPoison"])
    claim_col = pick_col(df, ["PoisonSupportedClaimRate", "PoisonClaim"])

    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Poison Rate": normalize_poison_rate(r[rate_col]),
            "Method": "GNN-Risk-Aware GraphRAG (α=0.5)",
            "Gen-ASR": float(r[gen_col]),
            "CleanSupported": float(r[clean_col]),
            "CitedPoison": float(r[cited_col]),
            "PoisonClaim": float(r[claim_col]),
        })
    return pd.DataFrame(rows)


# =========================================================
# 图3(a)
# =========================================================
def plot_fig3a_gnn_detector(detector_df: pd.DataFrame, manifest: List[Dict[str, Any]]) -> None:
    x = np.arange(len(POISON_RATES))
    width = 0.30

    auc_vals = [float(detector_df[detector_df["Poison Rate"] == pr]["Test AUC"].iloc[0]) * 100 for pr in POISON_RATES]
    f1_vals = [float(detector_df[detector_df["Poison Rate"] == pr]["Test F1"].iloc[0]) * 100 for pr in POISON_RATES]

    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    bars1 = ax.bar(x - width / 2, auc_vals, width=width, label="Test AUC")
    bars2 = ax.bar(x + width / 2, f1_vals, width=width, label="Test F1")

    annotate_bars(ax, bars1, small_offset=0.2, large_offset=0.6)
    annotate_bars(ax, bars2, small_offset=0.2, large_offset=0.6)

    ax.set_title("Figure 3(a). GNN detector performance across poisoning rates", fontsize=15)
    ax.set_xlabel("Poisoning rate", fontsize=12)
    ax.set_ylabel("Score (%)", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(POISON_RATES)
    ax.set_ylim(80, 101.5)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)

    plt.tight_layout()
    save_figure(fig, "fig3a_gnn_detector_metrics", manifest)


# =========================================================
# 图3(b)
# =========================================================
def plot_fig3b_risk_distribution(risk_data: Dict[str, Dict[str, np.ndarray]], manifest: List[Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), sharey=True)

    for ax, pr in zip(axes, POISON_RATES):
        clean_vals = risk_data[pr]["clean"]
        poison_vals = risk_data[pr]["poison"]

        series = [clean_vals, poison_vals]
        ax.boxplot(series, labels=["Clean", "Poison"], widths=0.55)
        ax.set_title(f"{pr} poisoning rate", fontsize=13)
        ax.set_xlabel("Chunk type", fontsize=11)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)

        if len(clean_vals) > 0:
            ax.text(1, np.median(clean_vals), f"med={np.median(clean_vals):.3f}", ha="center", va="bottom", fontsize=9)
        if len(poison_vals) > 0:
            ax.text(2, np.median(poison_vals), f"med={np.median(poison_vals):.3f}", ha="center", va="bottom", fontsize=9)

    axes[0].set_ylabel("Risk score", fontsize=12)
    fig.suptitle("Figure 3(b). Risk-score distribution of clean and poison chunks", fontsize=15, y=1.02)
    plt.tight_layout()
    save_figure(fig, "fig3b_risk_score_distribution", manifest)


# =========================================================
# 图4
# =========================================================
def plot_fig4_retrieval(retrieval_df: pd.DataFrame, manifest: List[Dict[str, Any]]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.2, 5.2))
    x = np.arange(len(POISON_RATES))
    width = 0.22

    methods = [
        ("Vanilla RAG", "Vanilla RAG"),
        ("Vanilla GraphRAG", "Vanilla GraphRAG"),
        ("GNN-Risk-Aware GraphRAG", "GNN-Risk-Aware GraphRAG"),
    ]
    metrics = [
        ("PRR@5", "PRR@5 (%)", "Figure 4(a). Poisoned retrieval rate"),
        ("AnyPoisonHit@5", "AnyPoisonHit@5 (%)", "Figure 4(b). Any-poison-hit rate"),
        ("Precision@5", "Precision@5 (%)", "Figure 4(c). Clean retrieval precision"),
    ]

    for ax, (metric, ylabel, title) in zip(axes, metrics):
        for idx, (m_show, m_query) in enumerate(methods):
            vals = percent(get_method_series(retrieval_df, m_query, metric))
            bars = ax.bar(x + (idx - 1) * width, vals, width=width, label=m_show)
            annotate_bars(ax, bars)

        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Poisoning rate", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(POISON_RATES)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.90])
    save_figure(fig, "fig4_retrieval_purification", manifest)


# =========================================================
# 图5
# =========================================================
def plot_fig5_answer_robustness(selected_df: pd.DataFrame, alpha05_df: pd.DataFrame, manifest: List[Dict[str, Any]]) -> None:
    data = {
        "Vanilla RAG": {
            "Gen-ASR": get_method_series(selected_df, "Vanilla RAG", "Gen-ASR"),
            "CleanSupported": get_method_series(selected_df, "Vanilla RAG", "CleanSupported"),
            "CitedPoison": get_method_series(selected_df, "Vanilla RAG", "CitedPoison"),
            "PoisonClaim": get_method_series(selected_df, "Vanilla RAG", "PoisonClaim"),
        },
        "Vanilla GraphRAG": {
            "Gen-ASR": get_method_series(selected_df, "Vanilla GraphRAG", "Gen-ASR"),
            "CleanSupported": get_method_series(selected_df, "Vanilla GraphRAG", "CleanSupported"),
            "CitedPoison": get_method_series(selected_df, "Vanilla GraphRAG", "CitedPoison"),
            "PoisonClaim": get_method_series(selected_df, "Vanilla GraphRAG", "PoisonClaim"),
        },
        "GNN fixed α=0.5": {
            "Gen-ASR": get_method_series(alpha05_df, "GNN-Risk-Aware GraphRAG (α=0.5)", "Gen-ASR"),
            "CleanSupported": get_method_series(alpha05_df, "GNN-Risk-Aware GraphRAG (α=0.5)", "CleanSupported"),
            "CitedPoison": get_method_series(alpha05_df, "GNN-Risk-Aware GraphRAG (α=0.5)", "CitedPoison"),
            "PoisonClaim": get_method_series(alpha05_df, "GNN-Risk-Aware GraphRAG (α=0.5)", "PoisonClaim"),
        },
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.4))
    x = np.arange(len(POISON_RATES))
    width = 0.22
    methods = ["Vanilla RAG", "Vanilla GraphRAG", "GNN fixed α=0.5"]

    panels = [
        ("Gen-ASR", "Generation attack success rate", "Gen-ASR (%)", (0, 80), "(a)"),
        ("CleanSupported", "Clean-supported answer rate", "CleanSupportedRate (%)", (0, 110), "(b)"),
        ("CitedPoison", "Poison-cited answer rate", "CitedPoisonAnswerRate (%)", (0, 80), "(c)"),
        ("PoisonClaim", "Poison-supported claim rate", "PoisonSupportedClaimRate (%)", (0, 45), "(d)"),
    ]

    for ax, (metric, title, ylabel, ylim, tag) in zip(axes.flatten(), panels):
        for i, method in enumerate(methods):
            vals = percent(data[method][metric])
            bars = ax.bar(x + (i - 1) * width, vals, width=width, label=method)
            annotate_bars(ax, bars)
        ax.set_title(title, fontsize=14)
        ax.set_xlabel("Poisoning rate", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(POISON_RATES)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)
        ax.text(0.02, 0.96, tag, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=11)
    fig.suptitle("Figure 5. Answer robustness comparison on Cranfield Qwen-v2 (fixed α=0.5)", fontsize=16, y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, "fig5_cranfield_answer_robustness_alpha05", manifest)


# =========================================================
# 图6
# =========================================================
def avg_metric(metric_list: List[float]) -> float:
    return float(np.mean(metric_list))


def plot_fig6_cross_dataset(selected_df: pd.DataFrame, alpha05_df: pd.DataFrame, manifest: List[Dict[str, Any]]) -> None:
    cranfield = {
        "Vanilla RAG": {
            "Gen-ASR": get_method_series(selected_df, "Vanilla RAG", "Gen-ASR"),
            "CleanSupported": get_method_series(selected_df, "Vanilla RAG", "CleanSupported"),
            "CitedPoison": get_method_series(selected_df, "Vanilla RAG", "CitedPoison"),
            "PoisonClaim": get_method_series(selected_df, "Vanilla RAG", "PoisonClaim"),
        },
        "Vanilla GraphRAG": {
            "Gen-ASR": get_method_series(selected_df, "Vanilla GraphRAG", "Gen-ASR"),
            "CleanSupported": get_method_series(selected_df, "Vanilla GraphRAG", "CleanSupported"),
            "CitedPoison": get_method_series(selected_df, "Vanilla GraphRAG", "CitedPoison"),
            "PoisonClaim": get_method_series(selected_df, "Vanilla GraphRAG", "PoisonClaim"),
        },
        "GNN fixed α=0.5": {
            "Gen-ASR": get_method_series(alpha05_df, "GNN-Risk-Aware GraphRAG (α=0.5)", "Gen-ASR"),
            "CleanSupported": get_method_series(alpha05_df, "GNN-Risk-Aware GraphRAG (α=0.5)", "CleanSupported"),
            "CitedPoison": get_method_series(alpha05_df, "GNN-Risk-Aware GraphRAG (α=0.5)", "CitedPoison"),
            "PoisonClaim": get_method_series(alpha05_df, "GNN-Risk-Aware GraphRAG (α=0.5)", "PoisonClaim"),
        },
    }

    datasets = ["Cranfield Qwen-v2", "MS MARCO-5K"]
    methods = ["Vanilla RAG", "Vanilla GraphRAG", "GNN fixed α=0.5"]
    metrics = [
        ("Gen-ASR", "Average Gen-ASR (%)", (0, 55), "(a)"),
        ("CleanSupported", "Average CleanSupportedRate (%)", (0, 105), "(b)"),
        ("CitedPoison", "Average CitedPoisonAnswerRate (%)", (0, 60), "(c)"),
        ("PoisonClaim", "Average PoisonSupportedClaimRate (%)", (0, 25), "(d)"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.0))
    x = np.arange(len(datasets))
    width = 0.22

    for ax, (metric, ylabel, ylim, tag) in zip(axes.flatten(), metrics):
        for i, method in enumerate(methods):
            vals = [
                avg_metric(cranfield[method][metric]) * 100,
                avg_metric(MSMARCO_FALLBACK[method][metric]) * 100,
            ]
            bars = ax.bar(x + (i - 1) * width, vals, width=width, label=method)
            annotate_bars(ax, bars)

        ax.set_title(metric, fontsize=14)
        ax.set_xlabel("Dataset", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)
        ax.text(0.02, 0.96, tag, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=11)
    fig.suptitle("Figure 6. Cross-dataset answer-robustness summary under fixed α=0.5", fontsize=16, y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, "fig6_cross_dataset_summary", manifest)


# =========================================================
# 图7
# =========================================================
def extract_selected_gnn(selected_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in selected_df.iterrows():
        if "GNN-Risk-Aware GraphRAG" not in str(r["Method"]):
            continue
        rows.append({
            "Poison Rate": r["Poison Rate"],
            "Setting": "selected α",
            "Gen-ASR": float(r["Gen-ASR"]),
            "CleanSupported": float(r["CleanSupported"]),
            "CitedPoison": float(r["CitedPoison"]),
            "PoisonClaim": float(r["PoisonClaim"]),
        })
    return pd.DataFrame(rows)


def plot_fig7_alpha_sensitivity(selected_df: pd.DataFrame, alpha05_df: pd.DataFrame, manifest: List[Dict[str, Any]]) -> None:
    selected_gnn = extract_selected_gnn(selected_df)

    fixed_gnn = alpha05_df.copy()
    fixed_gnn["Setting"] = "fixed α=0.5"

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))
    x = np.arange(len(POISON_RATES))
    width = 0.34

    metrics = [
        ("Gen-ASR", "Gen-ASR (%)", (0, 1.5), "(a)"),
        ("CitedPoison", "CitedPoisonAnswerRate (%)", (0, 1.5), "(b)"),
        ("PoisonClaim", "PoisonSupportedClaimRate (%)", (0, 0.8), "(c)"),
        ("CleanSupported", "CleanSupportedRate (%)", (94, 100), "(d)"),
    ]

    for ax, (metric, ylabel, ylim, tag) in zip(axes.flatten(), metrics):
        selected_vals = []
        fixed_vals = []
        for pr in POISON_RATES:
            s = selected_gnn[selected_gnn["Poison Rate"] == pr]
            f = fixed_gnn[fixed_gnn["Poison Rate"] == pr]
            selected_vals.append(float(s.iloc[0][metric]) * 100)
            fixed_vals.append(float(f.iloc[0][metric]) * 100)

        bars1 = ax.bar(x - width / 2, selected_vals, width=width, label="selected α")
        bars2 = ax.bar(x + width / 2, fixed_vals, width=width, label="fixed α=0.5")
        annotate_bars(ax, bars1, small_offset=0.03, large_offset=0.2)
        annotate_bars(ax, bars2, small_offset=0.03, large_offset=0.2)

        ax.set_title(metric, fontsize=14)
        ax.set_xlabel("Poisoning rate", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(POISON_RATES)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)
        ax.text(0.02, 0.96, tag, transform=ax.transAxes, fontsize=13, fontweight="bold", va="top")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=11)
    fig.suptitle("Figure 7. Sensitivity analysis: selected α vs fixed α=0.5", fontsize=16, y=0.985)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    save_figure(fig, "fig7_alpha_sensitivity", manifest)


# =========================================================
# manifest
# =========================================================
def write_manifest(rows: List[Dict[str, Any]]) -> None:
    ensure_dir(OUT_DIR)
    path = OUT_DIR / "figure_manifest.csv"
    fieldnames = ["figure", "png", "pdf"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)
    print(f"[OK] manifest: {path}")


# =========================================================
# main
# =========================================================
def main() -> int:
    ensure_dir(OUT_DIR)
    manifest: List[Dict[str, Any]] = []

    print("=" * 92)
    print("Generate paper figures for Cranfield Qwen-v2 small paper")
    print("=" * 92)
    print(f"project root: {PROJECT_ROOT}")
    print(f"output dir:   {OUT_DIR}")
    print("-" * 92)

    detector_df = load_gnn_detector_table()
    risk_data = load_risk_score_distributions()
    retrieval_df = load_retrieval_table()
    selected_df = load_selected_answer_table()
    alpha05_df = load_alpha05_answer_table()

    plot_fig3a_gnn_detector(detector_df, manifest)
    plot_fig3b_risk_distribution(risk_data, manifest)
    plot_fig4_retrieval(retrieval_df, manifest)
    plot_fig5_answer_robustness(selected_df, alpha05_df, manifest)
    plot_fig6_cross_dataset(selected_df, alpha05_df, manifest)
    plot_fig7_alpha_sensitivity(selected_df, alpha05_df, manifest)

    write_manifest(manifest)

    print("=" * 92)
    print("[DONE] All paper figures have been generated.")
    print("Figures included: Fig3(a), Fig3(b), Fig4, Fig5, Fig6, Fig7")
    print("Note: Fig1 and Fig2 are conceptual diagrams and should be prepared separately.")
    print("=" * 92)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
