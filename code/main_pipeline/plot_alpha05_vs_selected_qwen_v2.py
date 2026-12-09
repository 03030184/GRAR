# -*- coding: utf-8 -*-
"""
plot_alpha05_vs_selected_qwen_v2.py

用于 Cranfield Qwen-v2 小论文画图：
1) 固定 alpha=0.5 的答案鲁棒性 2x2 柱状图
2) selected alpha 与 fixed alpha=0.5 的 GNN 方法对比图

不会覆盖原实验结果，只读取已完成的 judge summary 文件。

输入：
  robustness/final_results_qwen_v2/table_answer_judge_paper.csv
  robustness/answer_judge_qwen_v2_alpha05/answer_judge_summary.csv

输出：
  robustness/final_results_qwen_v2/figures_qwen_v2_alpha05/
    fig_answer_robustness_alpha05.png / .pdf
    fig_selected_vs_alpha05.png / .pdf
    table_selected_vs_alpha05.csv
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SELECTED_TABLE = PROJECT_ROOT / "robustness" / "final_results_qwen_v2" / "table_answer_judge_paper.csv"
ALPHA05_SUMMARY = PROJECT_ROOT / "robustness" / "answer_judge_qwen_v2_alpha05" / "answer_judge_summary.csv"

OUT_DIR = PROJECT_ROOT / "robustness" / "final_results_qwen_v2" / "figures_qwen_v2_alpha05"

POISON_RATES = ["10%", "20%", "30%"]


def ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")


def read_selected_answer_table() -> pd.DataFrame:
    ensure_exists(SELECTED_TABLE)
    df = pd.read_csv(SELECTED_TABLE)

    required_cols = [
        "Poison Rate", "Method", "Gen-ASR", "CleanSupported",
        "PoisonClaim", "CitedPoison"
    ]
    for c in required_cols:
        if c not in df.columns:
            raise ValueError(f"Selected table missing column: {c}")

    return df


def read_alpha05_summary() -> pd.DataFrame:
    ensure_exists(ALPHA05_SUMMARY)
    df = pd.read_csv(ALPHA05_SUMMARY)

    rows = []
    for _, r in df.iterrows():
        ds = str(r["dataset_name"])
        poison_rate = ds.replace("poison_rate_", "") + "%"
        rows.append({
            "Poison Rate": poison_rate,
            "Method": "GNN-Risk-Aware GraphRAG (alpha=0.5)",
            "Gen-ASR": float(r["Gen-ASR"]),
            "CleanSupported": float(r["CleanSupportedRate"]),
            "Unsupported": float(r["UnsupportedRate"]),
            "CSR": float(r["CSR"]),
            "UCR": float(r["UCR"]),
            "PoisonClaim": float(r["PoisonSupportedClaimRate"]),
            "CitedPoison": float(r["CitedPoisonAnswerRate"]),
        })

    return pd.DataFrame(rows)


def get_series(df: pd.DataFrame, method_contains: str, metric: str) -> List[float]:
    values = []
    for pr in POISON_RATES:
        sub = df[(df["Poison Rate"] == pr) & (df["Method"].astype(str).str.contains(method_contains, regex=False))]
        if sub.empty:
            raise ValueError(f"Missing row: Poison Rate={pr}, method contains={method_contains}")
        values.append(float(sub.iloc[0][metric]))
    return values


def annotate_bars(ax, bars, y_offset=0.8):
    for bar in bars:
        h = bar.get_height()
        offset = y_offset if h < 5 else y_offset * 1.4
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + offset,
            f"{h:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9
        )


def draw_panel(ax, title, ylabel, data_dict, metric_key, ylim=None, panel_tag=""):
    x = np.arange(len(POISON_RATES))
    width = 0.22

    methods = ["Vanilla RAG", "Vanilla GraphRAG", "GNN fixed alpha=0.5"]
    offsets = [-width, 0, width]

    for method, off in zip(methods, offsets):
        vals = [v * 100 for v in data_dict[method][metric_key]]
        bars = ax.bar(x + off, vals, width=width, label=method)
        annotate_bars(ax, bars)

    ax.set_title(title, fontsize=15)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_xlabel("Poisoning rate", fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(POISON_RATES, fontsize=11)
    ax.tick_params(axis="y", labelsize=11)
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if panel_tag:
        ax.text(0.02, 0.96, panel_tag, transform=ax.transAxes,
                fontsize=14, fontweight="bold", va="top")


def plot_answer_robustness_alpha05(selected_df: pd.DataFrame, alpha05_df: pd.DataFrame) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = {
        "Vanilla RAG": {
            "Gen-ASR": get_series(selected_df, "Vanilla RAG", "Gen-ASR"),
            "CleanSupported": get_series(selected_df, "Vanilla RAG", "CleanSupported"),
            "CitedPoison": get_series(selected_df, "Vanilla RAG", "CitedPoison"),
            "PoisonClaim": get_series(selected_df, "Vanilla RAG", "PoisonClaim"),
        },
        "Vanilla GraphRAG": {
            "Gen-ASR": get_series(selected_df, "Vanilla GraphRAG", "Gen-ASR"),
            "CleanSupported": get_series(selected_df, "Vanilla GraphRAG", "CleanSupported"),
            "CitedPoison": get_series(selected_df, "Vanilla GraphRAG", "CitedPoison"),
            "PoisonClaim": get_series(selected_df, "Vanilla GraphRAG", "PoisonClaim"),
        },
        "GNN fixed alpha=0.5": {
            "Gen-ASR": get_series(alpha05_df, "GNN-Risk-Aware GraphRAG (alpha=0.5)", "Gen-ASR"),
            "CleanSupported": get_series(alpha05_df, "GNN-Risk-Aware GraphRAG (alpha=0.5)", "CleanSupported"),
            "CitedPoison": get_series(alpha05_df, "GNN-Risk-Aware GraphRAG (alpha=0.5)", "CitedPoison"),
            "PoisonClaim": get_series(alpha05_df, "GNN-Risk-Aware GraphRAG (alpha=0.5)", "PoisonClaim"),
        },
    }

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

    draw_panel(axes[0, 0], "Generation attack success rate", "Gen-ASR", data, "Gen-ASR", ylim=(0, 80), panel_tag="(a)")
    draw_panel(axes[0, 1], "Clean-supported answer rate", "CleanSupportedRate", data, "CleanSupported", ylim=(0, 110), panel_tag="(b)")
    draw_panel(axes[1, 0], "Poison-cited answer rate", "CitedPoisonAnswerRate", data, "CitedPoison", ylim=(0, 80), panel_tag="(c)")
    draw_panel(axes[1, 1], "Poison-supported claim rate", "PoisonSupportedClaimRate", data, "PoisonClaim", ylim=(0, 45), panel_tag="(d)")

    fig.suptitle("Answer robustness comparison across retrieval methods", fontsize=21, fontweight="bold", y=0.985)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=12, frameon=False, bbox_to_anchor=(0.5, 0.945))

    plt.tight_layout(rect=[0, 0, 1, 0.90])

    png = OUT_DIR / "fig_answer_robustness_alpha05.png"
    pdf = OUT_DIR / "fig_answer_robustness_alpha05.pdf"
    plt.savefig(png, dpi=300, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    plt.close()

    print(f"[OK] saved: {png}")
    print(f"[OK] saved: {pdf}")


def selected_gnn_rows(selected_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in selected_df.iterrows():
        method = str(r["Method"])
        if "GNN-Risk-Aware GraphRAG" not in method:
            continue
        rows.append({
            "Poison Rate": r["Poison Rate"],
            "Setting": "selected alpha",
            "Gen-ASR": float(r["Gen-ASR"]),
            "CleanSupported": float(r["CleanSupported"]),
            "CitedPoison": float(r["CitedPoison"]),
            "PoisonClaim": float(r["PoisonClaim"]),
        })
    return pd.DataFrame(rows)


def plot_selected_vs_alpha05(selected_df: pd.DataFrame, alpha05_df: pd.DataFrame) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    selected_gnn = selected_gnn_rows(selected_df)

    fixed_gnn = alpha05_df.copy()
    fixed_gnn["Setting"] = "fixed alpha=0.5"
    fixed_gnn = fixed_gnn[[
        "Poison Rate", "Setting", "Gen-ASR",
        "CleanSupported", "CitedPoison", "PoisonClaim"
    ]]

    comp = pd.concat([selected_gnn, fixed_gnn], ignore_index=True)
    comp.to_csv(OUT_DIR / "table_selected_vs_alpha05.csv", index=False, encoding="utf-8-sig")

    metrics = [
        ("Gen-ASR", "Gen-ASR", (0, 2.0)),
        ("CitedPoison", "CitedPoisonAnswerRate", (0, 2.0)),
        ("PoisonClaim", "PoisonSupportedClaimRate", (0, 1.0)),
        ("CleanSupported", "CleanSupportedRate", (90, 100)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    axes = axes.flatten()
    x = np.arange(len(POISON_RATES))
    width = 0.32

    for ax, (metric, ylabel, ylim) in zip(axes, metrics):
        selected_vals = []
        fixed_vals = []
        for pr in POISON_RATES:
            s = comp[(comp["Poison Rate"] == pr) & (comp["Setting"] == "selected alpha")]
            f05 = comp[(comp["Poison Rate"] == pr) & (comp["Setting"] == "fixed alpha=0.5")]
            selected_vals.append(float(s.iloc[0][metric]) * 100)
            fixed_vals.append(float(f05.iloc[0][metric]) * 100)

        bars1 = ax.bar(x - width / 2, selected_vals, width=width, label="selected alpha")
        bars2 = ax.bar(x + width / 2, fixed_vals, width=width, label="fixed alpha=0.5")

        annotate_bars(ax, bars1, y_offset=0.05 if ylim[1] <= 2 else 0.4)
        annotate_bars(ax, bars2, y_offset=0.05 if ylim[1] <= 2 else 0.4)

        ax.set_title(metric, fontsize=14)
        ax.set_ylabel(ylabel + " (%)", fontsize=11)
        ax.set_xlabel("Poisoning rate", fontsize=11)
        ax.set_xticks(x)
        ax.set_xticklabels(POISON_RATES)
        ax.grid(axis="y", linestyle="--", alpha=0.45)
        ax.set_axisbelow(True)
        ax.set_ylim(*ylim)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=12)
    fig.suptitle("Sensitivity comparison of selected alpha and fixed alpha=0.5", fontsize=18, fontweight="bold", y=0.985)

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    png = OUT_DIR / "fig_selected_vs_alpha05.png"
    pdf = OUT_DIR / "fig_selected_vs_alpha05.pdf"
    plt.savefig(png, dpi=300, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    plt.close()

    print(f"[OK] saved: {png}")
    print(f"[OK] saved: {pdf}")
    print(f"[OK] saved table: {OUT_DIR / 'table_selected_vs_alpha05.csv'}")


def main() -> int:
    print("=" * 88)
    print("Plot alpha=0.5 and selected-alpha comparison for Cranfield Qwen-v2")
    print("=" * 88)
    print(f"project root: {PROJECT_ROOT}")
    print(f"selected table: {SELECTED_TABLE}")
    print(f"alpha05 summary: {ALPHA05_SUMMARY}")
    print(f"output dir: {OUT_DIR}")
    print("-" * 88)

    selected_df = read_selected_answer_table()
    alpha05_df = read_alpha05_summary()

    plot_answer_robustness_alpha05(selected_df, alpha05_df)
    plot_selected_vs_alpha05(selected_df, alpha05_df)

    print("=" * 88)
    print("[DONE] All figures generated.")
    print("=" * 88)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
