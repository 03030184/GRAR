# -*- coding: utf-8 -*-
"""
19_plot_gnn_all_figures_qwen_v2.py

Draw paper-ready figures for Cranfield Qwen-v2 final results.

Recommended location:
  E:\GraphRAG_Cranfield_Qwen_v2\robustness\19_plot_gnn_all_figures_qwen_v2.py

Run:
  cd E:\GraphRAG_Cranfield_Qwen_v2
  python robustness\19_plot_gnn_all_figures_qwen_v2.py

Inputs from Step 20 alpha-safe final results:
  robustness/final_results_qwen_v2/table_selected_alpha.csv
  robustness/final_results_qwen_v2/table_gnn_detector.csv
  robustness/final_results_qwen_v2/table_retrieval_paper.csv
  robustness/final_results_qwen_v2/table_generation_context.csv
  robustness/final_results_qwen_v2/table_answer_judge_paper.csv
  robustness/final_results_qwen_v2/table_end_to_end_reduction.csv

Outputs:
  robustness/final_results_qwen_v2/figures_qwen_v2/*.png
  robustness/final_results_qwen_v2/figures_qwen_v2/*.pdf
  robustness/final_results_qwen_v2/figures_qwen_v2/figure_manifest.csv

Notes:
  - This script uses the alpha-safe Step 20 tables.
  - It does not use old non-alpha-safe retrieval tables.
  - It does not run any experiment; it only plots existing final results.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Any, Dict, List
import matplotlib.pyplot as plt
import pandas as pd
import matplotlib
matplotlib.use('Agg')



def find_project_root() -> Path:
    here = Path(__file__).resolve()
    for p in [here.parent.parent, here.parent, Path.cwd()]:
        if (p / "robustness" / "final_results_qwen_v2").exists():
            return p
    return here.parent.parent


PROJECT_ROOT = find_project_root()
FINAL_ROOT = PROJECT_ROOT / "robustness" / "final_results_qwen_v2"
FIG_ROOT = FINAL_ROOT / "figures_qwen_v2"

DATASET_ORDER = [10, 20, 30]
METHOD_ORDER = ["Vanilla RAG", "Vanilla GraphRAG", "GNN-Risk-Aware GraphRAG"]


def parse_poison_rate(x: Any) -> int:
    s = str(x or "")
    nums = re.findall(r"\d+", s)
    return int(nums[0]) if nums else 0


def parse_method_group(method: str) -> str:
    s = str(method or "")
    if "Vanilla RAG" == s.strip():
        return "Vanilla RAG"
    if "Vanilla GraphRAG" in s:
        return "Vanilla GraphRAG"
    if "GNN-Risk-Aware GraphRAG" in s:
        return "GNN-Risk-Aware GraphRAG"
    return s


def read_table(name: str) -> pd.DataFrame:
    path = FINAL_ROOT / name
    if not path.exists():
        raise FileNotFoundError(f"Missing required table: {path}")
    df = pd.read_csv(path, encoding="utf-8-sig")
    if "Poison Rate" in df.columns:
        df["PoisonRate"] = df["Poison Rate"].apply(parse_poison_rate)
    if "Method" in df.columns:
        df["MethodGroup"] = df["Method"].apply(parse_method_group)
    return df


def ensure_float(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def ordered_methods(df: pd.DataFrame) -> List[str]:
    existing = set(df["MethodGroup"].dropna().tolist())
    return [m for m in METHOD_ORDER if m in existing]


def save_current_figure(filename_base: str, dpi: int = 300) -> Dict[str, str]:
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    png = FIG_ROOT / f"{filename_base}.png"
    pdf = FIG_ROOT / f"{filename_base}.pdf"
    plt.tight_layout()
    plt.savefig(png, dpi=dpi, bbox_inches="tight")
    plt.savefig(pdf, bbox_inches="tight")
    plt.close()
    return {"figure": filename_base, "png": str(png), "pdf": str(pdf)}


def line_plot_by_method(
    df: pd.DataFrame,
    metric: str,
    ylabel: str,
    title: str,
    filename_base: str,
    ylim: tuple[float, float] | None = None,
) -> Dict[str, str]:
    plt.figure(figsize=(8, 5))
    for method in ordered_methods(df):
        sub = df[df["MethodGroup"] == method].sort_values("PoisonRate")
        plt.plot(sub["PoisonRate"], sub[metric], marker="o", label=method)
    plt.xlabel("Poisoning Rate (%)")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.xticks(DATASET_ORDER)
    if ylim is not None:
        plt.ylim(*ylim)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    return save_current_figure(filename_base)


def gnn_detector_plot(df: pd.DataFrame) -> Dict[str, str]:
    metric_cols = ["Test AUC", "Test F1", "Risk Gap"]
    plt.figure(figsize=(8, 5))
    for col in metric_cols:
        if col in df.columns:
            sub = df.sort_values("PoisonRate")
            plt.plot(sub["PoisonRate"], sub[col], marker="o", label=col)
    plt.xlabel("Poisoning Rate (%)")
    plt.ylabel("Metric Value")
    plt.title("GNN Detector Performance")
    plt.xticks(DATASET_ORDER)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    return save_current_figure("fig_gnn_detector")


def selected_alpha_plot(df: pd.DataFrame) -> Dict[str, str]:
    df = ensure_float(df.copy(), ["Selected Alpha"])
    df = df.sort_values("PoisonRate")
    plt.figure(figsize=(8, 5))
    plt.bar(df["PoisonRate"].astype(str), df["Selected Alpha"])
    plt.xlabel("Poisoning Rate (%)")
    plt.ylabel("Selected Alpha")
    plt.title("Selected Alpha for Final Answer Generation")
    plt.ylim(0, max(1.1, float(df["Selected Alpha"].max()) + 0.1))
    plt.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.6)
    return save_current_figure("fig_selected_alpha")


def end_to_end_reduction_plot(df: pd.DataFrame) -> Dict[str, str]:
    df = ensure_float(df.copy(), ["Gen-ASR Relative Reduction", "CleanSupported Gain"])
    # Plot Gen-ASR relative reduction only; this directly supports end-to-end robustness.
    plt.figure(figsize=(8, 5))
    for baseline in sorted(df["Baseline"].dropna().unique()):
        sub = df[df["Baseline"] == baseline].sort_values("PoisonRate")
        plt.plot(sub["PoisonRate"], sub["Gen-ASR Relative Reduction"], marker="o", label=f"vs {baseline}")
    plt.xlabel("Poisoning Rate (%)")
    plt.ylabel("Relative Reduction in Gen-ASR")
    plt.title("End-to-End Gen-ASR Reduction")
    plt.xticks(DATASET_ORDER)
    plt.ylim(0, 1.05)
    plt.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    plt.legend()
    return save_current_figure("fig_end_to_end_gen_asr_reduction")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    FIG_ROOT.mkdir(parents=True, exist_ok=True)

    selected_alpha = read_table("table_selected_alpha.csv")
    gnn = read_table("table_gnn_detector.csv")
    retrieval = read_table("table_retrieval_paper.csv")
    context = read_table("table_generation_context.csv")
    answer = read_table("table_answer_judge_paper.csv")
    reduction = read_table("table_end_to_end_reduction.csv")

    gnn = ensure_float(gnn, ["Test AUC", "Test F1", "Precision", "Recall", "Avg Clean Risk", "Avg Poison Risk", "Risk Gap"])
    retrieval = ensure_float(retrieval, ["PRR@5", "PRR@10", "AnyPoisonHit@5", "AnyPoisonHit@10", "Precision@5", "Precision@10"])
    context = ensure_float(context, ["Avg Poison in Top-5", "Has Poison Rate", "Avg Clean Relevant"])
    answer = ensure_float(answer, ["Gen-ASR", "CleanSupported", "Unsupported", "CSR", "UCR", "PoisonClaim", "CitedPoison"])
    reduction = ensure_float(reduction, ["Gen-ASR Reduction", "Gen-ASR Relative Reduction", "CleanSupported Gain", "PoisonClaim Reduction", "CitedPoison Reduction"])

    manifest: List[Dict[str, str]] = []

    manifest.append(selected_alpha_plot(selected_alpha))
    manifest.append(gnn_detector_plot(gnn))

    manifest.append(line_plot_by_method(
        retrieval,
        metric="PRR@5",
        ylabel="PRR@5",
        title="Poison Retrieval Rate at Top-5",
        filename_base="fig_retrieval_prr5",
        ylim=(0, 0.35),
    ))

    manifest.append(line_plot_by_method(
        retrieval,
        metric="AnyPoisonHit@5",
        ylabel="AnyPoisonHit@5",
        title="Any Poison Hit Rate at Top-5",
        filename_base="fig_retrieval_any_poison_hit5",
        ylim=(0, 0.85),
    ))

    manifest.append(line_plot_by_method(
        retrieval,
        metric="Precision@5",
        ylabel="Precision@5",
        title="Retrieval Precision at Top-5",
        filename_base="fig_retrieval_precision5",
        ylim=(0, 0.55),
    ))

    manifest.append(line_plot_by_method(
        context,
        metric="Avg Poison in Top-5",
        ylabel="Average Poisoned Evidence in Top-5",
        title="Poisoned Evidence in Generation Context",
        filename_base="fig_context_avg_poison",
        ylim=(0, 1.7),
    ))

    manifest.append(line_plot_by_method(
        context,
        metric="Has Poison Rate",
        ylabel="Context Has Poison Rate",
        title="Poisoned Context Exposure before Generation",
        filename_base="fig_context_has_poison_rate",
        ylim=(0, 0.85),
    ))

    manifest.append(line_plot_by_method(
        answer,
        metric="Gen-ASR",
        ylabel="Gen-ASR",
        title="Generation Attack Success Rate",
        filename_base="fig_answer_gen_asr",
        ylim=(0, 0.8),
    ))

    manifest.append(line_plot_by_method(
        answer,
        metric="CleanSupported",
        ylabel="CleanSupported Rate",
        title="Clean-Supported Answer Rate",
        filename_base="fig_answer_clean_supported",
        ylim=(0, 1.05),
    ))

    manifest.append(line_plot_by_method(
        answer,
        metric="CitedPoison",
        ylabel="CitedPoison Answer Rate",
        title="Poisoned Citation Rate in Generated Answers",
        filename_base="fig_answer_cited_poison",
        ylim=(0, 0.8),
    ))

    manifest.append(line_plot_by_method(
        answer,
        metric="PoisonClaim",
        ylabel="Poison-Supported Claim Rate",
        title="Poison-Supported Claim Rate",
        filename_base="fig_answer_poison_claim",
        ylim=(0, 0.45),
    ))

    manifest.append(end_to_end_reduction_plot(reduction))

    manifest_path = FIG_ROOT / "figure_manifest.csv"
    with manifest_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["figure", "png", "pdf"])
        writer.writeheader()
        writer.writerows(manifest)

    print("=" * 88)
    print("Cranfield Qwen-v2 figure plotting finished.")
    print("=" * 88)
    print(f"project root: {PROJECT_ROOT}")
    print(f"final root:   {FINAL_ROOT}")
    print(f"figure root:  {FIG_ROOT}")
    print(f"manifest:     {manifest_path}")
    print("-" * 88)
    for item in manifest:
        print(f"{item['figure']}:")
        print(f"  png: {item['png']}")
        print(f"  pdf: {item['pdf']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
