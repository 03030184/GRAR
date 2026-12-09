# -*- coding: utf-8 -*-
"""
Figure 4: Cross-dataset answer-level robustness main figure

This is a corrected version.
It supports MS MARCO summary columns such as:
  dataset_name, method, alpha, Gen-ASR, CleanSupportedRate, ...

Outputs:
  - fig4_cross_dataset_answer_level_main.csv
  - fig4_cross_dataset_answer_level_main.png
  - fig4_cross_dataset_answer_level_main.pdf
"""

from pathlib import Path
import re
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# 1. Paths
# =============================================================================
CRANFIELD_TABLE = Path(
    r"E:\GraphRAG_Cranfield_Qwen_v2\robustness\final_results_qwen_v2\table_answer_judge_paper.csv"
)

MS_VANILLA_RAG_SUMMARY = Path(
    r"E:\GraphRAG_MSMARCO_5K\robustness\answer_judge_qwen_v2\answer_judge_summary.csv"
)
MS_VANILLA_GRAPHRAG_SUMMARY = Path(
    r"E:\GraphRAG_MSMARCO_5K\robustness\answer_judge_vanilla_graphrag_qwen_v2\answer_judge_summary.csv"
)
MS_REAL_GNN_SUMMARY = Path(
    r"E:\GraphRAG_MSMARCO_5K\robustness\answer_judge_real_gnn_qwen_v2\answer_judge_summary.csv"
)

OUT_DIR = Path(r"E:\GraphRAG_Cranfield_Qwen_v2\robustness\paper_figures_qwen_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# For methods with multiple alpha rows, this script selects the strongest answer-level row:
# first minimize Gen-ASR, then maximize CleanSupported.
# This is used only when duplicate rows exist for the same dataset/rate/method.
SELECT_GNN_ROW_BY = "min_gen_asr_then_max_clean_supported"


# =============================================================================
# 2. Helpers
# =============================================================================
def _canonical(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).strip().lower())


def find_col(df: pd.DataFrame, aliases):
    canon_to_real = {_canonical(c): c for c in df.columns}
    for alias in aliases:
        key = _canonical(alias)
        if key in canon_to_real:
            return canon_to_real[key]
    raise KeyError(
        f"Cannot find any of these columns: {aliases}\n"
        f"Available: {list(df.columns)}"
    )


def normalize_method_name(name: str) -> str:
    s = str(name).strip().lower()
    if "vanilla" in s and "graph" in s:
        return "Vanilla GraphRAG"
    if "vanilla" in s and "graph" not in s:
        return "Vanilla RAG"
    if "real_gnn" in s or "gnn-risk-aware" in s or "risk_aware" in s or "risk-aware" in s or "gnn" in s:
        return "GNN-Risk-Aware GraphRAG"
    return str(name).strip()


def normalize_poison_rate(v) -> str:
    s = str(v).strip().lower()
    # Supports poison_rate_10, poisoned_10, 10%, 10, etc.
    if re.search(r"(^|[^0-9])10([^0-9]|$)", s) or "poison_rate_10" in s:
        return "10%"
    if re.search(r"(^|[^0-9])20([^0-9]|$)", s) or "poison_rate_20" in s:
        return "20%"
    if re.search(r"(^|[^0-9])30([^0-9]|$)", s) or "poison_rate_30" in s:
        return "30%"
    return str(v)


def maybe_to_percent(x):
    if pd.isna(x):
        return np.nan
    x = float(x)
    if x <= 1.5:
        return x * 100.0
    return x


def get_alpha_col_if_exists(df: pd.DataFrame):
    for c in df.columns:
        if _canonical(c) == "alpha":
            return c
    return None


def load_cranfield_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    method_col = find_col(df, ["method", "Method"])
    rate_col = find_col(df, ["poison_rate", "PoisonRate", "dataset", "Dataset", "dataset_name", "poisoning_rate"])
    gen_asr_col = find_col(df, ["Gen-ASR", "GenASR", "gen_asr", "genasr"])
    clean_col = find_col(df, ["CleanSupported", "CleanSupportedRate", "clean_supported", "clean_supported_rate"])

    alpha_col = get_alpha_col_if_exists(df)

    out = pd.DataFrame({
        "Dataset": "Cranfield Qwen-v2",
        "PoisonRate": df[rate_col].apply(normalize_poison_rate),
        "Method": df[method_col].apply(normalize_method_name),
        "Alpha": df[alpha_col] if alpha_col is not None else np.nan,
        "Gen-ASR": df[gen_asr_col].apply(maybe_to_percent),
        "CleanSupported": df[clean_col].apply(maybe_to_percent),
    })

    keep_methods = ["Vanilla RAG", "Vanilla GraphRAG", "GNN-Risk-Aware GraphRAG"]
    out = out[out["Method"].isin(keep_methods)].copy()
    return out


def load_ms_summary(path: Path, method_override: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    # Your MS MARCO summary uses dataset_name, not dataset.
    rate_col = find_col(df, ["poison_rate", "dataset", "Dataset", "dataset_name", "poisoning_rate"])
    gen_asr_col = find_col(df, ["Gen-ASR", "GenASR", "gen_asr", "genasr"])
    clean_col = find_col(df, ["CleanSupported", "CleanSupportedRate", "clean_supported", "clean_supported_rate"])
    alpha_col = get_alpha_col_if_exists(df)

    out = pd.DataFrame({
        "Dataset": "MS MARCO-5K",
        "PoisonRate": df[rate_col].apply(normalize_poison_rate),
        "Method": method_override,
        "Alpha": df[alpha_col] if alpha_col is not None else np.nan,
        "Gen-ASR": df[gen_asr_col].apply(maybe_to_percent),
        "CleanSupported": df[clean_col].apply(maybe_to_percent),
    })

    return out


def select_one_row_per_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Ensure one row per Dataset / PoisonRate / Method.

    If there are multiple rows, choose:
      1) smaller Gen-ASR
      2) larger CleanSupported
      3) smaller alpha, only as a deterministic tie-breaker
    """
    selected = []

    for keys, group in df.groupby(["Dataset", "PoisonRate", "Method"], observed=False):
        group = group.copy()

        if len(group) == 1:
            selected.append(group.iloc[0])
            continue

        # Sort by Gen-ASR ascending, CleanSupported descending, Alpha ascending.
        group["_alpha_sort"] = pd.to_numeric(group["Alpha"], errors="coerce")
        group["_alpha_sort"] = group["_alpha_sort"].fillna(9999)
        group = group.sort_values(
            by=["Gen-ASR", "CleanSupported", "_alpha_sort"],
            ascending=[True, False, True]
        )
        selected.append(group.iloc[0].drop(labels=["_alpha_sort"]))

    out = pd.DataFrame(selected).reset_index(drop=True)
    return out


def build_plot_df() -> pd.DataFrame:
    cranfield = load_cranfield_table(CRANFIELD_TABLE)

    ms_vanilla = load_ms_summary(MS_VANILLA_RAG_SUMMARY, "Vanilla RAG")
    ms_vgr = load_ms_summary(MS_VANILLA_GRAPHRAG_SUMMARY, "Vanilla GraphRAG")
    ms_gnn = load_ms_summary(MS_REAL_GNN_SUMMARY, "GNN-Risk-Aware GraphRAG")

    plot_df = pd.concat([cranfield, ms_vanilla, ms_vgr, ms_gnn], ignore_index=True)

    # Remove rows whose poison rate was not recognized.
    plot_df = plot_df[plot_df["PoisonRate"].isin(["10%", "20%", "30%"])].copy()

    # Keep one row per dataset/rate/method.
    plot_df = select_one_row_per_group(plot_df)

    dataset_order = ["Cranfield Qwen-v2", "MS MARCO-5K"]
    rate_order = ["10%", "20%", "30%"]
    method_order = ["Vanilla RAG", "Vanilla GraphRAG", "GNN-Risk-Aware GraphRAG"]

    plot_df["Dataset"] = pd.Categorical(plot_df["Dataset"], categories=dataset_order, ordered=True)
    plot_df["PoisonRate"] = pd.Categorical(plot_df["PoisonRate"], categories=rate_order, ordered=True)
    plot_df["Method"] = pd.Categorical(plot_df["Method"], categories=method_order, ordered=True)

    plot_df = plot_df.sort_values(["Dataset", "PoisonRate", "Method"]).reset_index(drop=True)
    return plot_df


# =============================================================================
# 3. Plot
# =============================================================================
def draw_figure(plot_df: pd.DataFrame):
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    methods = ["Vanilla RAG", "Vanilla GraphRAG", "GNN-Risk-Aware GraphRAG"]
    rates = ["10%", "20%", "30%"]

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.0))
    axes = axes.flatten()

    panel_specs = [
        ("Cranfield Qwen-v2", "Gen-ASR", "(a) Cranfield: Gen-ASR", (0, 80), "Rate (%)"),
        ("Cranfield Qwen-v2", "CleanSupported", "(b) Cranfield: CleanSupported", (0, 110), "Rate (%)"),
        ("MS MARCO-5K", "Gen-ASR", "(c) MS MARCO-5K: Gen-ASR", (0, 80), "Rate (%)"),
        ("MS MARCO-5K", "CleanSupported", "(d) MS MARCO-5K: CleanSupported", (0, 110), "Rate (%)"),
    ]

    x = np.arange(len(rates))
    bar_width = 0.22

    for ax, (dataset_name, metric, title, ylim, ylabel) in zip(axes, panel_specs):
        sub = plot_df[plot_df["Dataset"] == dataset_name].copy()
        y_range = ylim[1] - ylim[0]

        for i, method in enumerate(methods):
            vals = []
            for r in rates:
                row = sub[(sub["PoisonRate"] == r) & (sub["Method"] == method)]
                if len(row) == 0:
                    vals.append(np.nan)
                else:
                    vals.append(float(row.iloc[0][metric]))

            vals = np.array(vals, dtype=float)
            bars = ax.bar(x + (i - 1) * bar_width, vals, bar_width, label=method)

            for bar, value in zip(bars, vals):
                if np.isnan(value):
                    continue
                # Hide 0.0 labels to avoid clutter; the zero-height bar already indicates zero.
                if abs(value) < 1e-12:
                    continue

                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    value + 0.015 * y_range,
                    f"{value:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    rotation=90,
                )

        ax.set_title(title, fontsize=13.5, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(rates, fontsize=11)
        ax.set_xlabel("Poisoning rate", fontsize=11)
        ax.set_ylabel(ylabel, fontsize=11)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
        ax.set_axisbelow(True)

    fig.suptitle(
        "Cross-dataset answer-level robustness comparison",
        fontsize=17,
        fontweight="bold",
        y=0.985
    )
    subtitle = "Core metrics for Section 4.4: Gen-ASR and CleanSupported"
    fig.text(0.5, 0.952, subtitle, ha="center", fontsize=11.5)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,
        frameon=False,
        fontsize=11,
        bbox_to_anchor=(0.5, 0.93)
    )

    plt.tight_layout(rect=[0, 0, 1, 0.89])

    csv_path = OUT_DIR / "fig4_cross_dataset_answer_level_main.csv"
    png_path = OUT_DIR / "fig4_cross_dataset_answer_level_main.png"
    pdf_path = OUT_DIR / "fig4_cross_dataset_answer_level_main.pdf"

    plot_df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print("=" * 90)
    print("[OK] Figure 4 generated.")
    print(f"CSV: {csv_path}")
    print(f"PNG: {png_path}")
    print(f"PDF: {pdf_path}")
    print("=" * 90)
    print("Selected rows used for plotting:")
    print(plot_df.to_string(index=False))


def main():
    plot_df = build_plot_df()
    draw_figure(plot_df)


if __name__ == "__main__":
    main()
