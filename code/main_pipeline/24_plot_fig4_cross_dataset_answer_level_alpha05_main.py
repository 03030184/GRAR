# -*- coding: utf-8 -*-
"""
Figure 4: Cross-dataset answer-level robustness under fixed alpha = 0.5

Why this version?
-----------------
The previous script accidentally used oracle rows from MS MARCO-5K Vanilla RAG summary
because answer_judge_qwen_v2/answer_judge_summary.csv contains both:
  - label_oracle_risk_aware
  - vanilla

This corrected script explicitly:
  1) uses only method == vanilla for MS MARCO-5K Vanilla RAG;
  2) uses only method == vanilla_graphrag for MS MARCO-5K Vanilla GraphRAG;
  3) uses only alpha == 0.5 for MS MARCO-5K real GNN;
  4) uses Cranfield Vanilla RAG / Vanilla GraphRAG from selected-alpha paper table;
  5) uses Cranfield GNN alpha=0.5 from answer_judge_qwen_v2_alpha05 summary.

Outputs
-------
E:\GraphRAG_Cranfield_Qwen_v2\robustness\paper_figures_qwen_v2\fig4_cross_dataset_answer_level_alpha05_main.csv
E:\GraphRAG_Cranfield_Qwen_v2\robustness\paper_figures_qwen_v2\fig4_cross_dataset_answer_level_alpha05_main.png
E:\GraphRAG_Cranfield_Qwen_v2\robustness\paper_figures_qwen_v2\fig4_cross_dataset_answer_level_alpha05_main.pdf
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# 1. Paths
# =============================================================================

CRANFIELD_MAIN_TABLE = Path(
    r"E:\GraphRAG_Cranfield_Qwen_v2\robustness\final_results_qwen_v2\table_answer_judge_paper.csv"
)

CRANFIELD_GNN_ALPHA05_SUMMARY = Path(
    r"E:\GraphRAG_Cranfield_Qwen_v2\robustness\answer_judge_qwen_v2_alpha05\answer_judge_summary.csv"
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


# =============================================================================
# 2. Helper functions
# =============================================================================

def canonical(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(s).strip().lower())


def find_col(df: pd.DataFrame, aliases):
    cmap = {canonical(c): c for c in df.columns}
    for a in aliases:
        key = canonical(a)
        if key in cmap:
            return cmap[key]
    raise KeyError(f"Cannot find columns {aliases}. Available columns: {list(df.columns)}")


def maybe_to_percent(x):
    if pd.isna(x):
        return np.nan
    x = float(x)
    return x * 100.0 if abs(x) <= 1.5 else x


def normalize_rate(v):
    s = str(v).strip().lower()
    if "poison_rate_10" in s or re.search(r"(^|[^0-9])10([^0-9]|$)", s):
        return "10%"
    if "poison_rate_20" in s or re.search(r"(^|[^0-9])20([^0-9]|$)", s):
        return "20%"
    if "poison_rate_30" in s or re.search(r"(^|[^0-9])30([^0-9]|$)", s):
        return "30%"
    return str(v)


def normalize_method(v):
    s = str(v).strip().lower()
    if "oracle" in s:
        return "Oracle"
    if "vanilla_graphrag" in s or ("vanilla" in s and "graph" in s):
        return "Vanilla GraphRAG"
    if s == "vanilla" or ("vanilla" in s and "graph" not in s):
        return "Vanilla RAG"
    if "real_gnn" in s or "risk_aware" in s or "risk-aware" in s or "gnn" in s:
        return "GNN-Risk-Aware GraphRAG"
    return str(v)


def alpha_numeric(v):
    try:
        return float(v)
    except Exception:
        return np.nan


def get_common_columns(df: pd.DataFrame):
    rate_col = find_col(df, [
        "poison_rate", "dataset_name", "dataset", "Dataset", "PoisonRate", "poisoning_rate"
    ])
    method_col = find_col(df, ["method", "Method"])
    gen_col = find_col(df, ["Gen-ASR", "GenASR", "gen_asr", "genasr"])
    clean_col = find_col(df, [
        "CleanSupported", "CleanSupportedRate", "clean_supported", "clean_supported_rate"
    ])

    alpha_col = None
    for c in df.columns:
        if canonical(c) == "alpha":
            alpha_col = c
            break

    return rate_col, method_col, gen_col, clean_col, alpha_col


def read_summary_like(path: Path, dataset_label: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)
    rate_col, method_col, gen_col, clean_col, alpha_col = get_common_columns(df)

    out = pd.DataFrame({
        "Dataset": dataset_label,
        "PoisonRate": df[rate_col].apply(normalize_rate),
        "RawMethod": df[method_col].astype(str),
        "Method": df[method_col].apply(normalize_method),
        "Alpha": df[alpha_col].apply(alpha_numeric) if alpha_col is not None else np.nan,
        "Gen-ASR": df[gen_col].apply(maybe_to_percent),
        "CleanSupported": df[clean_col].apply(maybe_to_percent),
    })

    out = out[out["PoisonRate"].isin(["10%", "20%", "30%"])].copy()
    return out


def select_method(df: pd.DataFrame, method: str, alpha=None, raw_method_regex=None) -> pd.DataFrame:
    sub = df.copy()

    if raw_method_regex is not None:
        sub = sub[sub["RawMethod"].str.lower().str.contains(raw_method_regex, regex=True, na=False)].copy()
    else:
        sub = sub[sub["Method"] == method].copy()

    if alpha is not None:
        sub = sub[np.isclose(sub["Alpha"].astype(float), float(alpha), equal_nan=False)].copy()

    if sub.empty:
        raise ValueError(
            f"No rows found for method={method}, alpha={alpha}, raw_method_regex={raw_method_regex}\n"
            f"Available rows:\n{df[['Dataset','PoisonRate','RawMethod','Method','Alpha','Gen-ASR','CleanSupported']].to_string(index=False)}"
        )

    # Keep one row for each poisoning rate.
    selected = []
    for rate in ["10%", "20%", "30%"]:
        g = sub[sub["PoisonRate"] == rate].copy()
        if g.empty:
            raise ValueError(
                f"Missing rate {rate} for method={method}, alpha={alpha}, raw_method_regex={raw_method_regex}\n"
                f"Available:\n{sub[['Dataset','PoisonRate','RawMethod','Method','Alpha','Gen-ASR','CleanSupported']].to_string(index=False)}"
            )
        selected.append(g.iloc[0])

    return pd.DataFrame(selected)


# =============================================================================
# 3. Build plot dataframe
# =============================================================================

def build_plot_df() -> pd.DataFrame:
    rows = []

    # -------------------------------------------------------------------------
    # Cranfield
    # -------------------------------------------------------------------------
    cran_main = read_summary_like(CRANFIELD_MAIN_TABLE, "Cranfield Qwen-v2")

    # Baselines from the main selected-alpha paper table.
    cran_vanilla = select_method(cran_main, "Vanilla RAG")
    cran_vgr = select_method(cran_main, "Vanilla GraphRAG")

    # GNN fixed alpha=0.5 from alpha05 summary.
    cran_alpha05 = read_summary_like(CRANFIELD_GNN_ALPHA05_SUMMARY, "Cranfield Qwen-v2")
    # alpha05 file usually only contains GNN rows; use alpha=0.5 when present.
    try:
        cran_gnn = select_method(cran_alpha05, "GNN-Risk-Aware GraphRAG", alpha=0.5)
    except Exception:
        cran_gnn = select_method(cran_alpha05, "GNN-Risk-Aware GraphRAG")

    rows.extend([cran_vanilla, cran_vgr, cran_gnn])

    # -------------------------------------------------------------------------
    # MS MARCO-5K
    # -------------------------------------------------------------------------
    ms_vanilla_all = read_summary_like(MS_VANILLA_RAG_SUMMARY, "MS MARCO-5K")
    # Critical: exclude oracle rows and keep only raw method == vanilla.
    ms_vanilla = select_method(ms_vanilla_all, "Vanilla RAG", raw_method_regex=r"^vanilla$")

    ms_vgr_all = read_summary_like(MS_VANILLA_GRAPHRAG_SUMMARY, "MS MARCO-5K")
    ms_vgr = select_method(ms_vgr_all, "Vanilla GraphRAG", raw_method_regex=r"vanilla_graphrag")

    ms_gnn_all = read_summary_like(MS_REAL_GNN_SUMMARY, "MS MARCO-5K")
    ms_gnn = select_method(ms_gnn_all, "GNN-Risk-Aware GraphRAG", alpha=0.5)

    rows.extend([ms_vanilla, ms_vgr, ms_gnn])

    plot_df = pd.concat(rows, ignore_index=True)

    # Standard ordering
    dataset_order = ["Cranfield Qwen-v2", "MS MARCO-5K"]
    rate_order = ["10%", "20%", "30%"]
    method_order = ["Vanilla RAG", "Vanilla GraphRAG", "GNN-Risk-Aware GraphRAG"]

    plot_df["Dataset"] = pd.Categorical(plot_df["Dataset"], dataset_order, ordered=True)
    plot_df["PoisonRate"] = pd.Categorical(plot_df["PoisonRate"], rate_order, ordered=True)
    plot_df["Method"] = pd.Categorical(plot_df["Method"], method_order, ordered=True)

    plot_df = plot_df.sort_values(["Dataset", "PoisonRate", "Method"]).reset_index(drop=True)
    return plot_df


# =============================================================================
# 4. Draw figure
# =============================================================================

def draw_figure(plot_df: pd.DataFrame):
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.unicode_minus"] = False

    methods = ["Vanilla RAG", "Vanilla GraphRAG", "GNN-Risk-Aware GraphRAG"]
    rates = ["10%", "20%", "30%"]

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 9.0))
    axes = axes.flatten()

    panels = [
        ("Cranfield Qwen-v2", "Gen-ASR", "(a) Cranfield: Gen-ASR", (0, 80)),
        ("Cranfield Qwen-v2", "CleanSupported", "(b) Cranfield: CleanSupported", (0, 110)),
        ("MS MARCO-5K", "Gen-ASR", "(c) MS MARCO-5K: Gen-ASR", (0, 80)),
        ("MS MARCO-5K", "CleanSupported", "(d) MS MARCO-5K: CleanSupported", (0, 110)),
    ]

    x = np.arange(len(rates))
    width = 0.22

    for ax, (dataset, metric, title, ylim) in zip(axes, panels):
        sub = plot_df[plot_df["Dataset"] == dataset].copy()
        y_range = ylim[1] - ylim[0]

        for i, method in enumerate(methods):
            vals = []
            for rate in rates:
                row = sub[(sub["PoisonRate"] == rate) & (sub["Method"] == method)]
                vals.append(float(row.iloc[0][metric]) if len(row) else np.nan)

            vals = np.array(vals, dtype=float)
            bars = ax.bar(x + (i - 1) * width, vals, width, label=method)

            for bar, val in zip(bars, vals):
                if np.isnan(val):
                    continue
                # Keep small nonzero values visible. Hide exactly zero labels only.
                if abs(val) < 1e-12:
                    continue

                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 0.015 * y_range,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.8,
                    rotation=90,
                )

        ax.set_title(title, fontsize=13.5, fontweight="bold", pad=8)
        ax.set_xticks(x)
        ax.set_xticklabels(rates, fontsize=11)
        ax.set_xlabel("Poisoning rate", fontsize=11)
        ax.set_ylabel("Rate (%)", fontsize=11)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
        ax.set_axisbelow(True)

    fig.suptitle(
        "Cross-dataset answer-level robustness under fixed α=0.5",
        fontsize=17,
        fontweight="bold",
        y=0.985
    )
    fig.text(
        0.5,
        0.952,
        "Core metrics for Section 4.4: Gen-ASR and CleanSupported",
        ha="center",
        fontsize=11.5
    )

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

    out_csv = OUT_DIR / "fig4_cross_dataset_answer_level_alpha05_main.csv"
    out_png = OUT_DIR / "fig4_cross_dataset_answer_level_alpha05_main.png"
    out_pdf = OUT_DIR / "fig4_cross_dataset_answer_level_alpha05_main.pdf"

    plot_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print("=" * 90)
    print("[OK] Figure 4 generated.")
    print(f"CSV: {out_csv}")
    print(f"PNG: {out_png}")
    print(f"PDF: {out_pdf}")
    print("=" * 90)
    print("Rows used for plotting:")
    print(plot_df.to_string(index=False))


def main():
    plot_df = build_plot_df()
    draw_figure(plot_df)


if __name__ == "__main__":
    main()
