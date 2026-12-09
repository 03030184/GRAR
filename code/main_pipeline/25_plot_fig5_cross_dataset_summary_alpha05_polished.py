# -*- coding: utf-8 -*-
"""
Figure 5: Cross-dataset robustness summary under fixed alpha = 0.5

Outputs:
  - fig5_cross_dataset_summary_alpha05_polished.csv
  - fig5_cross_dataset_summary_alpha05_polished.png
  - fig5_cross_dataset_summary_alpha05_polished.pdf
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# =============================================================================
# 1. Output directory
# =============================================================================
OUT_DIR = Path(r"E:\GraphRAG_Cranfield_Qwen_v2\robustness\paper_figures_qwen_v2")
OUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. Data
#    These values correspond to the cross-dataset summary under selected alpha per dataset
# =============================================================================
datasets = ["Cranfield\nQwen-v2", "MS MARCO-5K"]
methods = [
    "Vanilla RAG",
    "Vanilla GraphRAG",
    "GNN-Risk-Aware GraphRAG (selected alpha)"
]

data = {
    "Gen-ASR": {
        "Vanilla RAG": [42.22, 36.78],
        "Vanilla GraphRAG": [51.41, 36.89],
        "GNN-Risk-Aware GraphRAG (selected alpha)": [0.00, 0.56],
    },
    "CleanSupported": {
        "Vanilla RAG": [56.89, 62.44],
        "Vanilla GraphRAG": [49.93, 62.33],
        "GNN-Risk-Aware GraphRAG (selected alpha)": [98.07, 98.56],
    },
    "CitedPoison": {
        "Vanilla RAG": [42.22, 54.22],
        "Vanilla GraphRAG": [51.41, 56.22],
        "GNN-Risk-Aware GraphRAG (selected alpha)": [0.00, 0.44],
    },
    "PoisonClaim": {
        "Vanilla RAG": [24.72, 18.84],
        "Vanilla GraphRAG": [25.98, 19.36],
        "GNN-Risk-Aware GraphRAG (selected alpha)": [0.00, 0.28],
    },
}


# =============================================================================
# 3. Save CSV
# =============================================================================
rows = []
for metric, values_by_method in data.items():
    for method, vals in values_by_method.items():
        for dataset, val in zip(datasets, vals):
            rows.append({
                "dataset": dataset.replace("\n", " "),
                "method": method,
                "metric": metric,
                "value_percent": val
            })

df = pd.DataFrame(rows)
csv_path = OUT_DIR / "fig5_cross_dataset_summary_alpha05_polished.csv"
df.to_csv(csv_path, index=False, encoding="utf-8-sig")


# =============================================================================
# 4. Plot
# =============================================================================
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))
axes = axes.flatten()

x = np.arange(len(datasets))
bar_width = 0.22

panel_specs = [
    ("Gen-ASR", "(a) Gen-ASR", (0, 60), "Average rate (%)"),
    ("CleanSupported", "(b) CleanSupported", (0, 110), "Average rate (%)"),
    ("CitedPoison", "(c) CitedPoison", (0, 60), "Average rate (%)"),
    ("PoisonClaim", "(d) PoisonClaim", (0, 28), "Average rate (%)"),
]

for ax, (metric, title, ylim, ylabel) in zip(axes, panel_specs):
    vals0 = np.array(data[metric][methods[0]], dtype=float)
    vals1 = np.array(data[metric][methods[1]], dtype=float)
    vals2 = np.array(data[metric][methods[2]], dtype=float)

    bars0 = ax.bar(x - bar_width, vals0, bar_width, label=methods[0])
    bars1 = ax.bar(x,            vals1, bar_width, label=methods[1])
    bars2 = ax.bar(x + bar_width, vals2, bar_width, label=methods[2])

    y_range = ylim[1] - ylim[0]

    for bars in [bars0, bars1, bars2]:
        for bar in bars:
            value = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.015 * y_range,
                f"{value:.2f}%",
                ha="center",
                va="bottom",
                fontsize=9
            )

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=11)
    ax.set_xlabel("Dataset", fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
    ax.set_axisbelow(True)

fig.suptitle(
    "Cross-dataset robustness summary under selected alpha per dataset",
    fontsize=16,
    fontweight="bold",
    y=0.98
)

fig.text(
    0.5,
    0.948,
    "Average answer-level robustness metrics across poisoning settings",
    ha="center",
    fontsize=11
)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center",
    ncol=3,
    frameon=False,
    fontsize=10.5,
    bbox_to_anchor=(0.5, 0.93)
)

plt.tight_layout(rect=[0, 0, 1, 0.89])

png_path = OUT_DIR / "fig5_cross_dataset_summary_alpha05_polished.png"
pdf_path = OUT_DIR / "fig5_cross_dataset_summary_alpha05_polished.pdf"

fig.savefig(png_path, dpi=300, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
plt.close(fig)

print("=" * 80)
print("[OK] Figure 5 generated.")
print(f"CSV: {csv_path}")
print(f"PNG: {png_path}")
print(f"PDF: {pdf_path}")
print("=" * 80)
print(df)

