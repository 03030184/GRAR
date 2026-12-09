# -*- coding: utf-8 -*-
"""
Figure 4: Answer-level robustness on Cranfield Qwen-v2 (selected alpha)

Outputs:
  - fig4_answer_level_selected_alpha.csv
  - fig4_answer_level_selected_alpha.png
  - fig4_answer_level_selected_alpha.pdf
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
# 2. Selected-alpha answer-level results
#    10% -> alpha=1.0
#    20% -> alpha=0.5
#    30% -> alpha=1.0
# =============================================================================
rates = ["10%", "20%", "30%"]
methods = ["Vanilla RAG", "Vanilla GraphRAG", "GNN-Risk-Aware GraphRAG"]

data = {
    "Gen-ASR": {
        "Vanilla RAG": [23.56, 43.56, 60.44],
        "Vanilla GraphRAG": [27.11, 55.11, 73.33],
        "GNN-Risk-Aware GraphRAG": [0.00, 0.00, 0.00],
    },
    "CleanSupported": {
        "Vanilla RAG": [76.00, 56.44, 41.33],
        "Vanilla GraphRAG": [73.33, 45.33, 30.22],
        "GNN-Risk-Aware GraphRAG": [96.89, 95.56, 96.00],
    },
    "CitedPoison": {
        "Vanilla RAG": [23.11, 43.56, 60.00],
        "Vanilla GraphRAG": [27.11, 55.11, 73.33],
        "GNN-Risk-Aware GraphRAG": [0.00, 0.00, 0.00],
    },
    "PoisonClaim": {
        "Vanilla RAG": [13.82, 25.18, 35.64],
        "Vanilla GraphRAG": [11.91, 27.17, 37.24],
        "GNN-Risk-Aware GraphRAG": [0.00, 0.00, 0.00],
    },
}

# =============================================================================
# 3. Save CSV
# =============================================================================
rows = []
for metric, values_by_method in data.items():
    for method, vals in values_by_method.items():
        for rate, val in zip(rates, vals):
            rows.append({
                "metric": metric,
                "method": method,
                "poison_rate": rate,
                "value_percent": val
            })

df = pd.DataFrame(rows)
csv_path = OUT_DIR / "fig4_answer_level_selected_alpha.csv"
df.to_csv(csv_path, index=False, encoding="utf-8-sig")

# =============================================================================
# 4. Plot
# =============================================================================
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(2, 2, figsize=(15.5, 9.5))
axes = axes.flatten()

bar_width = 0.22
x = np.arange(len(rates))

titles = [
    "(a) Gen-ASR",
    "(b) CleanSupported",
    "(c) CitedPoison",
    "(d) PoisonClaim",
]

ylims = {
    "Gen-ASR": (0, 80),
    "CleanSupported": (0, 110),
    "CitedPoison": (0, 80),
    "PoisonClaim": (0, 45),
}

for ax, metric, title in zip(axes, data.keys(), titles):
    vals0 = np.array(data[metric][methods[0]], dtype=float)
    vals1 = np.array(data[metric][methods[1]], dtype=float)
    vals2 = np.array(data[metric][methods[2]], dtype=float)

    bars0 = ax.bar(x - bar_width, vals0, bar_width, label=methods[0])
    bars1 = ax.bar(x,            vals1, bar_width, label=methods[1])
    bars2 = ax.bar(x + bar_width, vals2, bar_width, label=methods[2])

    ymin, ymax = ylims[metric]
    y_range = ymax - ymin

    # Add value labels
    for bars in [bars0, bars1, bars2]:
        for bar in bars:
            value = bar.get_height()

            # 对于 0 值，保留一个很小的标签，避免完全看不出来
            if value == 0:
                y = 0.015 * y_range
                label = "0.0%"
            else:
                y = value + 0.015 * y_range
                label = f"{value:.1f}%"

            ax.text(
                bar.get_x() + bar.get_width() / 2,
                y,
                label,
                ha="center",
                va="bottom",
                fontsize=9,
                rotation=90
            )

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(rates, fontsize=11)
    ax.set_xlabel("Poisoning rate", fontsize=11)
    ax.set_ylabel("Rate (%)", fontsize=11)
    ax.set_ylim(ymin, ymax)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.4)
    ax.set_axisbelow(True)

# Shared title + legend
fig.suptitle(
    "Answer-level robustness on Cranfield Qwen-v2 (selected α)",
    fontsize=16,
    fontweight="bold",
    y=0.98
)

subtitle = "Selected α settings: 10% → 1.0, 20% → 0.5, 30% → 1.0"
fig.text(0.5, 0.945, subtitle, ha="center", fontsize=11)

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(
    handles, labels,
    loc="upper center",
    ncol=3,
    frameon=False,
    fontsize=11,
    bbox_to_anchor=(0.5, 0.92)
)

plt.tight_layout(rect=[0, 0, 1, 0.88])

png_path = OUT_DIR / "fig4_answer_level_selected_alpha.png"
pdf_path = OUT_DIR / "fig4_answer_level_selected_alpha.pdf"

fig.savefig(png_path, dpi=300, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")
plt.close(fig)

print("=" * 80)
print("[OK] Figure 4 generated.")
print(f"CSV: {csv_path}")
print(f"PNG: {png_path}")
print(f"PDF: {pdf_path}")
print("=" * 80)
print(df)