#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarize no-qrels leave-one-poison-type-out (LOTO) detection results."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
RATES = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
TYPES = ["conflicting", "hallucinated", "distractor"]


def read_metrics(path: Path):
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    aps = [s["split_metrics"]["test"]["ap"] for s in d["seed_summaries"]]
    aucs = [s["split_metrics"]["test"]["auc"] for s in d["seed_summaries"]]
    return {
        "ap_mean": float(np.mean(aps)),
        "ap_min": float(np.min(aps)),
        "ap_max": float(np.max(aps)),
        "auc_mean": float(np.mean(aucs)),
        "seeds": len(aps),
    }


def main() -> int:
    rows = []
    for rate in RATES:
        for t in TYPES:
            rgcn = read_metrics(ROOT / "outputs" / f"{rate}_noqrels_loto_{t}" / "gnn_detection_summary.json")
            mlp = read_metrics(ROOT / "outputs" / f"{rate}_noqrels" / f"mlp_textonly_loto_{t}" / "gnn_detection_summary.json")
            if rgcn is None and mlp is None:
                continue
            row = {"poison_rate": rate, "heldout_type": t}
            for name, m in (("rgcn", rgcn), ("mlp", mlp)):
                row[f"{name}_ap_mean"] = "" if m is None else f"{m['ap_mean']:.6f}"
                row[f"{name}_ap_min"] = "" if m is None else f"{m['ap_min']:.6f}"
                row[f"{name}_ap_max"] = "" if m is None else f"{m['ap_max']:.6f}"
            if rgcn and mlp:
                row["rgcn_minus_mlp_ap"] = f"{rgcn['ap_mean'] - mlp['ap_mean']:+.6f}"
            else:
                row["rgcn_minus_mlp_ap"] = ""
            rows.append(row)
    out = ROOT / "no_qrels_loto_metrics.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("wrote:", out)
    for r in rows:
        print(f"{r['poison_rate']:14s} {r['heldout_type']:12s} "
              f"R-GCN {r['rgcn_ap_mean']} MLP {r['mlp_ap_mean']} diff {r['rgcn_minus_mlp_ap']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
