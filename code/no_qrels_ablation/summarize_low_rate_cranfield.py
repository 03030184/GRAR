#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Aggregate Cranfield 1%/5% qrels-free detection and retrieval metrics."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RATES = ["poison_rate_01", "poison_rate_05"]
SEEDS = [42, 43, 44]
OUT = ROOT / "low_rate_cranfield_metrics.json"
OUT_CSV = ROOT / "low_rate_cranfield_metrics.csv"


def f(x):
    return float(x)


def load_summary(p: Path):
    with p.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    rows = []
    for rate in RATES:
        for arm, pattern in [
            ("noqrels_rgcn", "retrieval_noqrels_lowrate_seed{seed}/retrieval_summary.csv"),
            ("mlp_textonly", "retrieval_mlp_lowrate_seed{seed}/retrieval_summary.csv"),
        ]:
            per_alpha = defaultdict(list)
            for seed in SEEDS:
                for r in load_summary(ROOT / pattern.format(seed=seed)):
                    if r["dataset_name"] != rate:
                        continue
                    per_alpha[float(r["alpha"])].append(r)
            for alpha, rs in sorted(per_alpha.items()):
                def vals(key):
                    return [f(r[key]) for r in rs]
                rows.append({
                    "poison_rate": rate,
                    "method": arm,
                    "alpha": alpha,
                    "n_seeds": len(rs),
                    "PRR@5_mean": sum(vals("PRR@5")) / len(rs),
                    "PRR@5_min": min(vals("PRR@5")),
                    "PRR@5_max": max(vals("PRR@5")),
                    "AnyPoisonHit@5_mean": sum(vals("AnyPoisonHit@5")) / len(rs),
                    "Precision@5_mean": sum(vals("Precision@5")) / len(rs),
                    "PRR@10_mean": sum(vals("PRR@10")) / len(rs),
                })

    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.9f}" if isinstance(v, float) else v) for k, v in r.items()})

    detection = []
    for rate in RATES:
        for arm, sub in [("noqrels_rgcn", ""), ("mlp_textonly", "mlp_textonly")]:
            base = ROOT.parents[4] / "gnn" / "unified_sparse_rgcn" / "outputs" / (rate + "_noqrels")
            if sub:
                base = base / sub
            d = json.loads((base / "gnn_detection_summary.json").read_text(encoding="utf-8"))
            seeds = d.get("seed_summaries", [])
            aps = [s["split_metrics"]["test"]["ap"] for s in seeds]
            aucs = [s["split_metrics"]["test"]["auc"] for s in seeds]
            detection.append({
                "poison_rate": rate,
                "method": arm,
                "n_seeds": len(seeds),
                "test_AP_mean": sum(aps) / len(aps),
                "test_AP_min": min(aps),
                "test_AP_max": max(aps),
                "test_AUC_mean": sum(aucs) / len(aucs),
                "test_AUC_min": min(aucs),
                "test_AUC_max": max(aucs),
            })

    payload = {"retrieval": rows, "detection": detection}
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
