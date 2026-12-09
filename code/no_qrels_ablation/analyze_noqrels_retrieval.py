#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Query-level analysis of no-qrels vs original vs text-only retrieval.

Reads the three retrieval_details_top50.csv files produced by
robustness/run_unified_sparse_rgcn_retrieval.py and writes:
  - no_qrels_retrieval_metrics.csv        (rate x alpha x method aggregates)
  - no_qrels_paired_bootstrap.json        (query-level paired contrasts)
  - no_qrels_paper_table.csv              (paper-ready rows)
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ARMS = {
    "original_rgcn": "retrieval_original",
    "noqrels_rgcn": "retrieval_noqrels",
    "mlp_textonly": "retrieval_mlp",
}
RATES = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
ALPHAS = [0.0, 0.2, 0.5, 1.0]
SEED = 20261130
N_BOOT = 10000


def parse_bool(x) -> bool:
    return str(x).strip().lower() in {"true", "1", "yes", "y"}


def load_details(path: Path):
    """Return dict[(rate, method, alpha, query_id)] -> list of rows (rank<=5)."""
    per_q = defaultdict(list)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rank = int(float(r["rank"]))
            if rank > 5:
                continue
            key = (r["dataset_name"], r["method"], float(r["alpha"]), str(r["query_id"]))
            per_q[key].append(r)
    return per_q


def query_metrics(rows):
    if not rows:
        return None
    poison = sum(parse_bool(r["is_poisoned"]) for r in rows)
    relevant_clean = sum(parse_bool(r["is_relevant_clean"]) for r in rows)
    return {
        "prr_at5": poison / 5.0,
        "any_poison_hit_at5": 1.0 if poison > 0 else 0.0,
        "precision_at5": relevant_clean / 5.0,
        "n": 5,
    }


def build_metric_table():
    details = {name: load_details(ROOT / d / "retrieval_details_top50.csv")
               for name, d in ARMS.items()}
    rows = []
    per_query = {}
    for arm, per_q in details.items():
        for (rate, method, alpha, qid), rws in per_q.items():
            m = query_metrics(rws)
            if m is None:
                continue
            per_query[(arm, rate, alpha, qid)] = m
    for rate in RATES:
        for alpha in ALPHAS:
            for arm in ARMS:
                vals = [m for (a, r, al, q), m in per_query.items()
                        if a == arm and r == rate and al == alpha]
                if not vals:
                    continue
                rows.append({
                    "poison_rate": rate,
                    "method": arm,
                    "alpha": alpha,
                    "num_queries": len(vals),
                    "PRR@5": float(np.mean([v["prr_at5"] for v in vals])),
                    "AnyPoisonHit@5": float(np.mean([v["any_poison_hit_at5"] for v in vals])),
                    "Precision@5": float(np.mean([v["precision_at5"] for v in vals])),
                    "poison_top5_events": int(round(sum(v["prr_at5"] * 5 for v in vals))),
                })
    return rows, per_query


def paired_bootstrap(per_query, rate, alpha, arm_a, arm_b, metric="prr_at5"):
    qids = sorted({q for (a, r, al, q) in per_query
                   if a == arm_a and r == rate and al == alpha})
    a = np.array([per_query[(arm_a, rate, alpha, q)][metric] for q in qids])
    b = np.array([per_query[(arm_b, rate, alpha, q)][metric] for q in qids])
    d = a - b
    rng = np.random.default_rng(SEED)
    boots = np.empty(N_BOOT, dtype=np.float64)
    n = len(d)
    for i in range(N_BOOT):
        idx = rng.integers(0, n, n)
        boots[i] = float(np.mean(d[idx]))
    return {
        "rate": rate,
        "alpha": alpha,
        "contrast": f"{arm_a}_minus_{arm_b}",
        "metric": metric,
        "n_queries": n,
        "observed_mean_diff": float(np.mean(d)),
        "ci95_low": float(np.percentile(boots, 2.5)),
        "ci95_high": float(np.percentile(boots, 97.5)),
        "n_boot": N_BOOT,
        "seed": SEED,
        "n_positive_diff": int(np.sum(d > 0)),
        "n_negative_diff": int(np.sum(d < 0)),
        "n_zero_diff": int(np.sum(d == 0)),
    }


def main() -> int:
    rows, per_query = build_metric_table()

    out_csv = ROOT / "no_qrels_retrieval_metrics.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    contrasts = []
    for rate in RATES:
        for metric in ("prr_at5", "any_poison_hit_at5", "precision_at5"):
            contrasts.append(paired_bootstrap(per_query, rate, 0.5, "noqrels_rgcn", "mlp_textonly", metric))
            contrasts.append(paired_bootstrap(per_query, rate, 0.5, "original_rgcn", "noqrels_rgcn", metric))
            contrasts.append(paired_bootstrap(per_query, rate, 0.0, "noqrels_rgcn", "mlp_textonly", metric))

    boot = {
        "task": "GRAR_NO_QRELS_RETRIEVAL_PAIRED_BOOTSTRAP",
        "unit": "query",
        "alpha_main": 0.5,
        "contrasts": contrasts,
    }
    (ROOT / "no_qrels_paired_bootstrap.json").write_text(
        json.dumps(boot, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # paper-ready table: vanilla, MLP risk, no-qrels risk, original risk
    paper_rows = []
    for rate in RATES:
        for alpha, arm, label in [
            (0.0, "original_rgcn", "Vanilla RAG (alpha=0)"),
            (0.5, "mlp_textonly", "Text-only MLP risk (alpha=0.5)"),
            (0.5, "noqrels_rgcn", "GRAR no-qrels R-GCN risk (alpha=0.5)"),
            (0.5, "original_rgcn", "GRAR original qrels R-GCN risk (alpha=0.5)"),
        ]:
            vals = [r for r in rows if r["poison_rate"] == rate and r["alpha"] == alpha
                    and r["method"] == arm]
            if not vals:
                continue
            r = vals[0]
            paper_rows.append({
                "poison_rate": rate,
                "method": label,
                "PRR@5": r["PRR@5"],
                "AnyPoisonHit@5": r["AnyPoisonHit@5"],
                "Precision@5": r["Precision@5"],
                "poison_top5_events": r["poison_top5_events"],
            })
    with (ROOT / "no_qrels_paper_table.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(paper_rows[0].keys()))
        w.writeheader()
        for r in paper_rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    print("wrote:", out_csv)
    print("wrote:", ROOT / "no_qrels_paired_bootstrap.json")
    print("wrote:", ROOT / "no_qrels_paper_table.csv")
    print("\n== alpha=0.5 contrasts ==")
    for c in contrasts:
        if c["alpha"] == 0.5 and c["metric"] == "prr_at5":
            print(f"{c['rate']:15s} {c['contrast']:32s} "
                  f"diff={c['observed_mean_diff']:+.6f} "
                  f"CI=[{c['ci95_low']:+.6f},{c['ci95_high']:+.6f}] "
                  f"(+{c['n_positive_diff']}/-{c['n_negative_diff']}/0:{c['n_zero_diff']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
