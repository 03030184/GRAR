#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Sanity check for the 1%/5% Cranfield datasets (R2-2 / E03)."""

from __future__ import annotations

import csv
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "04_sanity_check_poison_rate_datasets_qwen_v2.py"


def load_base():
    spec = importlib.util.spec_from_file_location("step04_sanity", BASE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    mod = load_base()
    datasets = [("poison_rate_01", 0.01), ("poison_rate_05", 0.05)]
    rows = [mod.check_dataset(name, rate) for name, rate in datasets]
    overall = "PASS" if all(r["status"] == "PASS" for r in rows) else "FAIL"
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(mod.PROJECT_ROOT),
        "overall_status": overall,
        "datasets": rows,
    }
    out = mod.OUT_ROOT
    (out / "low_rate_sanity_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fields = [
        "dataset_name", "target_poison_rate", "status", "effective_poison_rate",
        "num_clean_chunks", "num_poison_chunks", "num_total_chunks",
        "expected_poison_chunks", "num_poison_target_queries_covered",
        "conflicting", "hallucinated", "distractor", "has_queries", "has_qrels",
    ]
    with (out / "low_rate_sanity_report.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    mod.write_markdown_report(report, out / "low_rate_sanity_report.md")
    mod.print_report(rows)
    print("overall:", overall)
    print("wrote", out / "low_rate_sanity_report.json")
    return 0 if overall == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
