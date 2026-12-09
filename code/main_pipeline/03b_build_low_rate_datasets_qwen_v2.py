#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build Cranfield 1% and 5% poison-rate datasets (R2-2 / E03).

Reuses the deterministic type-balanced selection from Step 03 but writes separate
directories and summary files, leaving the existing 10/20/30 datasets untouched.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "03_build_poison_rate_datasets_qwen_v2.py"


def load_base():
    spec = importlib.util.spec_from_file_location("step03_build", BASE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    mod = load_base()
    datasets = [("poison_rate_01", 0.01), ("poison_rate_05", 0.05)]
    # validate_inputs checks the max need against the module's DATASETS; keep the
    # original 10/20/30 list there (the pool is already sized for them).
    clean_raw = mod.read_json(mod.CLEAN_CHUNKS_PATH)
    clean_chunks = [mod.clean_chunk(x) for x in clean_raw if isinstance(x, dict)]
    pool = mod.load_poison_pool()
    metadata_map = mod.load_poison_metadata()
    mod.validate_inputs(clean_chunks, pool)

    print(f"clean={len(clean_chunks)} pool={len(pool)}")
    print("pool types:", dict(Counter(mod.normalize_poison_type(p.get("poison_type")) for p in pool)))

    summaries = []
    for name, rate in datasets:
        print(f"\nBuilding {name} (target_rate={rate:.2%})")
        s = mod.write_dataset(name, rate, clean_chunks, pool, metadata_map, args.overwrite)
        summaries.append(s)
        print(
            f"  clean={s['num_clean_chunks']} poison={s['num_poison_chunks']} "
            f"total={s['num_total_chunks']} effective={s['effective_poison_rate']:.6f} "
            f"covered_q={s['num_poison_target_queries_covered']} "
            f"types={s['poison_type_counts']}"
        )

    out = mod.OUT_ROOT / "low_rate_summary.json"
    out.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    csv_path = mod.OUT_ROOT / "low_rate_summary.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        fields = [
            "dataset_name", "target_poison_rate", "effective_poison_rate",
            "num_clean_chunks", "num_poison_chunks", "num_total_chunks",
            "num_poison_target_queries_covered", "poison_type_counts",
            "selection_strategy",
        ]
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for s in summaries:
            w.writerow({k: json.dumps(s[k], ensure_ascii=False) if isinstance(s[k], dict) else s[k] for k in fields})
    print(f"\nwrote {out}")
    print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
