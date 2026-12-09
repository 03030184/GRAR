#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04_measure_method_memory.py

Per-method peak memory: serves all 300 queries with the entity-connectivity
pipeline alone and with the GRAR pipeline alone, recording peak process RSS
for each phase at each tier (the offline corpus load is shared).

Usage (graphrag env):
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python scaling/04_measure_method_memory.py
"""

import importlib.util
import json
import time
from pathlib import Path

import numpy as np

_SCALING_DIR = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("s02", _SCALING_DIR / "02_run_scaling_performance.py")
s02 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s02)
_spec3 = importlib.util.spec_from_file_location("s03", _SCALING_DIR / "03_measure_concurrent_throughput.py")
s03 = importlib.util.module_from_spec(_spec3)
_spec3.loader.exec_module(s03)

OUT = s02.PROJECT_ROOT / "scaling" / "results"


def peak_rss():
    import psutil
    return psutil.Process().memory_info().rss / (1024 * 1024)


def run_tier(tier_name):
    print(f"preparing tier {tier_name} ...")
    chunks, entities, chunk_emb_n, query_emb, model, rel_names, node_types, type_to_idx, struct_dim = \
        s03.prepare_tier(tier_name)
    nq = len(query_emb)
    common = (entities, chunk_emb_n, query_emb, model, rel_names, type_to_idx, struct_dim)
    base_after_load = peak_rss()
    out = {"tier": tier_name, "num_chunks": len(chunks), "shared_after_load_mb": round(base_after_load, 1)}
    for grar, label in [(False, "entity_conn"), (True, "grar")]:
        peak = base_after_load
        for qi in range(nq):
            s03.serve_query((qi,) + common + (grar,))
            peak = max(peak, peak_rss())
        out[f"{label}_peak_memory_mb"] = round(peak, 1)
        print(f"  {tier_name} {label}: peak {peak:.1f} MB (after-load {base_after_load:.1f} MB)")
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--tier", required=True, choices=["5k", "25k", "50k"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = run_tier(args.tier)
    with open(OUT / f"method_memory_{args.tier}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print("saved ->", OUT / f"method_memory_{args.tier}.json")


if __name__ == "__main__":
    main()
