#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""8-worker concurrent throughput for 5K/25K/50K/100K, same serve path as 03."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
S03 = ROOT / "scaling" / "03_measure_concurrent_throughput.py"
spec = importlib.util.spec_from_file_location("s03u", S03)
s03 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s03)

s03.TIERS["100k"] = {"file": HERE / "clean_chunks_100k.json", "n": 100000}

results = []
for tier in ["5k", "25k", "50k", "100k"]:
    print(f"preparing tier {tier} ...", flush=True)
    prep = s03.prepare_tier(tier)
    results.append(s03.run_tier(tier, *prep))

out = HERE / "concurrent_throughput_uniform.json"
json.dump(results, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("wrote", out)
for r in results:
    print(r["tier"], r["entity_conn_throughput_qps_measured"], r["grar_throughput_qps_measured"])
