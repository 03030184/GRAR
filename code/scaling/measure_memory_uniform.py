#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Per-method peak memory for 5K/25K/50K/100K, same serve path as 04."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
S04 = ROOT / "scaling" / "04_measure_method_memory.py"
spec = importlib.util.spec_from_file_location("s04u", S04)
s04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s04)

s04.s03.TIERS["100k"] = {"file": HERE / "clean_chunks_100k.json", "n": 100000}

results = []
for tier in ["5k", "25k", "50k", "100k"]:
    results.append(s04.run_tier(tier))

out = HERE / "method_memory_uniform.json"
json.dump(results, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("wrote", out)
for r in results:
    print(r["tier"], r["entity_conn_peak_memory_mb"], r["grar_peak_memory_mb"])
