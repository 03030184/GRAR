#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Per-method peak memory for 5K/25K/50K/100K, same serve path as 04.

Public archival copy. Set GRAR_* environment variables; model checkpoints,
processed graphs, corpora, and embeddings are not redistributed."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("GRAR_PROJECT_ROOT", Path(__file__).resolve().parents[3]))
S04 = Path(os.environ.get("GRAR_SCALING_04", ROOT / "scaling" / "04_measure_method_memory.py"))
spec = importlib.util.spec_from_file_location("s04u", S04)
s04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s04)
HERE = Path(__file__).resolve().parent
s04.s03._s02.GNN_OUTPUTS = Path(os.environ.get("GRAR_QRELSFREE_MODEL_ROOT", HERE / "model_root"))
s04.s03._s02.PROCESSED = Path(os.environ.get("GRAR_QRELSFREE_PROCESSED_ROOT", HERE / "processed_root"))

s04.s03.TIERS["100k"] = {"file": Path(os.environ.get("GRAR_100K_CHUNKS", HERE / "clean_chunks_100k.json")), "n": 100000}

results = []
for tier in ["5k", "25k", "50k", "100k"]:
    results.append(s04.run_tier(tier))

out = HERE / "method_memory_uniform.json"
json.dump(results, open(out, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print("wrote", out)
for r in results:
    print(r["tier"], r["entity_conn_peak_memory_mb"], r["grar_peak_memory_mb"])
