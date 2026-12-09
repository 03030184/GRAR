# -*- coding: utf-8 -*-
"""Process the leakage-controlled Cranfield KGs into sparse R-GCN inputs."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parents[4]
PROCESSOR = PROJECT_ROOT / "gnn" / "unified_sparse_rgcn" / "process_cranfield_for_sparse_rgcn.py"
CONTROL_ROOT = HERE / "cranfield_controls"
RATES = ["poison_rate_01", "poison_rate_05", "poison_rate_10", "poison_rate_20", "poison_rate_30"]
CONTROLS = ["qrels_free", "text_struct", "semantic_knn"]


def load_module():
    spec = importlib.util.spec_from_file_location("cranfield_processor", PROCESSOR)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    mod = load_module()
    all_summaries = {}
    for control in CONTROLS:
        kg_root = CONTROL_ROOT / f"kg_{control}"
        out_root = CONTROL_ROOT / f"processed_{control}"
        out_root.mkdir(parents=True, exist_ok=True)
        mod.KG_ROOT = kg_root
        mod.PROCESSED_ROOT = out_root
        summaries = []
        for rate in RATES:
            print(f"\n=== {control} / {rate} ===")
            summaries.append(mod.process_one_dataset(rate, seed=20260511))
        all_summaries[control] = summaries
        (out_root / "all_summaries.json").write_text(
            json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    (CONTROL_ROOT / "all_control_summaries.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
