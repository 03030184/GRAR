#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Node-type feature-isolation ablation for the unified R-GCN.

For each of the seven node types, copy the processed graph and zero that type's
feature rows. Node/edge counts, labels, splits, and relation structure are
unchanged. This isolates how much the model relies on each node type's input
features; it is not a node-removal ablation.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROCESSED = HERE / "processed"
TYPES = ["chunk", "claim", "entity", "triple", "query", "document", "provider"]


def build_one(dataset: str, node_type: str) -> None:
    src = PROCESSED / dataset
    dst = PROCESSED / f"{dataset}_no_{node_type}_feat"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for p in src.iterdir():
        if p.is_file() and p.name != "node_features.npy":
            shutil.copy2(p, dst / p.name)
    node_ids = json.loads((src / "node_index.json").read_text(encoding="utf-8"))["node_ids"]
    mask = np.array([str(x).split("::")[0] == node_type for x in node_ids])
    x = np.load(src / "node_features.npy")
    x = x.copy()
    x[mask] = 0.0
    np.save(dst / "node_features.npy", x)
    print(f"{dataset}: {node_type} rows zeroed {int(mask.sum())}/{len(mask)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["poison_rate_20"])
    args = ap.parse_args()
    for d in args.datasets:
        for t in TYPES:
            build_one(d, t)


if __name__ == "__main__":
    main()
