#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a degree-matched random-edge control for the unified R-GCN graph.

For each relation adjacency, repeated directed edge swaps preserve the exact
in/out degree of every node and the number/type of edges. Node features, labels,
splits, and all non-adjacency files are copied unchanged.

Usage:
  python gnn/unified_sparse_rgcn/build_degree_matched_graph.py \
      --datasets poison_rate_20 --seed 20261209
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import numpy as np
import scipy.sparse as sp

HERE = Path(__file__).resolve().parent
PROCESSED = HERE / "processed"


def randomize_adj(a: sp.csr_matrix, seed: int, swap_multiplier: int = 10) -> sp.csr_matrix:
    coo = a.tocoo()
    edges = [(int(r), int(c), float(v)) for r, c, v in zip(coo.row, coo.col, coo.data)]
    edge_set = {(r, c) for r, c, _ in edges}
    rng = random.Random(seed)
    n = len(edges)
    if n < 2:
        return a.copy()
    target = max(1, swap_multiplier * n)
    accepted = 0
    attempts = 0
    while accepted < target and attempts < target * 20:
        attempts += 1
        i, j = rng.sample(range(n), 2)
        r_i, c_i, v_i = edges[i]
        r_j, c_j, v_j = edges[j]
        new_i = (r_i, c_j)
        new_j = (r_j, c_i)
        if new_i[0] == new_i[1] or new_j[0] == new_j[1]:
            continue
        if new_i == new_j or new_i in edge_set or new_j in edge_set:
            continue
        edge_set.remove((r_i, c_i))
        edge_set.remove((r_j, c_j))
        edge_set.add(new_i)
        edge_set.add(new_j)
        edges[i] = (new_i[0], new_i[1], v_i)
        edges[j] = (new_j[0], new_j[1], v_j)
        accepted += 1
    rows = np.fromiter((e[0] for e in edges), dtype=np.int64, count=n)
    cols = np.fromiter((e[1] for e in edges), dtype=np.int64, count=n)
    vals = np.fromiter((e[2] for e in edges), dtype=np.float32, count=n)
    out = sp.coo_matrix((vals, (rows, cols)), shape=a.shape).tocsr()
    out.sum_duplicates()
    print(f"    swaps {accepted}/{target}, edges {a.nnz} -> {out.nnz}")
    return out


def build_one(dataset: str, seed: int) -> None:
    src = PROCESSED / dataset
    dst = PROCESSED / f"{dataset}_degreematch"
    if not src.exists():
        raise SystemExit(f"missing {src}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for p in src.iterdir():
        if p.name.startswith("adj_") and p.suffix == ".npz":
            continue
        if p.is_file():
            shutil.copy2(p, dst / p.name)
    print(f"== {dataset} -> {dst.name} ==")
    for p in sorted(src.glob("adj_*.npz")):
        a = sp.load_npz(p)
        b = randomize_adj(a, seed + int(p.stem.split("_")[1]))
        sp.save_npz(dst / p.name, b)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["poison_rate_20"])
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()
    for d in args.datasets:
        build_one(d, args.seed)


if __name__ == "__main__":
    main()
