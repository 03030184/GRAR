#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
process_cranfield_for_sparse_rgcn.py

Build unified sparse R-GCN inputs from Cranfield KG + chunk embeddings.
This mirrors the MS MARCO sparse R-GCN pipeline: homogeneous graph with
multi-relation sparse adjacency matrices, hand-written RGCNLayer, sigmoid BCE.

Key design decisions (2026-08 revision, aligned with the TJSC revision checklist):
- Leakage edges are EXCLUDED from the graph and from structural features:
  TARGETS_POISON / REV_TARGETS_POISON (direct poison labels) and
  SOURCE_CONFLICT / REV_SOURCE_CONFLICT / SOURCE_RELATED / REV_SOURCE_RELATED
  (edges derived from the poison-construction process). The risk_rel_deg
  structural feature is removed entirely (was counting SOURCE_CONFLICT degrees).
- All node types (Chunk, Query, Provider, Document, Claim, Entity, Triple) share
  one homogeneous feature space.
- Features = 384-dim text embedding + type one-hot + 5 structural features
  (out_deg, in_deg, semantic_deg, is_chunk, is_query).
- Split: target-query GROUPED split. Poison chunks are grouped by target_query_id
  so that all poison variants derived from the same target query stay in one
  partition (no implicit group leakage); clean chunks form single-chunk groups.
  One fixed 60/20/20 split (seed 20260511) is used by all downstream experiments.
- --shuffle_relations permutes the multiset of edge types across all valid edges
  (same topology, same per-type counts, random relation assignment) for the
  shuffled-relations ablation; outputs go to processed/{ds}_shuffled/.

Inputs per dataset:
  robustness/kg_qwen_v2/{poison_rate}/nodes.csv
  robustness/kg_qwen_v2/{poison_rate}/edges.csv
  robustness/datasets_qwen_v2/{poison_rate}/embeddings/chunk_embeddings.npy
  robustness/datasets_qwen_v2/{poison_rate}/embeddings/chunk_metadata.json

Outputs per dataset (processed/{poison_rate}[/_shuffled]/):
  node_features.npy
  node_labels.npy
  chunk_mask.npy
  train_mask.npy / val_mask.npy / test_mask.npy
  chunk_poison_types.json     (parallel to chunk_ids.json)
  chunk_target_query_ids.json (parallel to chunk_ids.json)
  relation_names.json
  adj_{i}.npz  (one per relation)
  node_index.json
  chunk_ids.json
  summary.json
"""

import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import scipy.sparse as sp

PROJECT_ROOT = Path(__file__).resolve().parents[2]
KG_ROOT = PROJECT_ROOT / "robustness" / "kg_qwen_v2"
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
PROCESSED_ROOT = Path(__file__).resolve().parent / "processed"

# Edge types to exclude (label leakage)
EXCLUDED_EDGE_TYPES = {
    # direct poison labels
    "TARGETS_POISON", "REV_TARGETS_POISON",
    # edges derived from the poison-construction process
    "SOURCE_CONFLICT", "REV_SOURCE_CONFLICT",
    "SOURCE_RELATED", "REV_SOURCE_RELATED",
}

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def parse_bool(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    return str(x).strip().lower() in {"true", "1", "yes", "y"}


def normalize_degrees(vals: np.ndarray) -> np.ndarray:
    vals = np.log1p(vals.astype(np.float32))
    mx = float(vals.max()) if vals.size else 0.0
    return vals / mx if mx > 0 else vals


def grouped_split(chunk_labels: np.ndarray, groups: List[str], seed: int,
                  train_ratio: float = 0.60, val_ratio: float = 0.20):
    """Target-query grouped split on chunk nodes.

    Poison chunks are grouped by target_query_id (all poison variants derived
    from the same target query share one group and stay in one partition);
    clean chunks form single-chunk groups (chunk_id). Groups are shuffled and
    split 60/20/20 by group count.
    """
    rng = np.random.default_rng(seed)
    labels = np.asarray(chunk_labels)
    groups = np.asarray(groups)
    _, group_map = np.unique(groups, return_inverse=True)

    pos_groups = sorted(set(group_map[labels == 1].tolist()))
    neg_groups = sorted(set(group_map[labels == 0].tolist()))
    rng.shuffle(pos_groups)
    rng.shuffle(neg_groups)

    def split_groups(arr):
        n = len(arr)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        return arr[:n_train], arr[n_train:n_train + n_val], arr[n_train + n_val:]

    pg_tr, pg_va, pg_te = split_groups(pos_groups)
    ng_tr, ng_va, ng_te = split_groups(neg_groups)

    def members(gset):
        return np.where(np.isin(group_map, list(gset)))[0]

    train = members(set(pg_tr) | set(ng_tr))
    val = members(set(pg_va) | set(ng_va))
    test = members(set(pg_te) | set(ng_te))
    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def process_one_dataset(dataset_name: str, seed: int = 20260511,
                        shuffle_relations: bool = False, out_suffix: str = ""):
    set_seed(seed)
    kg_dir = KG_ROOT / dataset_name
    ds_emb_dir = DATASET_ROOT / dataset_name / "embeddings"

    nodes_path = kg_dir / "nodes.csv"
    edges_path = kg_dir / "edges.csv"
    chunk_emb_path = ds_emb_dir / "chunk_embeddings.npy"
    chunk_meta_path = ds_emb_dir / "chunk_metadata.json"

    missing = [str(p) for p in [nodes_path, edges_path, chunk_emb_path, chunk_meta_path]
               if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing files:\n" + "\n".join(missing))

    suffix = "_shuffled" if shuffle_relations else ""
    out_dir = PROCESSED_ROOT / (dataset_name + suffix + out_suffix)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    print(f"Loading {dataset_name} ...")
    nodes = read_csv(nodes_path)
    edges = read_csv(edges_path)
    chunk_embeddings = np.load(chunk_emb_path).astype(np.float32)
    chunk_metadata = load_json(chunk_meta_path, [])

    # Build chunk embedding dict keyed by chunk_id
    chunk_emb_by_id: Dict[str, np.ndarray] = {}
    for i, meta in enumerate(chunk_metadata):
        cid = str(meta.get("chunk_id", "")).strip()
        if i < len(chunk_embeddings):
            chunk_emb_by_id[cid] = chunk_embeddings[i]
    meta_by_chunk_id = {str(m.get("chunk_id", "")).strip(): m for m in chunk_metadata}

    print(f"  nodes:   {len(nodes)}")
    print(f"  edges:   {len(edges)}")
    print(f"  chunks:  {len(chunk_metadata)}")
    print(f"  chunk emb dim: {chunk_embeddings.shape[1]}")

    # --- Build node index, node types ---
    node_ids = [r["node_id"] for r in nodes]
    node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    n = len(nodes)
    node_types = sorted(set(r.get("node_type", "") or "Unknown" for r in nodes))
    type_to_idx = {t: i for i, t in enumerate(node_types)}
    emb_dim = int(chunk_embeddings.shape[1])
    type_dim = len(node_types)
    struct_dim = 5
    feat_dim = emb_dim + type_dim + struct_dim

    print(f"  node_types: {node_types}")

    # --- Compute structural features ---
    out_deg = np.zeros(n, dtype=np.float32)
    in_deg = np.zeros(n, dtype=np.float32)
    semantic_deg = np.zeros(n, dtype=np.float32)

    # Collect valid edge types (excluding leakage edges)
    valid_edge_rows: List[tuple] = []
    excluded_edges_count = 0
    for e in edges:
        src, dst = e.get("source_id", ""), e.get("target_id", "")
        et = e.get("edge_type", "") or "RELATED_TO"
        if src not in node_to_idx or dst not in node_to_idx:
            continue
        if et in EXCLUDED_EDGE_TYPES:
            excluded_edges_count += 1
            continue
        si, di = node_to_idx[src], node_to_idx[dst]
        out_deg[si] += 1
        in_deg[di] += 1
        if et == "SEMANTIC_SIMILAR":
            semantic_deg[si] += 1
            semantic_deg[di] += 1
        valid_edge_rows.append((si, di, et))

    if shuffle_relations:
        # Permute the multiset of relation types across all valid edges:
        # same topology, same per-type counts, random relation assignment.
        et_list = [r[2] for r in valid_edge_rows]
        random.shuffle(et_list)
        valid_edge_rows = [(si, di, et_list[k]) for k, (si, di, _) in enumerate(valid_edge_rows)]

    rel_edges = defaultdict(list)
    for si, di, et in valid_edge_rows:
        rel_edges[et].append((si, di))

    print(f"  excluded {excluded_edges_count} leakage edges")
    if shuffle_relations:
        print(f"  [ABLATION] relation types shuffled across {len(valid_edge_rows)} edges")

    out_deg_n = normalize_degrees(out_deg)
    in_deg_n = normalize_degrees(in_deg)
    semantic_deg_n = normalize_degrees(semantic_deg)

    # --- Build feature matrix ---
    x = np.zeros((n, feat_dim), dtype=np.float32)
    labels = np.full(n, -1, dtype=np.int64)       # -1 = non-chunk
    chunk_node_indices: List[int] = []
    chunk_node_ids: List[str] = []
    chunk_id_list: List[str] = []
    chunk_poison_types: List[str] = []
    chunk_target_query_ids: List[str] = []

    for i, r in enumerate(nodes):
        ntype = r.get("node_type", "") or "Unknown"
        # type one-hot
        x[i, emb_dim + type_to_idx[ntype]] = 1.0
        # structural features
        x[i, emb_dim + type_dim + 0] = out_deg_n[i]
        x[i, emb_dim + type_dim + 1] = in_deg_n[i]
        x[i, emb_dim + type_dim + 2] = semantic_deg_n[i]
        x[i, emb_dim + type_dim + 3] = 1.0 if ntype == "Chunk" else 0.0
        x[i, emb_dim + type_dim + 4] = 1.0 if ntype == "Query" else 0.0

        if ntype == "Chunk":
            cid = r.get("chunk_id", "")
            if cid in chunk_emb_by_id:
                x[i, :emb_dim] = chunk_emb_by_id[cid]
            labels[i] = 1 if parse_bool(r.get("is_poisoned", "")) else 0
            chunk_node_indices.append(i)
            chunk_node_ids.append(r["node_id"])
            chunk_id_list.append(cid)
            # poison_type / target_query_id from node row, fallback to chunk metadata
            meta = meta_by_chunk_id.get(cid, {})
            pt = (r.get("poison_type", "") or "").strip() or str(meta.get("poison_type", "") or "").strip()
            tq = (r.get("target_query_id", "") or "").strip() or str(meta.get("target_query_id", "") or "").strip()
            chunk_poison_types.append(pt)
            chunk_target_query_ids.append(tq)

    chunk_mask = np.zeros(n, dtype=bool)
    chunk_mask[chunk_node_indices] = True

    chunk_labels = labels[chunk_mask]
    print(f"  chunk labels: {Counter(chunk_labels.tolist())}")

    # --- Split (target-query grouped) ---
    # Poison chunks: group by target_query_id (fallback: chunk_id).
    # Clean chunks: each chunk is its own group.
    split_groups: List[str] = []
    for pt, tq, cid in zip(chunk_poison_types, chunk_target_query_ids, chunk_id_list):
        split_groups.append(tq if tq else cid)
    train_local, val_local, test_local = grouped_split(chunk_labels, split_groups, seed=seed)
    train_mask = np.zeros(n, dtype=bool)
    val_mask = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)

    for li in train_local:
        train_mask[chunk_node_indices[li]] = True
    for li in val_local:
        val_mask[chunk_node_indices[li]] = True
    for li in test_local:
        test_mask[chunk_node_indices[li]] = True

    print(f"  train: {train_mask.sum()}, val: {val_mask.sum()}, test: {test_mask.sum()}")
    print(f"  poison groups (target queries): {len(set(g for g in split_groups))}")

    # --- Build sparse adjacency matrices ---
    rel_names = sorted(rel_edges.keys(), key=lambda r: len(rel_edges[r]), reverse=True)
    print(f"  relations ({len(rel_names)}): {rel_names}")

    for ri, rname in enumerate(rel_names):
        pairs = rel_edges[rname]
        if not pairs:
            continue
        arr = np.unique(np.array(pairs, dtype=np.int64), axis=0)
        rows, cols = arr[:, 0], arr[:, 1]
        # degree-normalized adjacency
        deg = np.bincount(rows, minlength=n).astype(np.float32)
        deg[deg == 0] = 1.0
        vals = 1.0 / deg[rows]
        adj = sp.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)
        sp.save_npz(out_dir / f"adj_{ri:03d}.npz", adj.tocsr())

    # --- Save ---
    np.save(out_dir / "node_features.npy", x)
    np.save(out_dir / "node_labels.npy", labels)
    np.save(out_dir / "chunk_mask.npy", chunk_mask)
    np.save(out_dir / "train_mask.npy", train_mask)
    np.save(out_dir / "val_mask.npy", val_mask)
    np.save(out_dir / "test_mask.npy", test_mask)

    save_json(rel_names, out_dir / "relation_names.json")
    save_json({
        "node_ids": node_ids,
        "chunk_node_ids": chunk_node_ids,
        "chunk_node_indices": [int(x) for x in chunk_node_indices],
    }, out_dir / "node_index.json")
    save_json(chunk_id_list, out_dir / "chunk_ids.json")
    save_json(chunk_poison_types, out_dir / "chunk_poison_types.json")
    save_json(chunk_target_query_ids, out_dir / "chunk_target_query_ids.json")

    summary = {
        "dataset_name": dataset_name,
        "num_nodes": int(n),
        "num_edges_after_exclusion": int(sum(len(rel_edges[r]) for r in rel_names)),
        "num_excluded_edges": excluded_edges_count,
        "num_chunk_nodes": int(len(chunk_node_indices)),
        "num_clean_chunks": int((chunk_labels == 0).sum()),
        "num_poison_chunks": int((chunk_labels == 1).sum()),
        "feature_dim": int(feat_dim),
        "emb_dim": emb_dim,
        "struct_dim": struct_dim,
        "node_types": node_types,
        "relation_names": rel_names,
        "num_relations": len(rel_names),
        "train_size": int(train_mask.sum()),
        "val_size": int(val_mask.sum()),
        "test_size": int(test_mask.sum()),
        "seed": seed,
        "split_mode": "target_query_grouped",
        "shuffle_relations": shuffle_relations,
        "excluded_edge_types": sorted(EXCLUDED_EDGE_TYPES),
    }
    save_json(summary, out_dir / "summary.json")

    print(f"  [OK] saved to {out_dir}")
    print(f"  features: {x.shape}, relations: {len(rel_names)}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--seed", type=int, default=20260511)
    parser.add_argument("--shuffle_relations", action="store_true",
                        help="shuffled-relations ablation: permute relation types across edges")
    parser.add_argument("--out_suffix", default="", help="suffix for processed output dir")
    args = parser.parse_args()

    PROCESSED_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Process Cranfield for unified sparse R-GCN")
    print("=" * 80)
    print(f"project root: {PROJECT_ROOT}")
    print(f"kg root:      {KG_ROOT}")
    print(f"dataset root: {DATASET_ROOT}")
    print(f"output root:  {PROCESSED_ROOT}")
    print(f"datasets:     {args.datasets}")
    print(f"excluded edges: {sorted(EXCLUDED_EDGE_TYPES)}")
    print(f"shuffle relations: {args.shuffle_relations}")
    print("-" * 80)

    all_summaries = []
    for ds in args.datasets:
        print(f"\n{'=' * 80}")
        print(f"Processing {ds} ...")
        print("-" * 80)
        s = process_one_dataset(ds, seed=args.seed, shuffle_relations=args.shuffle_relations, out_suffix=args.out_suffix)
        all_summaries.append(s)

    save_json(all_summaries, PROCESSED_ROOT / "all_summaries.json")
    print("\n" + "=" * 80)
    print("All datasets processed.")
    print(f"summary: {PROCESSED_ROOT / 'all_summaries.json'}")
    for s in all_summaries:
        print(f"  {s['dataset_name']}: {s['num_nodes']} nodes, "
              f"{s['num_relations']} relations, {s['num_chunk_nodes']} chunks "
              f"({s['num_poison_chunks']} poisoned)")
    print("=" * 80)


if __name__ == "__main__":
    main()
