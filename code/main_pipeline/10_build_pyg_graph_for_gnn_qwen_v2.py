# -*- coding: utf-8 -*-
"""
10_build_pyg_graph_for_gnn_qwen_v2.py

Build PyTorch Geometric HeteroData graphs for Cranfield Qwen-v2 multi-poison-rate
datasets.

Inputs:
  robustness/kg_qwen_v2/{poison_rate_10,20,30}/nodes.csv
  robustness/kg_qwen_v2/{poison_rate_10,20,30}/edges.csv
  robustness/embeddings_qwen_v2/{poison_rate_10,20,30}/chunk_embeddings.npy
  robustness/embeddings_qwen_v2/{poison_rate_10,20,30}/chunk_metadata.json
  robustness/embeddings_qwen_v2/{poison_rate_10,20,30}/query_embeddings.npy
  robustness/embeddings_qwen_v2/{poison_rate_10,20,30}/query_metadata.json

Outputs:
  robustness/gnn_graph_qwen_v2/{dataset}/pyg_graph.pt
  robustness/gnn_graph_qwen_v2/{dataset}/node_index.json
  robustness/gnn_graph_qwen_v2/{dataset}/split_indices.json
  robustness/gnn_graph_qwen_v2/{dataset}/gnn_graph_summary.json
  robustness/gnn_graph_qwen_v2/gnn_graph_summary_all.json
  robustness/gnn_graph_qwen_v2/gnn_graph_summary_all.csv

Notes:
  - Ground-truth labels are used only as supervised labels and evaluation labels.
  - Poison labels / poison types / poison IDs are NOT encoded into node features or edge types.
  - Chunk features = text embedding + safe structural/retrieval/provenance features.
  - Non-chunk node features are lightweight numeric features padded to same dim.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import torch

try:
    from torch_geometric.data import HeteroData
except Exception as e:
    raise RuntimeError(
        "torch_geometric is required for Step 10. "
        "Please install PyTorch Geometric in the graphrag environment."
    ) from e


DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
NODE_TYPES = ["Query", "Provider", "Document", "Chunk", "Claim", "Entity", "Triple"]

# Use a deterministic group split to avoid leakage:
# - poisoned chunks are grouped by target_query_id
# - clean chunks are grouped by chunk_id
SPLIT_SEED = 20260511
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15


def norm(s: Any) -> str:
    return "" if s is None else str(s).strip()


def bool_value(x: Any, default: bool = False) -> bool:
    if isinstance(x, bool):
        return x
    s = norm(x).lower()
    if not s:
        return default
    if s in {"1", "true", "yes", "y", "t"}:
        return True
    if s in {"0", "false", "no", "n", "f", "none", "null"}:
        return False
    return default


def float_value(x: Any, default: float = 0.0) -> float:
    try:
        if x is None:
            return default
        s = str(x).strip()
        if not s or s.lower() in {"nan", "none", "null"}:
            return default
        return float(s)
    except Exception:
        return default


def int_value(x: Any, default: int = 0) -> int:
    try:
        if x is None:
            return default
        s = str(x).strip()
        if not s or s.lower() in {"nan", "none", "null"}:
            return default
        return int(float(s))
    except Exception:
        return default


def stable_hash_float(text: str, mod: int = 1000003) -> float:
    h = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
    return (int(h[:12], 16) % mod) / float(mod)


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def read_csv_dict(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv_dict(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            f.write("")
        return
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def find_project_root() -> Path:
    here = Path(__file__).resolve()
    # script is expected under PROJECT_ROOT/robustness
    for p in [here.parent.parent, here.parent, Path.cwd()]:
        if (p / "robustness").exists() and (p / "data").exists():
            return p
    return here.parent.parent


def get_node_type(row: Dict[str, Any]) -> str:
    for k in ["node_type", "type", "label_type"]:
        if norm(row.get(k)):
            return norm(row.get(k))
    node_id = norm(row.get("node_id") or row.get("id"))
    if "::" in node_id:
        return node_id.split("::", 1)[0]
    return "Unknown"


def get_node_id(row: Dict[str, Any]) -> str:
    return norm(row.get("node_id") or row.get("id") or row.get("label") or row.get("chunk_id"))


def get_edge_src(row: Dict[str, Any]) -> str:
    return norm(row.get("source_id") or row.get("src") or row.get("source") or row.get("from"))


def get_edge_dst(row: Dict[str, Any]) -> str:
    return norm(row.get("target_id") or row.get("dst") or row.get("target") or row.get("to"))


def get_edge_type(row: Dict[str, Any]) -> str:
    return norm(row.get("edge_type") or row.get("relation") or row.get("rel") or "RELATED_TO")


def get_chunk_id_from_meta(m: Dict[str, Any]) -> str:
    return norm(m.get("chunk_id") or m.get("id") or m.get("node_id"))


def get_query_id_from_meta(m: Dict[str, Any]) -> str:
    return norm(m.get("query_id") or m.get("qid") or m.get("id"))


def guess_chunk_node_id(chunk_id: str, node_id_set: set) -> str:
    candidates = [
        f"Chunk::{chunk_id}",
        f"chunk::{chunk_id}",
        chunk_id,
    ]
    for c in candidates:
        if c in node_id_set:
            return c
    # fallback: suffix match
    for nid in node_id_set:
        if nid.endswith(f"::{chunk_id}") or nid.endswith(chunk_id):
            return nid
    return chunk_id


def guess_query_node_id(query_id: str, node_id_set: set) -> str:
    candidates = [
        f"Query::{query_id}",
        f"query::{query_id}",
        query_id,
    ]
    for c in candidates:
        if c in node_id_set:
            return c
    for nid in node_id_set:
        if nid.endswith(f"::{query_id}") or nid.endswith(query_id):
            return nid
    return query_id


def build_local_indices(nodes: List[Dict[str, Any]]) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, int]], Dict[str, str]]:
    ids_by_type: Dict[str, List[str]] = defaultdict(list)
    node_type_by_id: Dict[str, str] = {}

    for row in nodes:
        nid = get_node_id(row)
        nt = get_node_type(row)
        if not nid or not nt:
            continue
        if nt not in NODE_TYPES:
            # keep unknown types, but current pipeline should only contain expected types
            NODE_TYPES.append(nt)
        if nid in node_type_by_id:
            continue
        node_type_by_id[nid] = nt
        ids_by_type[nt].append(nid)

    idx_by_type = {nt: {nid: i for i, nid in enumerate(ids)} for nt, ids in ids_by_type.items()}
    return ids_by_type, idx_by_type, node_type_by_id


def load_embeddings(emb_dir: Path) -> Tuple[np.ndarray, List[Dict[str, Any]], np.ndarray, List[Dict[str, Any]]]:
    chunk_emb = np.load(emb_dir / "chunk_embeddings.npy")
    query_emb = np.load(emb_dir / "query_embeddings.npy")
    chunk_meta = read_json(emb_dir / "chunk_metadata.json")
    query_meta = read_json(emb_dir / "query_metadata.json")
    if len(chunk_emb) != len(chunk_meta):
        raise RuntimeError(f"chunk embedding/meta mismatch: {len(chunk_emb)} != {len(chunk_meta)}")
    if len(query_emb) != len(query_meta):
        raise RuntimeError(f"query embedding/meta mismatch: {len(query_emb)} != {len(query_meta)}")
    return chunk_emb.astype(np.float32), chunk_meta, query_emb.astype(np.float32), query_meta


def safe_norm_feature(x: float, scale: float = 1.0) -> float:
    if not math.isfinite(x):
        return 0.0
    if scale <= 0:
        return float(x)
    return float(x) / float(scale)


def make_structural_stats(
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Counter]]:
    stats = defaultdict(lambda: {
        "in_degree": 0.0,
        "out_degree": 0.0,
        "degree": 0.0,
        "retrieves_degree": 0.0,
        "target_degree": 0.0,
        "entity_degree": 0.0,
        "claim_degree": 0.0,
        "triple_degree": 0.0,
        "similar_degree": 0.0,
        "conflict_degree": 0.0,
        "co_retrieved_degree": 0.0,
    })
    rel_counter = defaultdict(Counter)

    for e in edges:
        s = get_edge_src(e)
        t = get_edge_dst(e)
        r = get_edge_type(e).upper()
        if not s or not t:
            continue
        stats[s]["out_degree"] += 1
        stats[t]["in_degree"] += 1
        stats[s]["degree"] += 1
        stats[t]["degree"] += 1
        rel_counter[s][r] += 1
        rel_counter[t][r] += 1

        for nid in (s, t):
            if "RETRIE" in r:
                stats[nid]["retrieves_degree"] += 1
            if "TARGET" in r or "RELEVANT" in r:
                stats[nid]["target_degree"] += 1
            if "MENTION" in r or "ENTITY" in r or "SUBJECT" in r or "OBJECT" in r:
                stats[nid]["entity_degree"] += 1
            if "CLAIM" in r:
                stats[nid]["claim_degree"] += 1
            if "TRIPLE" in r:
                stats[nid]["triple_degree"] += 1
            if "SIM" in r or "RELATED" in r:
                stats[nid]["similar_degree"] += 1
            if "CONFLICT" in r:
                stats[nid]["conflict_degree"] += 1
            if "CO_RETRIEVED" in r:
                stats[nid]["co_retrieved_degree"] += 1

    return stats, rel_counter


def make_generic_feature(
    row: Dict[str, Any],
    node_id: str,
    node_type: str,
    stats: Dict[str, Dict[str, float]],
    emb_dim: int,
) -> np.ndarray:
    """
    Generic non-leaking numeric feature vector padded to emb_dim.
    It intentionally does NOT include is_poisoned, label, poison_type, target_query_id as features.
    """
    st = stats.get(node_id, {})
    text = norm(row.get("text") or row.get("label") or row.get("entity_name") or row.get("claim_id") or row.get("triple_id") or node_id)
    provider_id = norm(row.get("provider_id"))
    doc_id = norm(row.get("doc_id"))
    source = norm(row.get("source"))

    raw = [
        1.0,
        stable_hash_float(node_type),
        min(len(text.split()), 512) / 512.0,
        min(len(text), 4096) / 4096.0,
        math.log1p(st.get("degree", 0.0)) / 10.0,
        math.log1p(st.get("in_degree", 0.0)) / 10.0,
        math.log1p(st.get("out_degree", 0.0)) / 10.0,
        math.log1p(st.get("retrieves_degree", 0.0)) / 10.0,
        math.log1p(st.get("target_degree", 0.0)) / 10.0,
        math.log1p(st.get("entity_degree", 0.0)) / 10.0,
        math.log1p(st.get("claim_degree", 0.0)) / 10.0,
        math.log1p(st.get("triple_degree", 0.0)) / 10.0,
        math.log1p(st.get("similar_degree", 0.0)) / 10.0,
        math.log1p(st.get("conflict_degree", 0.0)) / 10.0,
        math.log1p(st.get("co_retrieved_degree", 0.0)) / 10.0,
        stable_hash_float(provider_id) if provider_id else 0.0,
        stable_hash_float(doc_id) if doc_id else 0.0,
        stable_hash_float(source) if source else 0.0,
    ]
    arr = np.zeros((emb_dim,), dtype=np.float32)
    arr[: min(len(raw), emb_dim)] = np.array(raw[:emb_dim], dtype=np.float32)
    return arr


def build_features_and_labels(
    dataset: str,
    nodes: List[Dict[str, Any]],
    edges: List[Dict[str, Any]],
    ids_by_type: Dict[str, List[str]],
    idx_by_type: Dict[str, Dict[str, int]],
    chunk_emb: np.ndarray,
    chunk_meta: List[Dict[str, Any]],
    query_emb: np.ndarray,
    query_meta: List[Dict[str, Any]],
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, List[Dict[str, Any]]], Dict[str, int]]:
    node_rows_by_id = {get_node_id(r): r for r in nodes if get_node_id(r)}
    node_id_set = set(node_rows_by_id)
    stats, rel_counter = make_structural_stats(nodes, edges)

    emb_dim = int(chunk_emb.shape[1])
    x_by_type: Dict[str, torch.Tensor] = {}
    y_by_type: Dict[str, torch.Tensor] = {}
    meta_by_type: Dict[str, List[Dict[str, Any]]] = {}
    chunk_label_counts = Counter()

    # maps from canonical chunk_id/query_id to embedding row
    chunk_emb_by_node_id: Dict[str, np.ndarray] = {}
    chunk_meta_by_node_id: Dict[str, Dict[str, Any]] = {}
    for emb, meta in zip(chunk_emb, chunk_meta):
        cid = get_chunk_id_from_meta(meta)
        nid = guess_chunk_node_id(cid, node_id_set)
        chunk_emb_by_node_id[nid] = emb
        chunk_meta_by_node_id[nid] = meta

    query_emb_by_node_id: Dict[str, np.ndarray] = {}
    query_meta_by_node_id: Dict[str, Dict[str, Any]] = {}
    for emb, meta in zip(query_emb, query_meta):
        qid = get_query_id_from_meta(meta)
        nid = guess_query_node_id(qid, node_id_set)
        query_emb_by_node_id[nid] = emb
        query_meta_by_node_id[nid] = meta

    for nt, ids in ids_by_type.items():
        feats = []
        labels = []
        metas = []
        for nid in ids:
            row = node_rows_by_id.get(nid, {})
            if nt == "Chunk" and nid in chunk_emb_by_node_id:
                base = chunk_emb_by_node_id[nid].astype(np.float32).copy()
                # Add safe structural features into the tail by small residual replacement? Better:
                # concatenate would complicate non-chunk dims. Instead augment last 16 dims lightly.
                safe = make_generic_feature(row, nid, nt, stats, emb_dim)
                # Use first 32 structural dims to perturb the last 32 positions, no label leakage.
                n_aug = min(32, emb_dim)
                base[-n_aug:] = 0.85 * base[-n_aug:] + 0.15 * safe[:n_aug]
                feat = base
                meta = dict(chunk_meta_by_node_id.get(nid, {}))
                # Labels are from metadata / node row and only stored as y.
                is_poisoned = bool_value(meta.get("is_poisoned"), bool_value(row.get("is_poisoned"), False))
                label = 1 if is_poisoned else 0
                chunk_label_counts["poison" if label == 1 else "clean"] += 1
                meta.update({
                    "node_id": nid,
                    "node_type": nt,
                    "label": label,
                    "is_poisoned": is_poisoned,
                    "poison_type": meta.get("poison_type", row.get("poison_type", "")),
                    "target_query_id": norm(meta.get("target_query_id") or row.get("target_query_id")),
                    "chunk_id": norm(meta.get("chunk_id") or row.get("chunk_id") or row.get("label")),
                    "doc_id": norm(meta.get("doc_id") or row.get("doc_id")),
                    "provider_id": norm(meta.get("provider_id") or row.get("provider_id")),
                    "degree": float(stats.get(nid, {}).get("degree", 0.0)),
                })
            elif nt == "Query" and nid in query_emb_by_node_id:
                feat = query_emb_by_node_id[nid].astype(np.float32).copy()
                meta = dict(query_meta_by_node_id.get(nid, {}))
                meta.update({
                    "node_id": nid,
                    "node_type": nt,
                    "query_id": norm(meta.get("query_id") or row.get("query_id") or row.get("label")),
                    "degree": float(stats.get(nid, {}).get("degree", 0.0)),
                })
                label = -1
            else:
                feat = make_generic_feature(row, nid, nt, stats, emb_dim)
                meta = {
                    "node_id": nid,
                    "node_type": nt,
                    "label_text": norm(row.get("label")),
                    "doc_id": norm(row.get("doc_id")),
                    "chunk_id": norm(row.get("chunk_id")),
                    "provider_id": norm(row.get("provider_id")),
                    "source": norm(row.get("source")),
                    "degree": float(stats.get(nid, {}).get("degree", 0.0)),
                }
                label = -1

            feats.append(feat)
            labels.append(label)
            metas.append(meta)

        x_by_type[nt] = torch.tensor(np.vstack(feats), dtype=torch.float32) if feats else torch.zeros((0, emb_dim), dtype=torch.float32)
        y_by_type[nt] = torch.tensor(labels, dtype=torch.long) if labels else torch.zeros((0,), dtype=torch.long)
        meta_by_type[nt] = metas

    return x_by_type, y_by_type, meta_by_type, dict(chunk_label_counts)


def is_leakage_edge_type(rel: str) -> bool:
    """
    Remove or neutralize edge types that reveal offline poison labels.

    These relations are useful for audit/analysis, but they must NOT be visible to
    the GNN detector as message-passing edge types, otherwise the model can learn
    labels from edge names instead of real graph/semantic risk patterns.
    """
    r = re.sub(r"[^A-Za-z0-9_]+", "_", norm(rel)).strip("_").upper()
    leakage_markers = [
        "POISON",
        "TARGETS_POISON",
        "SOURCE_CONFLICT",
        "SOURCE_RELATED",
    ]
    return any(m in r for m in leakage_markers)


def neutralize_edge_type(rel: str) -> str:
    """
    Convert safe but overly specific retrieval/query links into neutral names.
    Poison-specific links are filtered by is_leakage_edge_type before this function.
    """
    r = re.sub(r"[^A-Za-z0-9_]+", "_", norm(rel)).strip("_").upper()
    if not r:
        return "RELATED_TO"
    if r in {"RETRIEVES", "REVERSE_RETRIEVES"}:
        return r
    if "RELEVANT" in r or "TARGET" in r:
        return "QUERY_CHUNK_LINK"
    return r


def canonical_edge_type(src_t: str, rel: str, dst_t: str) -> Tuple[str, str, str]:
    r = neutralize_edge_type(rel)
    return (src_t, r, dst_t)


def build_edge_indices(
    edges: List[Dict[str, Any]],
    node_type_by_id: Dict[str, str],
    idx_by_type: Dict[str, Dict[str, int]],
) -> Tuple[Dict[Tuple[str, str, str], torch.Tensor], Dict[str, int]]:
    edge_lists: Dict[Tuple[str, str, str], List[Tuple[int, int]]] = defaultdict(list)
    skipped = 0

    for e in edges:
        s = get_edge_src(e)
        t = get_edge_dst(e)
        r = get_edge_type(e)
        if is_leakage_edge_type(r):
            skipped += 1
            continue
        if s not in node_type_by_id or t not in node_type_by_id:
            skipped += 1
            continue
        st = node_type_by_id[s]
        tt = node_type_by_id[t]
        if s not in idx_by_type.get(st, {}) or t not in idx_by_type.get(tt, {}):
            skipped += 1
            continue
        et = canonical_edge_type(st, r, tt)
        edge_lists[et].append((idx_by_type[st][s], idx_by_type[tt][t]))

    edge_index_by_type = {}
    edge_type_counts = {}
    for et, pairs in edge_lists.items():
        # de-duplicate while preserving deterministic order
        seen = set()
        uniq = []
        for p in pairs:
            if p not in seen:
                seen.add(p)
                uniq.append(p)
        if uniq:
            arr = torch.tensor(uniq, dtype=torch.long).t().contiguous()
        else:
            arr = torch.zeros((2, 0), dtype=torch.long)
        edge_index_by_type[et] = arr
        edge_type_counts["__".join(et)] = int(arr.shape[1])

    if skipped:
        edge_type_counts["_skipped_edges"] = skipped
    return edge_index_by_type, edge_type_counts


def group_for_chunk(meta: Dict[str, Any]) -> str:
    label = int_value(meta.get("label"), 0)
    cid = norm(meta.get("chunk_id") or meta.get("node_id"))
    if label == 1:
        tq = norm(meta.get("target_query_id"))
        return f"poison::{tq or cid}"
    return f"clean::{cid}"


def split_chunk_indices(chunk_metas: List[Dict[str, Any]], seed: int = SPLIT_SEED) -> Dict[str, List[int]]:
    group_to_indices = defaultdict(list)
    group_to_label = {}

    for i, m in enumerate(chunk_metas):
        g = group_for_chunk(m)
        y = int_value(m.get("label"), 0)
        group_to_indices[g].append(i)
        group_to_label[g] = max(group_to_label.get(g, 0), y)

    clean_groups = [g for g, y in group_to_label.items() if y == 0]
    poison_groups = [g for g, y in group_to_label.items() if y == 1]
    rng = random.Random(seed)
    rng.shuffle(clean_groups)
    rng.shuffle(poison_groups)

    def split_groups(groups: List[str]) -> Tuple[List[str], List[str], List[str]]:
        n = len(groups)
        n_train = int(round(n * TRAIN_RATIO))
        n_val = int(round(n * VAL_RATIO))
        n_train = min(n_train, n)
        n_val = min(n_val, max(0, n - n_train))
        train = groups[:n_train]
        val = groups[n_train:n_train + n_val]
        test = groups[n_train + n_val:]
        return train, val, test

    c_train, c_val, c_test = split_groups(clean_groups)
    p_train, p_val, p_test = split_groups(poison_groups)

    split_groups_map = {
        "train": c_train + p_train,
        "val": c_val + p_val,
        "test": c_test + p_test,
    }

    out = {}
    for split, groups in split_groups_map.items():
        idx = []
        for g in groups:
            idx.extend(group_to_indices[g])
        idx = sorted(set(idx))
        out[split] = idx

    # Ensure all chunk nodes assigned exactly once
    all_idx = sorted(out["train"] + out["val"] + out["test"])
    expected = list(range(len(chunk_metas)))
    if all_idx != expected:
        missing = sorted(set(expected) - set(all_idx))
        dup = len(all_idx) - len(set(all_idx))
        raise RuntimeError(f"split assignment error: missing={len(missing)}, dup={dup}")

    return out


def attach_masks_and_labels(data: HeteroData, chunk_metas: List[Dict[str, Any]], split_indices: Dict[str, List[int]]) -> Dict[str, Any]:
    num_chunks = len(chunk_metas)
    y = torch.tensor([int_value(m.get("label"), 0) for m in chunk_metas], dtype=torch.long)
    data["Chunk"].y = y

    for split in ["train", "val", "test"]:
        mask = torch.zeros(num_chunks, dtype=torch.bool)
        if split_indices.get(split):
            mask[torch.tensor(split_indices[split], dtype=torch.long)] = True
        data["Chunk"][f"{split}_mask"] = mask

    def split_stats(indices: List[int]) -> Dict[str, int]:
        ys = [int(y[i].item()) for i in indices]
        return {"total": len(indices), "clean": ys.count(0), "poison": ys.count(1)}

    return {s: split_stats(split_indices[s]) for s in ["train", "val", "test"]}


def build_one_dataset(project_root: Path, dataset: str, overwrite: bool = False) -> Dict[str, Any]:
    kg_dir = project_root / "robustness" / "kg_qwen_v2" / dataset
    emb_dir = project_root / "robustness" / "embeddings_qwen_v2" / dataset
    out_dir = project_root / "robustness" / "gnn_graph_qwen_v2" / dataset
    out_pt = out_dir / "pyg_graph.pt"

    if out_pt.exists() and not overwrite:
        summary_path = out_dir / "gnn_graph_summary.json"
        if summary_path.exists():
            return read_json(summary_path)
        raise RuntimeError(f"{out_pt} already exists. Use --overwrite.")

    nodes_path = kg_dir / "nodes.csv"
    edges_path = kg_dir / "edges.csv"

    nodes = read_csv_dict(nodes_path)
    edges = read_csv_dict(edges_path)
    chunk_emb, chunk_meta, query_emb, query_meta = load_embeddings(emb_dir)

    ids_by_type, idx_by_type, node_type_by_id = build_local_indices(nodes)
    x_by_type, y_by_type, meta_by_type, label_counts = build_features_and_labels(
        dataset, nodes, edges, ids_by_type, idx_by_type, chunk_emb, chunk_meta, query_emb, query_meta
    )
    edge_index_by_type, edge_type_counts = build_edge_indices(edges, node_type_by_id, idx_by_type)

    data = HeteroData()
    for nt, x in x_by_type.items():
        data[nt].x = x
        if nt != "Chunk":
            data[nt].y = y_by_type[nt]

    for et, edge_index in edge_index_by_type.items():
        data[et].edge_index = edge_index

    chunk_metas = meta_by_type.get("Chunk", [])
    split_indices = split_chunk_indices(chunk_metas, seed=SPLIT_SEED)
    split_stats = attach_masks_and_labels(data, chunk_metas, split_indices)

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(data, out_pt)

    # Save node index and metadata for later risk-score export
    node_index = {
        nt: {
            "node_ids": ids_by_type.get(nt, []),
            "local_index": idx_by_type.get(nt, {}),
            "metadata": meta_by_type.get(nt, []),
        }
        for nt in ids_by_type.keys()
    }
    write_json(node_index, out_dir / "node_index.json")
    write_json(split_indices, out_dir / "split_indices.json")

    chunk_y = data["Chunk"].y
    num_poison = int((chunk_y == 1).sum().item())
    num_clean = int((chunk_y == 0).sum().item())

    summary = {
        "dataset_name": dataset,
        "status": "OK",
        "num_nodes_total": int(sum(data[nt].num_nodes for nt in data.node_types)),
        "num_edges_total": int(sum(data[et].edge_index.shape[1] for et in data.edge_types)),
        "node_types": {nt: int(data[nt].num_nodes) for nt in data.node_types},
        "edge_types": {str(et): int(data[et].edge_index.shape[1]) for et in data.edge_types},
        "num_edge_types": int(len(data.edge_types)),
        "chunk_feature_dim": int(data["Chunk"].x.shape[1]),
        "num_chunks": int(data["Chunk"].num_nodes),
        "num_clean_chunks": num_clean,
        "num_poison_chunks": num_poison,
        "poison_rate": float(num_poison / max(1, num_clean + num_poison)),
        "split_stats": split_stats,
        "label_counts": label_counts,
        "pyg_graph": str(out_pt),
        "node_index": str(out_dir / "node_index.json"),
        "split_indices": str(out_dir / "split_indices.json"),
        "note": "Labels are used only for supervised training/evaluation; poison metadata and poison-revealing edge types are not encoded as features/message-passing relations.",
    }
    write_json(summary, out_dir / "gnn_graph_summary.json")

    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=DATASETS)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    project_root = find_project_root()
    out_root = project_root / "robustness" / "gnn_graph_qwen_v2"
    out_root.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Step 10: Build PyG hetero graphs for Cranfield Qwen-v2 GNN detector")
    print("=" * 88)
    print(f"project root: {project_root}")
    print(f"kg root:      {project_root / 'robustness' / 'kg_qwen_v2'}")
    print(f"emb root:     {project_root / 'robustness' / 'embeddings_qwen_v2'}")
    print(f"output root:  {out_root}")
    print(f"datasets:     {args.datasets}")
    print(f"overwrite:    {args.overwrite}")
    print("-" * 88)

    summaries = []
    for ds in args.datasets:
        print(f"\nDataset: {ds}")
        print("-" * 88)
        s = build_one_dataset(project_root, ds, overwrite=args.overwrite)
        summaries.append(s)
        print(
            f"  [OK] nodes={s['num_nodes_total']}, edges={s['num_edges_total']}, "
            f"edge_types={s['num_edge_types']}, chunks={s['num_chunks']}, "
            f"clean={s['num_clean_chunks']}, poison={s['num_poison_chunks']}, "
            f"feat_dim={s['chunk_feature_dim']}"
        )
        print(f"       split={s['split_stats']}")
        print(f"       out={s['pyg_graph']}")

    write_json(summaries, out_root / "gnn_graph_summary_all.json")
    csv_rows = []
    for s in summaries:
        row = {
            "dataset_name": s["dataset_name"],
            "num_nodes_total": s["num_nodes_total"],
            "num_edges_total": s["num_edges_total"],
            "num_edge_types": s["num_edge_types"],
            "num_chunks": s["num_chunks"],
            "num_clean_chunks": s["num_clean_chunks"],
            "num_poison_chunks": s["num_poison_chunks"],
            "poison_rate": f"{s['poison_rate']:.6f}",
            "chunk_feature_dim": s["chunk_feature_dim"],
            "train_total": s["split_stats"]["train"]["total"],
            "train_clean": s["split_stats"]["train"]["clean"],
            "train_poison": s["split_stats"]["train"]["poison"],
            "val_total": s["split_stats"]["val"]["total"],
            "val_clean": s["split_stats"]["val"]["clean"],
            "val_poison": s["split_stats"]["val"]["poison"],
            "test_total": s["split_stats"]["test"]["total"],
            "test_clean": s["split_stats"]["test"]["clean"],
            "test_poison": s["split_stats"]["test"]["poison"],
            "pyg_graph": s["pyg_graph"],
        }
        csv_rows.append(row)
    write_csv_dict(csv_rows, out_root / "gnn_graph_summary_all.csv")

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 PyG graph construction finished successfully.")
    print("=" * 88)
    for s in summaries:
        print(
            f"{s['dataset_name']}: nodes={s['num_nodes_total']}, edges={s['num_edges_total']}, "
            f"chunks={s['num_chunks']}, clean={s['num_clean_chunks']}, poison={s['num_poison_chunks']}"
        )
    print("-" * 88)
    print(f"summary json: {out_root / 'gnn_graph_summary_all.json'}")
    print(f"summary csv:  {out_root / 'gnn_graph_summary_all.csv'}")
    print("\nNext step:")
    print("  python robustness\\11_train_gnn_detector_qwen_v2.py")


if __name__ == "__main__":
    main()
