# -*- coding: utf-8 -*-
"""Build leakage-controlled Cranfield KGs for the R-GCN audit.

Controls:
  qrels_free   : drop RELEVANT_TO / REV_RELEVANT_TO only.
  text_struct  : drop qrels, retrieval-behavior edges, and provider uploads;
                 keep text-derived structure (MENTIONS, claims/triples/entities,
                 document containment).
  semantic_knn : chunk-only graph with kNN cosine edges over chunk embeddings;
                 no qrels, providers, retrieval edges, claims, or triples.

The output KGs are consumed by process_cranfield_controls.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[5]
KG_ROOT = PROJECT_ROOT / "robustness" / "kg_qwen_v2"
EMB_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
OUT_ROOT = Path(__file__).resolve().parent / "cranfield_controls"
RATES = ["poison_rate_01", "poison_rate_05", "poison_rate_10", "poison_rate_20", "poison_rate_30"]

QRELS = {"RELEVANT_TO", "REV_RELEVANT_TO"}
RETRIEVAL = {"RETRIEVES", "REV_RETRIEVES", "CO_RETRIEVED_WITH", "REV_CO_RETRIEVED_WITH"}
PROVIDER = {"UPLOADS", "REV_UPLOADS"}
CONSTRUCTION = {"TARGETS_POISON", "REV_TARGETS_POISON", "SOURCE_CONFLICT", "REV_SOURCE_CONFLICT",
                "SOURCE_RELATED", "REV_SOURCE_RELATED"}

TEXT_STRUCT_DROP = QRELS | RETRIEVAL | PROVIDER | CONSTRUCTION


def read_csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_filtered(rate: str, name: str, drop: set[str]) -> None:
    src = KG_ROOT / rate
    dst = OUT_ROOT / f"kg_{name}" / rate
    dst.mkdir(parents=True, exist_ok=True)
    nf, nrows = read_csv(src / "nodes.csv")
    write_csv(dst / "nodes.csv", nf, nrows)
    ef, erows = read_csv(src / "edges.csv")
    kept = [e for e in erows if e.get("edge_type") not in drop]
    write_csv(dst / "edges.csv", ef, kept)
    print(f"{name:12s} {rate}: edges {len(erows)} -> {len(kept)} (dropped {len(erows)-len(kept)})")


def build_semantic_knn(rate: str, k: int, min_cos: float) -> None:
    src = KG_ROOT / rate
    dst = OUT_ROOT / "kg_semantic_knn" / rate
    dst.mkdir(parents=True, exist_ok=True)

    nf, nrows = read_csv(src / "nodes.csv")
    chunks = [r for r in nrows if r.get("node_type") == "Chunk"]
    write_csv(dst / "nodes.csv", nf, chunks)

    meta_path = EMB_ROOT / rate / "embeddings" / "chunk_metadata.json"
    emb_path = EMB_ROOT / rate / "embeddings" / "chunk_embeddings.npy"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    emb = np.load(emb_path).astype(np.float32)
    id_to_row = {str(m.get("chunk_id", "")): i for i, m in enumerate(meta)}
    ids = [str(r.get("chunk_id", "")) for r in chunks]
    mat = np.stack([emb[id_to_row[c]] for c in ids])
    mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)

    sim = mat @ mat.T
    np.fill_diagonal(sim, -1.0)
    n = len(ids)
    pairs: dict[tuple[int, int], float] = {}
    for i in range(n):
        nn = np.argpartition(-sim[i], k)[:k]
        for j in nn:
            if sim[i, j] >= min_cos:
                a, b = (i, int(j)) if i < j else (int(j), i)
                pairs[(a, b)] = max(pairs.get((a, b), -1.0), float(sim[i, j]))

    ef, _ = read_csv(src / "edges.csv")
    edge_fields = ef
    erows = []
    for (a, b), w in sorted(pairs.items()):
        erows.append({
            "source_id": f"chunk::{ids[a]}" if not ids[a].startswith("chunk::") else ids[a],
            "target_id": f"chunk::{ids[b]}" if not ids[b].startswith("chunk::") else ids[b],
            "edge_type": "SEMANTIC_SIMILAR",
            "weight": f"{w:.6f}",
            "dataset_name": rate,
            "similarity": f"{w:.6f}",
        })
        erows.append({
            "source_id": erows[-1]["target_id"],
            "target_id": erows[-1]["source_id"],
            "edge_type": "SEMANTIC_SIMILAR",
            "weight": f"{w:.6f}",
            "dataset_name": rate,
            "similarity": f"{w:.6f}",
        })
    write_csv(dst / "edges.csv", edge_fields, erows)
    print(f"semantic_knn {rate}: chunks {n}, pairs {len(pairs)}, directed edges {len(erows)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rates", nargs="*", default=RATES)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--min_cos", type=float, default=0.35)
    args = p.parse_args()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    for rate in args.rates:
        write_filtered(rate, "qrels_free", QRELS)
        write_filtered(rate, "text_struct", TEXT_STRUCT_DROP)
        build_semantic_knn(rate, args.k, args.min_cos)


if __name__ == "__main__":
    main()
