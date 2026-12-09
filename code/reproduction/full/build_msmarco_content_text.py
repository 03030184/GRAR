# -*- coding: utf-8 -*-
"""Build a fair MS MARCO content graph with claim/triple/entity TEXT.

Graph:
  - chunk-chunk SEMANTIC_SIMILAR edges (content)
  - exactly one HAS_CLAIM and one HAS_TRIPLE per chunk (degree-matched)
  - up to K MENTIONS edges per chunk, matched by entity-name substring in chunk text
  - no provider, document, query, candidate, target, conflict, or poison-construction edges

Node features:
  - MiniLM embedding of each node's text (chunk/claim/triple/entity)
  - no non-chunk node has only type/degree features anymore

Outputs per rate:
  kg_content_text/{rate}/nodes.csv, edges.csv, metadata.json
  kg_content_text/{rate}/node_embeddings.npy, node_ids.json
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

SRC_ROOT = Path("E:/GraphRAG_MSMARCO_5K/robustness/kg_qwen_v2")
OUT_ROOT = Path(__file__).resolve().parent / "msmarco" / "kg_content_text"
RATES = ["poison_rate_01", "poison_rate_05", "poison_rate_10", "poison_rate_20", "poison_rate_30"]
KEEP_NODE_TYPES = {"Chunk", "Claim", "Triple", "Entity"}


def read_csv(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames or []), list(r)


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def node_text(row: dict) -> str:
    t = row.get("text") or row.get("entity_name") or row.get("label") or ""
    return str(t).strip()


def build_one(rate: str, model: SentenceTransformer, k_entities: int) -> dict:
    src = SRC_ROOT / rate
    dst = OUT_ROOT / rate
    nf, nrows = read_csv(src / "nodes.csv")
    ef, erows = read_csv(src / "edges.csv")

    by_id = {r["node_id"]: r for r in nrows}
    chunks = [r for r in nrows if r.get("node_type") == "Chunk"]
    chunk_ids = {r["node_id"] for r in chunks}
    entities = [r for r in nrows if r.get("node_type") == "Entity"]
    entity_ids = {r["node_id"] for r in entities}
    entity_names = [(r["node_id"], norm(r.get("entity_name") or r.get("text") or "")) for r in entities]

    # chunk -> claims/triples (source side in the original KG)
    chunk_claims = defaultdict(list)
    chunk_triples = defaultdict(list)
    semantic = []
    for e in erows:
        et = e.get("edge_type", "")
        s, t = e.get("source_id", ""), e.get("target_id", "")
        if et == "HAS_CLAIM" and s in chunk_ids:
            chunk_claims[s].append(t)
        elif et == "HAS_TRIPLE" and s in chunk_ids:
            chunk_triples[s].append(t)
        elif et == "SEMANTIC_SIMILAR" and s in chunk_ids and t in chunk_ids:
            semantic.append(e)

    # one claim/triple per chunk, deterministic by sorted node id
    keep_claims, keep_triples = set(), set()
    new_edges = []
    for c in chunks:
        cid = c["node_id"]
        for et, pool, keep in (("HAS_CLAIM", chunk_claims[cid], keep_claims),
                               ("HAS_TRIPLE", chunk_triples[cid], keep_triples)):
            vals = sorted(set(v for v in pool if v in by_id))
            if vals:
                v = vals[0]
                keep.add(v)
                new_edges.append({"source_id": cid, "target_id": v, "edge_type": et,
                                  "weight": "1.0", "dataset_name": rate})
    new_edges.extend(semantic)

    # entity mentions: substring match, longest K per chunk
    keep_entities = set()
    missing = 0
    for c in chunks:
        text = norm(c.get("text", ""))
        cands = [(nid, name) for nid, name in entity_names if len(name) >= 3 and name in text]
        cands.sort(key=lambda x: (-len(x[1]), x[0]))
        chosen = cands[:k_entities]
        if not chosen:
            missing += 1
        for nid, _ in chosen:
            keep_entities.add(nid)
            new_edges.append({"source_id": c["node_id"], "target_id": nid, "edge_type": "MENTIONS",
                              "weight": "1.0", "dataset_name": rate})

    keep_nodes = chunk_ids | keep_claims | keep_triples | keep_entities
    out_nodes = [r for r in nrows if r["node_id"] in keep_nodes]
    out_edges = new_edges
    write_csv(dst / "nodes.csv", nf, out_nodes)
    write_csv(dst / "edges.csv", ef, out_edges)

    # text embeddings for every kept node
    texts = [node_text(r) for r in out_nodes]
    emb = model.encode(texts, batch_size=64, normalize_embeddings=True,
                       show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    np.save(dst / "node_embeddings.npy", emb)
    (dst / "node_ids.json").write_text(json.dumps([r["node_id"] for r in out_nodes], indent=2), encoding="utf-8")

    meta = {
        "rate": rate,
        "num_nodes": len(out_nodes),
        "num_chunks": len(chunks),
        "num_claims_kept": len(keep_claims),
        "num_triples_kept": len(keep_triples),
        "num_entities_kept": len(keep_entities),
        "num_edges": len(out_edges),
        "num_chunks_without_entity": missing,
        "edge_types": {et: sum(1 for e in out_edges if e["edge_type"] == et)
                       for et in sorted({e["edge_type"] for e in out_edges})},
        "embedding_dim": int(emb.shape[1]),
        "entity_k": k_entities,
    }
    (dst / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)
    return meta


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rates", nargs="*", default=RATES)
    p.add_argument("--k_entities", type=int, default=3)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                local_files_only=True, device=args.device)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    metas = []
    for rate in args.rates:
        print(f"=== {rate} ===")
        metas.append(build_one(rate, model, args.k_entities))
    (OUT_ROOT / "all_metadata.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
