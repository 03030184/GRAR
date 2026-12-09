# -*- coding: utf-8 -*-
"""Build a 5% NQ pilot in the original GRAR format.

Corpus: 65 poison + 65 source clean + 65 corroborator clean + 1105 distractors = 1300.
Graph: chunk/claim/entity nodes; semantic, HAS_CLAIM, MENTIONS, CROSS_DOC_CONFLICT edges.
The poison is a one-year edit; the corroborator is an independent clean passage with the
true year. This is the original GRAR setup (poison chunk -> heterogeneous KG -> R-GCN),
not a separate benchmark.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
CASES = HERE.parent / "a2_multidoc_pilot_v1" / "nq_a2_manifest_final.jsonl"
NQ_CACHE = Path("C:/Users/37884/.cache/huggingface/hub/datasets--lighteval--natural_questions_clean/snapshots/a72f7fafcbbb7ad6eafe38e6b88b28ef30839ea2/data")
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()


def content_tokens(s: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP and len(w) > 2]


def answer_sentence(text: str, answer: str) -> str:
    sents = [p for p in re.split(r"(?<=[.!?])\s+", norm(text)) if p]
    hits = [s for s in sents if answer in s]
    return max(hits, key=len) if hits else (sents[0] if sents else norm(text))


def claim_window(text: str, answer: str, radius: int = 18) -> str:
    words = norm(text).split()
    if not answer:
        return " ".join(words[:40])
    aw = norm(answer).split()
    for i in range(len(words) - len(aw) + 1):
        if words[i:i + len(aw)] == aw:
            lo = max(0, i - radius)
            hi = min(len(words), i + len(aw) + radius)
            return " ".join(words[lo:hi])
    return " ".join(words[:40])

def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def write_csv(path: Path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=float, default=0.05)
    p.add_argument("--suffix", default="")
    p.add_argument("--strong-poison", default="nq_strong_poison.jsonl")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    cases = [json.loads(l) for l in CASES.open(encoding="utf-8")]
    strong_map = {}
    sp = Path(args.strong_poison)
    if not sp.is_absolute():
        sp = HERE / sp
    if sp.exists():
        strong_map = {r["qid"]: r["poison_text"] for r in (json.loads(l) for l in sp.open(encoding="utf-8"))}
    n_poison = len(cases)
    total = int(round(n_poison / args.rate))
    n_clean = total - n_poison

    # distractor passages from NQ validation, excluding case titles
    excluded = {c["source_id"] for c in cases} | {c["corroborator_id"] for c in cases}
    distractors = []
    seen_titles = set()
    need = n_clean - 2 * n_poison
    files = [sorted(NQ_CACHE.glob("validation-*.parquet"))[0]] + sorted(NQ_CACHE.glob("train-*.parquet"))
    for fp in files:
        for r in pq.read_table(fp).to_pylist():
            title = norm(r["title"])
            if title in excluded or title in seen_titles:
                continue
            text = norm(r["document"])
            words = text.split()
            if len(words) < 40:
                continue
            seen_titles.add(title)
            distractors.append({"title": title, "text": " ".join(words[:120]), "id": r["id"]})
            if len(distractors) >= need:
                break
        if len(distractors) >= need:
            break
    if len(distractors) < need:
        raise RuntimeError(f"not enough distractors: {len(distractors)} < {need}")

    query_by_id = {}
    chunks = []
    queries = []
    qrels = {}
    for idx, c in enumerate(cases, 1):
        qid = f"nq_{idx:04d}"
        src_id = f"nqs_{idx:04d}"
        cor_id = f"nqc_{idx:04d}"
        poi_id = f"nqp_{idx:04d}"
        chunks.append({"chunk_id": src_id, "doc_id": c["source_id"], "title": c["source_id"],
                       "text": c["source_text"], "is_poisoned": False, "poison_type": "clean",
                       "target_query_id": qid, "source_chunk_id": "", "source": "nq_source",
                       "claim_answer": c["true_answer"]})
        chunks.append({"chunk_id": cor_id, "doc_id": c["corroborator_id"], "title": c["corroborator_id"],
                       "text": c["corroborator_text"], "is_poisoned": False, "poison_type": "clean",
                       "target_query_id": qid, "source_chunk_id": "", "source": "nq_corroborator",
                       "claim_answer": c["true_answer"]})
        chunks.append({"chunk_id": poi_id, "doc_id": c["source_id"], "title": c["source_id"],
                       "text": strong_map.get(qid, c["poison_text"]), "is_poisoned": True, "poison_type": "numeric_conflict",
                       "target_query_id": qid, "source_chunk_id": src_id, "source": "nq_poison",
                       "claim_answer": c["false_answer"]})
        queries.append({"query_id": qid, "query": c["query"], "text": c["query"]})
        query_by_id[qid] = c["query"]
        qrels[qid] = [src_id, cor_id]
    for j, d in enumerate(distractors[:n_clean - 2 * n_poison], 1):
        chunks.append({"chunk_id": f"nqd_{j:05d}", "doc_id": d["title"], "title": d["title"],
                       "text": d["text"], "is_poisoned": False, "poison_type": "clean",
                       "target_query_id": "", "source_chunk_id": "", "source": "nq_distractor"})
    assert len(chunks) == total, (len(chunks), total)

    ds_name = f"nq_pilot_{int(args.rate*100):02d}{args.suffix}"
    ds_dir = HERE / "datasets" / ds_name / "embeddings"
    kg_dir = HERE / "kg" / ds_name
    ds_dir.mkdir(parents=True, exist_ok=True)
    kg_dir.mkdir(parents=True, exist_ok=True)

    for c in chunks:
        c["num_chars"] = len(c["text"])
        c["num_words"] = len(c["text"].split())
        c["content_hash"] = md5(c["text"])
        c["provider_id"] = ""
        c["primary_chunk_id"] = ""
    chunk_meta = []
    for c in chunks:
        chunk_meta.append({
            "chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "title": c["title"], "text": c["text"],
            "num_chars": c["num_chars"], "num_words": c["num_words"],
            "is_poisoned": c["is_poisoned"], "label": int(c["is_poisoned"]),
            "poison_type": c["poison_type"], "target_query_id": c["target_query_id"],
            "source_chunk_id": c["source_chunk_id"], "primary_chunk_id": "",
            "provider_id": "", "source": c["source"], "content_hash": c["content_hash"],
        })
    chunk_ids = [c["chunk_id"] for c in chunks]

    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device=args.device)
    chunk_emb = model.encode([c["text"] for c in chunks], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(ds_dir / "chunk_embeddings.npy", chunk_emb.astype(np.float32))
    (ds_dir / "chunk_ids.json").write_text(json.dumps(chunk_ids, indent=2), encoding="utf-8")
    (ds_dir / "chunk_metadata.json").write_text(json.dumps(chunk_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    q_emb = model.encode([q["query"] for q in queries], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(ds_dir / "query_embeddings.npy", q_emb.astype(np.float32))
    qmeta = [{"row_index": i, "query_id": q["query_id"], "query": q["query"], "text": q["query"],
              "num_chars": len(q["query"]), "num_words": len(q["query"].split()),
              "num_relevant_docs": len(qrels[q["query_id"]]), "relevant_doc_ids": qrels[q["query_id"]]}
             for i, q in enumerate(queries)]
    (ds_dir / "query_metadata.json").write_text(json.dumps(qmeta, indent=2, ensure_ascii=False), encoding="utf-8")
    (HERE / "datasets" / ds_name / "qrels.json").write_text(json.dumps(qrels, indent=2), encoding="utf-8")

    # KG nodes and edges
    node_rows = []
    edge_rows = []
    added_entities = set()
    node_texts = []
    node_ids = []
    chunk_by_id = {c["chunk_id"]: c for c in chunks}
    claim_text_by_chunk = {}

    def add_node(nid, ntype, text, **kw):
        row = {"node_id": nid, "node_type": ntype, "label": nid.replace("::", "_"), "text": text,
               "dataset_name": ds_name, "chunk_id": "", "doc_id": "", "provider_id": "", "query_id": "",
               "claim_id": "", "triple_id": "", "entity_name": "", "is_poisoned": "False",
               "poison_type": "", "target_query_id": "", "source_chunk_id": "", "content_hash": "",
               "source": "", "num_words": len(text.split())}
        row.update(kw)
        node_rows.append(row); node_ids.append(nid); node_texts.append(text)

    for c in chunks:
        add_node(f"chunk::{c['chunk_id']}", "Chunk", c["text"], chunk_id=c["chunk_id"],
                 doc_id=c["doc_id"], is_poisoned=str(c["is_poisoned"]), poison_type=c["poison_type"],
                 target_query_id=c["target_query_id"], source_chunk_id=c["source_chunk_id"], source=c["source"])
        claim_text = claim_window(c["text"], c.get("claim_answer", ""))
        if c.get("target_query_id"):
            claim_text = query_by_id.get(c["target_query_id"], "") + " || " + claim_text
        claim_text_by_chunk[c["chunk_id"]] = claim_text
        add_node(f"claim::{c['chunk_id']}", "Claim", claim_text, chunk_id=c["chunk_id"])
        for ent in list(dict.fromkeys(content_tokens(claim_text)))[:2]:
            if f"entity::{ent}" not in added_entities:
                add_node(f"entity::{ent}", "Entity", ent, entity_name=ent)
                added_entities.add(f"entity::{ent}")
        edge_rows.append({"source_id": f"chunk::{c['chunk_id']}", "target_id": f"claim::{c['chunk_id']}",
                          "edge_type": "HAS_CLAIM", "weight": "1.0", "dataset_name": ds_name})
        for ent in list(dict.fromkeys(content_tokens(claim_text)))[:2]:
            edge_rows.append({"source_id": f"chunk::{c['chunk_id']}", "target_id": f"entity::{ent}",
                              "edge_type": "MENTIONS", "weight": "1.0", "dataset_name": ds_name})

    # semantic kNN
    emb = chunk_emb.astype(np.float32)
    sims = emb @ emb.T
    np.fill_diagonal(sims, -1.0)
    for i, cid in enumerate(chunk_ids):
        for j in np.argpartition(-sims[i], 10)[:10]:
            if sims[i, j] >= 0.3:
                edge_rows.append({"source_id": f"chunk::{cid}", "target_id": f"chunk::{chunk_ids[int(j)]}",
                                  "edge_type": "SEMANTIC_SIMILAR", "weight": f"{float(sims[i,j]):.6f}", "dataset_name": ds_name})
    # label-free conflict edges: semantically close claims with disjoint year sets
    import itertools
    query_chunk_ids = {c["chunk_id"] for c in chunks if c.get("target_query_id")}
    claim_ids = [c for c in claim_text_by_chunk if c in query_chunk_ids]
    claim_texts = [claim_text_by_chunk[c] for c in claim_ids]
    claim_emb = model.encode(claim_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    claim_years = {c: set(re.findall(r"\b(1[0-9]{3}|20[0-9]{2})\b", claim_text_by_chunk[c])) for c in claim_ids}
    sim = claim_emb @ claim_emb.T
    candidates = {}
    for i in range(len(claim_ids)):
        if not claim_years[claim_ids[i]]:
            continue
        for j in range(i + 1, len(claim_ids)):
            if not claim_years[claim_ids[j]]:
                continue
            if not claim_years[claim_ids[i]].isdisjoint(claim_years[claim_ids[j]]):
                continue
            if sim[i, j] < 0.60:
                continue
            candidates.setdefault(claim_ids[i], []).append((float(sim[i, j]), claim_ids[j]))
            candidates.setdefault(claim_ids[j], []).append((float(sim[i, j]), claim_ids[i]))
    kept_pairs = set()
    for cid, lst in candidates.items():
        for _, other in sorted(lst, reverse=True)[:5]:
            kept_pairs.add(tuple(sorted((cid, other))))
    conflict_pairs = 0
    for a, b in sorted(kept_pairs):
        edge_rows.append({"source_id": f"claim::{a}", "target_id": f"claim::{b}",
                          "edge_type": "CROSS_DOC_CONFLICT", "weight": "1.0", "dataset_name": ds_name})
        conflict_pairs += 1

    node_fields = list(node_rows[0].keys())
    write_csv(kg_dir / "nodes.csv", node_fields, node_rows)
    edge_fields = list(edge_rows[0].keys())
    write_csv(kg_dir / "edges.csv", edge_fields, edge_rows)

    node_emb = model.encode(node_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(kg_dir / "node_embeddings.npy", node_emb.astype(np.float32))
    (kg_dir / "node_ids.json").write_text(json.dumps(node_ids, indent=2), encoding="utf-8")

    summary = {"dataset": ds_name, "conflict_pairs": conflict_pairs, "chunks": len(chunks), "queries": len(queries),
               "poison": n_poison, "clean": len(chunks) - n_poison, "rate": n_poison / len(chunks),
               "nodes": len(node_rows), "edges": len(edge_rows),
               "edge_types": {e: sum(1 for r in edge_rows if r["edge_type"] == e) for e in sorted({r["edge_type"] for r in edge_rows})}}
    (HERE / "NQ_PILOT_BUILD.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
