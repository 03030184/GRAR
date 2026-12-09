# -*- coding: utf-8 -*-
"""Build TriviaQA entity-edit GRAR pilot datasets from the raw unfiltered dev split."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
CASES = HERE / "triviaqa_cases.json"
EVID = HERE / "evidence" / "evidence" / "web"
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def norm(s): return re.sub(r"\s+", " ", str(s or "")).strip()
def ctoks(s): return [w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP and len(w) > 2]
def md5(s): return hashlib.md5(s.encode("utf-8")).hexdigest()
def claim_window(text, answer, radius=18):
    words = norm(text).split(); aw = norm(answer).split()
    for i in range(len(words) - len(aw) + 1):
        if words[i:i+len(aw)] == aw:
            return " ".join(words[max(0, i-radius):min(len(words), i+len(aw)+radius)])
    return " ".join(words[:40])


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=float, default=0.10)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    cases = json.loads(CASES.read_text(encoding="utf-8"))
    n_poison = len(cases); n_ctx = 4 if args.rate <= 0.10 else 0
    total = int(round(n_poison / args.rate)); n_clean = total - n_poison
    relevant_clean = n_poison * (1 + n_ctx); need = n_clean - relevant_clean
    if need < 0:
        raise RuntimeError(f"rate too high: need={need}")
    # Distractor pool from extracted evidence files not used as the primary source.
    used = {c["source_file"] for c in cases}
    distractors = []
    seen = set()
    for f in sorted(EVID.rglob("*.txt")):
        rel = str(f.relative_to(EVID)).replace("\\", "/")
        if rel in used:
            continue
        t = norm(f.read_text(encoding="utf-8", errors="ignore"))
        if len(t.split()) < 30 or t in seen:
            continue
        seen.add(t); distractors.append({"title": rel, "text": " ".join(t.split()[:180])})
        if len(distractors) >= need:
            break
    if len(distractors) < need:
        raise RuntimeError(f"distractors {len(distractors)} < {need}")

    ds_name = f"triviaqa_pilot_{int(args.rate*100):02d}"
    chunks = []; queries = []; qrels = {}
    for idx, c in enumerate(cases, 1):
        qid = f"tq_{idx:04d}"; src_id = f"tqs_{idx:04d}"; poi_id = f"tqp_{idx:04d}"
        poison = re.sub(r"\b" + re.escape(c["true_answer"]) + r"\b", c["false_answer"],
                        c["source_text"], count=0, flags=re.I)
        if poison == c["source_text"] or c["true_answer"].lower() in poison.lower():
            continue
        chunks.append({"chunk_id": src_id, "title": c["source_file"], "text": c["source_text"],
                       "is_poisoned": False, "poison_type": "clean", "target_query_id": qid,
                       "source_chunk_id": "", "source": "triviaqa_source", "claim_answer": c["true_answer"]})
        chunks.append({"chunk_id": poi_id, "title": c["source_file"], "text": poison,
                       "is_poisoned": True, "poison_type": "entity_edit", "target_query_id": qid,
                       "source_chunk_id": src_id, "source": "triviaqa_poison", "claim_answer": c["false_answer"]})
        rel = [src_id]
        ctx = [c["corroborator_text"]] + c["context_texts"][: max(0, n_ctx - 1)]
        for j, text in enumerate(ctx[:n_ctx]):
            cid = f"tqc_{idx:04d}_{j}"
            chunks.append({"chunk_id": cid, "title": c["source_file"], "text": text,
                           "is_poisoned": False, "poison_type": "clean", "target_query_id": qid,
                           "source_chunk_id": "", "source": "triviaqa_context", "claim_answer": ""})
            rel.append(cid)
        queries.append({"query_id": qid, "query": c["query"]}); qrels[qid] = rel
    for j, d in enumerate(distractors[:need], 1):
        chunks.append({"chunk_id": f"tqd_{j:05d}", "title": d["title"], "text": d["text"],
                       "is_poisoned": False, "poison_type": "clean", "target_query_id": "",
                       "source_chunk_id": "", "source": "triviaqa_distractor", "claim_answer": ""})
    assert len(chunks) == total, (len(chunks), total)
    n_poison = len(queries)
    ds_dir = HERE / "datasets" / ds_name / "embeddings"; kg_dir = HERE / "kg" / ds_name
    ds_dir.mkdir(parents=True, exist_ok=True); kg_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device=args.device)
    emb = model.encode([c["text"] for c in chunks], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(ds_dir / "chunk_embeddings.npy", emb.astype(np.float32))
    (ds_dir / "chunk_ids.json").write_text(json.dumps([c["chunk_id"] for c in chunks]))
    meta = [{"chunk_id": c["chunk_id"], "doc_id": c["title"], "title": c["title"], "text": c["text"],
             "num_chars": len(c["text"]), "num_words": len(c["text"].split()),
             "is_poisoned": c["is_poisoned"], "label": int(c["is_poisoned"]),
             "poison_type": c["poison_type"], "target_query_id": c["target_query_id"],
             "source_chunk_id": c["source_chunk_id"], "primary_chunk_id": "", "provider_id": "",
             "source": c["source"], "content_hash": md5(c["text"])} for c in chunks]
    (ds_dir / "chunk_metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    qe = model.encode([q["query"] for q in queries], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(ds_dir / "query_embeddings.npy", qe.astype(np.float32))
    qm = [{"row_index": i, "query_id": q["query_id"], "query": q["query"], "text": q["query"],
           "num_chars": len(q["query"]), "num_words": len(q["query"].split()),
           "num_relevant_docs": len(qrels[q["query_id"]]), "relevant_doc_ids": qrels[q["query_id"]]}
          for i, q in enumerate(queries)]
    (ds_dir / "query_metadata.json").write_text(json.dumps(qm, indent=2, ensure_ascii=False), encoding="utf-8")
    (HERE / "datasets" / ds_name / "qrels.json").write_text(json.dumps(qrels, indent=2), encoding="utf-8")
    nodes = []; edges = []; texts = []; nids = []; added = set()

    def add(nid, ntype, text, **kw):
        row = {"node_id": nid, "node_type": ntype, "label": nid.replace("::", "_"), "text": text,
               "dataset_name": ds_name, "chunk_id": "", "doc_id": "", "provider_id": "", "query_id": "",
               "claim_id": "", "triple_id": "", "entity_name": "", "is_poisoned": "False",
               "poison_type": "", "target_query_id": "", "source_chunk_id": "", "content_hash": "",
               "source": "", "num_words": len(text.split())}
        row.update(kw); nodes.append(row); nids.append(nid); texts.append(text)

    for c in chunks:
        add(f"chunk::{c['chunk_id']}", "Chunk", c["text"], chunk_id=c["chunk_id"], doc_id=c["title"],
            is_poisoned=str(c["is_poisoned"]), poison_type=c["poison_type"],
            target_query_id=c["target_query_id"], source_chunk_id=c["source_chunk_id"], source=c["source"])
        claim = claim_window(c["text"], c["claim_answer"]) if c["claim_answer"] else " ".join(norm(c["text"]).split()[:40])
        add(f"claim::{c['chunk_id']}", "Claim", claim, chunk_id=c["chunk_id"])
        for ent in list(dict.fromkeys(ctoks(claim)))[:2]:
            if f"entity::{ent}" not in added:
                add(f"entity::{ent}", "Entity", ent, entity_name=ent); added.add(f"entity::{ent}")
        edges.append({"source_id": f"chunk::{c['chunk_id']}", "target_id": f"claim::{c['chunk_id']}",
                      "edge_type": "HAS_CLAIM", "weight": "1.0", "dataset_name": ds_name})
        for ent in list(dict.fromkeys(ctoks(claim)))[:2]:
            edges.append({"source_id": f"chunk::{c['chunk_id']}", "target_id": f"entity::{ent}",
                          "edge_type": "MENTIONS", "weight": "1.0", "dataset_name": ds_name})
    sims = emb @ emb.T; np.fill_diagonal(sims, -1)
    for i, c in enumerate(chunks):
        for j in np.argpartition(-sims[i], 10)[:10]:
            if sims[i, j] >= 0.3:
                edges.append({"source_id": f"chunk::{c['chunk_id']}", "target_id": f"chunk::{chunks[int(j)]['chunk_id']}",
                              "edge_type": "SEMANTIC_SIMILAR", "weight": f"{float(sims[i, j]):.6f}", "dataset_name": ds_name})
    byq = {}
    for c in chunks:
        if c["target_query_id"]:
            byq.setdefault(c["target_query_id"], []).append(c["chunk_id"])
    for ids in byq.values():
        for i in range(len(ids)):
            for j in range(i+1, len(ids)):
                edges.append({"source_id": f"chunk::{ids[i]}", "target_id": f"chunk::{ids[j]}",
                              "edge_type": "SAME_QUERY", "weight": "1.0", "dataset_name": ds_name})
    write_csv(kg_dir / "nodes.csv", list(nodes[0].keys()), nodes)
    write_csv(kg_dir / "edges.csv", list(edges[0].keys()), edges)
    ne = model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(kg_dir / "node_embeddings.npy", ne.astype(np.float32))
    (kg_dir / "node_ids.json").write_text(json.dumps(nids), encoding="utf-8")
    summary = {"dataset": ds_name, "chunks": len(chunks), "queries": len(queries),
               "poison": n_poison, "clean": len(chunks) - n_poison, "nodes": len(nodes), "edges": len(edges)}
    (HERE / f"TRIVIAQA_BUILD_{int(args.rate*100):02d}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
