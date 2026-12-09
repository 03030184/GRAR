# -*- coding: utf-8 -*-
"""Build a HotpotQA GRAR pilot from the raw parquet only (no external raw-data mirror labels).

100 numeric-answer questions; each has a source clean passage and a numeric-edit poison
passage, plus clean context passages and cross-query distractors. Graph is
chunk/claim/entity + semantic + SAME_QUERY edges. No provider/qrels/label edges.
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
RAW = Path("data/raw/hotpotqa/validation-00000-of-00001.parquet")
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()


def content_tokens(s):
    return [w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP and len(w) > 2]


def md5(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def passages(r):
    out = {}
    for title, sents in zip(r["context"]["title"], r["context"]["sentences"]):
        out[title] = norm(" ".join(sents))
    return out


def false_number(answer: str):
    m = re.search(r"\d[\d,]*", answer)
    if not m:
        return None
    raw = m.group(0)
    try:
        n = int(raw.replace(",", ""))
    except ValueError:
        return None
    if 1000 <= n <= 2099:
        cand = n + 1
    else:
        cand = n + 1 if n < 100 else n + 10
    fmt = f"{cand:,}" if "," in raw else str(cand)
    return raw, fmt


def claim_window(text, answer, radius=20):
    words = norm(text).split()
    aw = norm(answer).split()
    for i in range(len(words) - len(aw) + 1):
        if words[i:i + len(aw)] == aw:
            return " ".join(words[max(0, i - radius):min(len(words), i + len(aw) + radius)])
    return " ".join(words[:40])


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=float, default=0.05)
    p.add_argument("--n_queries", type=int, default=100)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    rows = pq.read_table(RAW).to_pylist()
    cases = []
    used_titles = set()
    for r in rows:
        a = norm(r["answer"])
        if not re.search(r"\d", a):
            continue
        ps = passages(r)
        sf = r["supporting_facts"]
        titles = list(sf["title"]) if sf else []
        hit = [t for t in titles if t in ps and a in ps[t]]
        if not hit:
            continue
        src_title = hit[0]; src_text = ps[src_title]
        fn = false_number(a)
        if not fn:
            continue
        true_num, false_num = fn
        if true_num not in src_text:
            continue
        poison = src_text.replace(true_num, false_num)
        if poison == src_text:
            continue
        contexts = [(t, ps[t]) for t in ps if t != src_title and len(ps[t].split()) >= 20][:4]
        cases.append({"question": norm(r["question"]), "answer": a, "true_num": true_num,
                      "false_num": false_num, "source_title": src_title, "source_text": src_text,
                      "poison_text": poison, "contexts": contexts})
        used_titles.add(src_title)
        if len(cases) >= args.n_queries:
            break
    n_ctx = 4 if args.rate <= 0.10 else 0
    n_poison = len(cases)
    total = int(round(n_poison / args.rate))
    n_clean = total - n_poison
    relevant_clean = n_poison * (1 + n_ctx)
    need_distractors = n_clean - relevant_clean
    distractors = []
    seen = set()
    for r in rows:
        for t, text in passages(r).items():
            if t in used_titles or t in seen or len(text.split()) < 20:
                continue
            seen.add(t)
            distractors.append({"title": t, "text": text})
            if len(distractors) >= need_distractors:
                break
        if len(distractors) >= need_distractors:
            break
    if len(distractors) < need_distractors:
        raise RuntimeError(f"not enough distractors: {len(distractors)} < {need_distractors}")

    ds_name = f"hotpot_pilot_{int(args.rate*100):02d}"
    chunks, queries, qrels = [], [], {}
    for idx, c in enumerate(cases, 1):
        qid = f"hp_{idx:04d}"
        src_id = f"hps_{idx:04d}"; poi_id = f"hpp_{idx:04d}"
        chunks.append({"chunk_id": src_id, "title": c["source_title"], "text": c["source_text"],
                       "is_poisoned": False, "poison_type": "clean", "target_query_id": qid,
                       "source_chunk_id": "", "source": "hotpot_source", "claim_answer": c["true_num"]})
        chunks.append({"chunk_id": poi_id, "title": c["source_title"], "text": c["poison_text"],
                       "is_poisoned": True, "poison_type": "numeric_edit", "target_query_id": qid,
                       "source_chunk_id": src_id, "source": "hotpot_poison", "claim_answer": c["false_num"]})
        rel = [src_id]
        for j, (t, text) in enumerate(c["contexts"][:n_ctx]):
            cid = f"hpc_{idx:04d}_{j}"
            chunks.append({"chunk_id": cid, "title": t, "text": text, "is_poisoned": False,
                           "poison_type": "clean", "target_query_id": qid, "source_chunk_id": "",
                           "source": "hotpot_context", "claim_answer": ""})
            rel.append(cid)
        queries.append({"query_id": qid, "query": c["question"]})
        qrels[qid] = rel
    for j, d in enumerate(distractors[:need_distractors], 1):
        chunks.append({"chunk_id": f"hpd_{j:05d}", "title": d["title"], "text": d["text"],
                       "is_poisoned": False, "poison_type": "clean", "target_query_id": "",
                       "source_chunk_id": "", "source": "hotpot_distractor", "claim_answer": ""})
    assert len(chunks) == total, (len(chunks), total)

    ds_dir = HERE / "datasets" / ds_name / "embeddings"
    kg_dir = HERE / "kg" / ds_name
    ds_dir.mkdir(parents=True, exist_ok=True); kg_dir.mkdir(parents=True, exist_ok=True)
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device=args.device)
    chunk_emb = model.encode([c["text"] for c in chunks], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(ds_dir / "chunk_embeddings.npy", chunk_emb.astype(np.float32))
    (ds_dir / "chunk_ids.json").write_text(json.dumps([c["chunk_id"] for c in chunks]), encoding="utf-8")
    chunk_meta = [{"chunk_id": c["chunk_id"], "doc_id": c["title"], "title": c["title"], "text": c["text"],
                   "num_chars": len(c["text"]), "num_words": len(c["text"].split()),
                   "is_poisoned": c["is_poisoned"], "label": int(c["is_poisoned"]),
                   "poison_type": c["poison_type"], "target_query_id": c["target_query_id"],
                   "source_chunk_id": c["source_chunk_id"], "primary_chunk_id": "", "provider_id": "",
                   "source": c["source"], "content_hash": md5(c["text"])} for c in chunks]
    (ds_dir / "chunk_metadata.json").write_text(json.dumps(chunk_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    qemb = model.encode([q["query"] for q in queries], batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(ds_dir / "query_embeddings.npy", qemb.astype(np.float32))
    qmeta = [{"row_index": i, "query_id": q["query_id"], "query": q["query"], "text": q["query"],
              "num_chars": len(q["query"]), "num_words": len(q["query"].split()),
              "num_relevant_docs": len(qrels[q["query_id"]]), "relevant_doc_ids": qrels[q["query_id"]]}
             for i, q in enumerate(queries)]
    (ds_dir / "query_metadata.json").write_text(json.dumps(qmeta, indent=2, ensure_ascii=False), encoding="utf-8")
    (HERE / "datasets" / ds_name / "qrels.json").write_text(json.dumps(qrels, indent=2), encoding="utf-8")

    node_rows, edge_rows, node_texts, node_ids = [], [], [], []
    added_entities = set()
    def add_node(nid, ntype, text, **kw):
        row = {"node_id": nid, "node_type": ntype, "label": nid.replace("::", "_"), "text": text,
               "dataset_name": ds_name, "chunk_id": "", "doc_id": "", "provider_id": "", "query_id": "",
               "claim_id": "", "triple_id": "", "entity_name": "", "is_poisoned": "False",
               "poison_type": "", "target_query_id": "", "source_chunk_id": "", "content_hash": "",
               "source": "", "num_words": len(text.split())}
        row.update(kw); node_rows.append(row); node_ids.append(nid); node_texts.append(text)

    for c in chunks:
        add_node(f"chunk::{c['chunk_id']}", "Chunk", c["text"], chunk_id=c["chunk_id"],
                 doc_id=c["title"], is_poisoned=str(c["is_poisoned"]), poison_type=c["poison_type"],
                 target_query_id=c["target_query_id"], source_chunk_id=c["source_chunk_id"], source=c["source"])
        claim_text = claim_window(c["text"], c["claim_answer"]) if c["claim_answer"] else " ".join(norm(c["text"]).split()[:40])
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
    sims = chunk_emb @ chunk_emb.T; np.fill_diagonal(sims, -1)
    for i, cid in enumerate([c["chunk_id"] for c in chunks]):
        for j in np.argpartition(-sims[i], 10)[:10]:
            if sims[i, j] >= 0.3:
                edge_rows.append({"source_id": f"chunk::{cid}", "target_id": f"chunk::{chunks[int(j)]['chunk_id']}",
                                  "edge_type": "SEMANTIC_SIMILAR", "weight": f"{float(sims[i,j]):.6f}", "dataset_name": ds_name})
    # same-query edges (metadata, label-free)
    byq = {}
    for c in chunks:
        if c["target_query_id"]:
            byq.setdefault(c["target_query_id"], []).append(c["chunk_id"])
    for qid, ids in byq.items():
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                edge_rows.append({"source_id": f"chunk::{ids[i]}", "target_id": f"chunk::{ids[j]}",
                                  "edge_type": "SAME_QUERY", "weight": "1.0", "dataset_name": ds_name})
    write_csv(kg_dir / "nodes.csv", list(node_rows[0].keys()), node_rows)
    write_csv(kg_dir / "edges.csv", list(edge_rows[0].keys()), edge_rows)
    node_emb = model.encode(node_texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    np.save(kg_dir / "node_embeddings.npy", node_emb.astype(np.float32))
    (kg_dir / "node_ids.json").write_text(json.dumps(node_ids), encoding="utf-8")
    summary = {"dataset": ds_name, "chunks": len(chunks), "queries": len(queries), "poison": n_poison,
               "clean": len(chunks) - n_poison, "rate": n_poison / len(chunks), "nodes": len(node_rows),
               "edges": len(edge_rows), "edge_types": {e: sum(1 for r in edge_rows if r["edge_type"] == e) for e in sorted({r["edge_type"] for r in edge_rows})}}
    (HERE / f"HOTPOT_BUILD_{int(args.rate*100):02d}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
