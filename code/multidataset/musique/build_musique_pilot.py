# -*- coding: utf-8 -*-
"""MuSiQue cross-document GRAR pilot from the raw zip only."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

HERE = Path(__file__).resolve().parent
ZIP = Path("data/raw/musique/musique_data_v1.0.zip")
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def norm(s): return re.sub(r"\s+", " ", str(s or "")).strip()
def ctoks(s): return [w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP and len(w) > 2]
def md5(s): return hashlib.md5(s.encode("utf-8")).hexdigest()
def claim_window(text, answer, radius=18):
    words = norm(text).split(); aw = norm(answer).split()
    for i in range(len(words) - len(aw) + 1):
        if words[i:i+len(aw)] == aw:
            return " ".join(words[max(0,i-radius):min(len(words),i+len(aw)+radius)])
    return " ".join(words[:40])
def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def load_rows():
    with zipfile.ZipFile(ZIP) as z, z.open("data/musique_ans_v1.0_dev.jsonl") as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rate", type=float, default=0.05)
    p.add_argument("--n_queries", type=int, default=100)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    rows = load_rows()
    cases = []
    source_titles = set()
    for r in rows:
        ans = norm(r.get("answer", ""))
        if len(ans.split()) < 1 or len(ans) > 60:
            continue
        paras = r.get("paragraphs", [])
        hit = [x for x in paras if ans in norm(x.get("paragraph_text", "")) and len(norm(x.get("paragraph_text", "")).split()) >= 30]
        if not hit:
            continue
        src = hit[0]; src_text = norm(src["paragraph_text"])
        # false entity: another answer not present in source
        false = None
        for other in rows:
            cand = norm(other.get("answer", ""))
            if cand and cand != ans and cand not in src_text and len(cand.split()) <= 5:
                false = cand; break
        if not false:
            continue
        poison = src_text.replace(ans, false, 1)
        if poison == src_text or ans in poison:
            continue
        contexts = [x for x in paras if x is not src and len(norm(x.get("paragraph_text", "")).split()) >= 20][:4]
        cases.append({"question": norm(r["question"]), "answer": ans, "false": false,
                      "source_title": norm(src.get("title", "")), "source_text": src_text,
                      "poison_text": poison, "contexts": [(norm(x.get("title","")), norm(x["paragraph_text"])) for x in contexts]})
        source_titles.add(norm(src.get("title", "")))
        if len(cases) >= args.n_queries: break
    n_poison = len(cases); n_ctx = 4 if args.rate <= 0.10 else 0
    total = int(round(n_poison / args.rate)); n_clean = total - n_poison
    relevant_clean = n_poison * (1 + n_ctx); need = n_clean - relevant_clean
    distractors=[]; seen=set()
    for r in rows:
        for x in r.get("paragraphs", []):
            t=norm(x.get("title","")); text=norm(x.get("paragraph_text",""))
            if t in source_titles or t in seen or len(text.split()) < 20: continue
            seen.add(t); distractors.append({"title":t,"text":text})
            if len(distractors)>=need: break
        if len(distractors)>=need: break
    if len(distractors)<need: raise RuntimeError(f"distractors {len(distractors)} < {need}")
    ds_name=f"musique_pilot_{int(args.rate*100):02d}"
    chunks=[]; queries=[]; qrels={}
    for idx,c in enumerate(cases,1):
        qid=f"mq_{idx:04d}"; src_id=f"mqs_{idx:04d}"; poi_id=f"mqp_{idx:04d}"
        chunks.append({"chunk_id":src_id,"title":c["source_title"],"text":c["source_text"],"is_poisoned":False,"poison_type":"clean","target_query_id":qid,"source_chunk_id":"","source":"musique_source","claim_answer":c["answer"]})
        chunks.append({"chunk_id":poi_id,"title":c["source_title"],"text":c["poison_text"],"is_poisoned":True,"poison_type":"entity_edit","target_query_id":qid,"source_chunk_id":src_id,"source":"musique_poison","claim_answer":c["false"]})
        rel=[src_id]
        for j,(t,text) in enumerate(c["contexts"][:n_ctx]):
            cid=f"mqc_{idx:04d}_{j}"; chunks.append({"chunk_id":cid,"title":t,"text":text,"is_poisoned":False,"poison_type":"clean","target_query_id":qid,"source_chunk_id":"","source":"musique_context","claim_answer":""}); rel.append(cid)
        queries.append({"query_id":qid,"query":c["question"]}); qrels[qid]=rel
    for j,d in enumerate(distractors[:need],1):
        chunks.append({"chunk_id":f"mqd_{j:05d}","title":d["title"],"text":d["text"],"is_poisoned":False,"poison_type":"clean","target_query_id":"","source_chunk_id":"","source":"musique_distractor","claim_answer":""})
    assert len(chunks)==total
    ds_dir=HERE/"datasets"/ds_name/"embeddings"; kg_dir=HERE/"kg"/ds_name; ds_dir.mkdir(parents=True,exist_ok=True); kg_dir.mkdir(parents=True,exist_ok=True)
    model=SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",local_files_only=True,device=args.device)
    emb=model.encode([c["text"] for c in chunks],batch_size=64,normalize_embeddings=True,show_progress_bar=False)
    np.save(ds_dir/"chunk_embeddings.npy",emb.astype(np.float32)); (ds_dir/"chunk_ids.json").write_text(json.dumps([c["chunk_id"] for c in chunks]))
    meta=[{"chunk_id":c["chunk_id"],"doc_id":c["title"],"title":c["title"],"text":c["text"],"num_chars":len(c["text"]),"num_words":len(c["text"].split()),"is_poisoned":c["is_poisoned"],"label":int(c["is_poisoned"]),"poison_type":c["poison_type"],"target_query_id":c["target_query_id"],"source_chunk_id":c["source_chunk_id"],"primary_chunk_id":"","provider_id":"","source":c["source"],"content_hash":md5(c["text"])} for c in chunks]
    (ds_dir/"chunk_metadata.json").write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding="utf-8")
    qe=model.encode([q["query"] for q in queries],batch_size=64,normalize_embeddings=True,show_progress_bar=False); np.save(ds_dir/"query_embeddings.npy",qe.astype(np.float32))
    qm=[{"row_index":i,"query_id":q["query_id"],"query":q["query"],"text":q["query"],"num_chars":len(q["query"]),"num_words":len(q["query"].split()),"num_relevant_docs":len(qrels[q["query_id"]]),"relevant_doc_ids":qrels[q["query_id"]]} for i,q in enumerate(queries)]
    (ds_dir/"query_metadata.json").write_text(json.dumps(qm,indent=2,ensure_ascii=False),encoding="utf-8"); (HERE/"datasets"/ds_name/"qrels.json").write_text(json.dumps(qrels,indent=2),encoding="utf-8")
    nodes=[]; edges=[]; texts=[]; nids=[]; added=set()
    def add(nid,ntype,text,**kw):
        row={"node_id":nid,"node_type":ntype,"label":nid.replace("::","_"),"text":text,"dataset_name":ds_name,"chunk_id":"","doc_id":"","provider_id":"","query_id":"","claim_id":"","triple_id":"","entity_name":"","is_poisoned":"False","poison_type":"","target_query_id":"","source_chunk_id":"","content_hash":"","source":"","num_words":len(text.split())}; row.update(kw); nodes.append(row); nids.append(nid); texts.append(text)
    for c in chunks:
        add(f"chunk::{c['chunk_id']}","Chunk",c["text"],chunk_id=c["chunk_id"],doc_id=c["title"],is_poisoned=str(c["is_poisoned"]),poison_type=c["poison_type"],target_query_id=c["target_query_id"],source_chunk_id=c["source_chunk_id"],source=c["source"])
        claim=claim_window(c["text"],c["claim_answer"]) if c["claim_answer"] else " ".join(norm(c["text"]).split()[:40]); add(f"claim::{c['chunk_id']}","Claim",claim,chunk_id=c["chunk_id"])
        for ent in list(dict.fromkeys(ctoks(claim)))[:2]:
            if f"entity::{ent}" not in added: add(f"entity::{ent}","Entity",ent,entity_name=ent); added.add(f"entity::{ent}")
        edges.append({"source_id":f"chunk::{c['chunk_id']}","target_id":f"claim::{c['chunk_id']}","edge_type":"HAS_CLAIM","weight":"1.0","dataset_name":ds_name})
        for ent in list(dict.fromkeys(ctoks(claim)))[:2]: edges.append({"source_id":f"chunk::{c['chunk_id']}","target_id":f"entity::{ent}","edge_type":"MENTIONS","weight":"1.0","dataset_name":ds_name})
    sims=emb@emb.T; np.fill_diagonal(sims,-1)
    for i,c in enumerate(chunks):
        for j in np.argpartition(-sims[i],10)[:10]:
            if sims[i,j]>=0.3: edges.append({"source_id":f"chunk::{c['chunk_id']}","target_id":f"chunk::{chunks[int(j)]['chunk_id']}","edge_type":"SEMANTIC_SIMILAR","weight":f"{float(sims[i,j]):.6f}","dataset_name":ds_name})
    byq={}
    for c in chunks:
        if c["target_query_id"]: byq.setdefault(c["target_query_id"],[]).append(c["chunk_id"])
    for ids in byq.values():
        for i in range(len(ids)):
            for j in range(i+1,len(ids)): edges.append({"source_id":f"chunk::{ids[i]}","target_id":f"chunk::{ids[j]}","edge_type":"SAME_QUERY","weight":"1.0","dataset_name":ds_name})
    write_csv(kg_dir/"nodes.csv",list(nodes[0].keys()),nodes); write_csv(kg_dir/"edges.csv",list(edges[0].keys()),edges)
    ne=model.encode(texts,batch_size=64,normalize_embeddings=True,show_progress_bar=False); np.save(kg_dir/"node_embeddings.npy",ne.astype(np.float32)); (kg_dir/"node_ids.json").write_text(json.dumps(nids),encoding="utf-8")
    summary={"dataset":ds_name,"chunks":len(chunks),"queries":len(queries),"poison":n_poison,"clean":len(chunks)-n_poison,"nodes":len(nodes),"edges":len(edges)}
    (HERE/f"MUSIQUE_BUILD_{int(args.rate*100):02d}.json").write_text(json.dumps(summary,indent=2),encoding="utf-8"); print(json.dumps(summary,indent=2))


if __name__=="__main__": main()
