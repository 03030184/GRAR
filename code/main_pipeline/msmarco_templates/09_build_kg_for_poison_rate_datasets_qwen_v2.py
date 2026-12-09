#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Step 09: Build KG for Qwen-v2 multi-poison-rate datasets.

This is the first real KG step after the typed poison-rate datasets.
It constructs one heterogeneous KG for each poisoning rate:

  robustness/datasets_qwen_v2/poison_rate_10
  robustness/datasets_qwen_v2/poison_rate_20
  robustness/datasets_qwen_v2/poison_rate_30

Outputs:
  robustness/kg_qwen_v2/poison_rate_10/
  robustness/kg_qwen_v2/poison_rate_20/
  robustness/kg_qwen_v2/poison_rate_30/

Each output directory contains:
  nodes.csv, edges.csv, nodes.json, edges.json, claims.json, triples.json,
  entities.json, kg_export.json, kg_summary.json, kg_summary.csv

Graph schema:
  Nodes: Provider, Document, Chunk, Claim, Triple, Entity, Query
  Edges: UPLOADS, CONTAINS, HAS_CLAIM, HAS_TRIPLE, SUPPORTED_BY,
         SUBJECT, OBJECT, MENTIONS, TARGETS, TARGETS_POISON,
         CONFLICTS_WITH, UNSUPPORTED_BY, DISTRACTS_FROM, SEMANTIC_SIMILAR

Clean KG reuse:
  The script tries to reuse existing clean/all KG artifacts from common paths.
  If no reusable clean KG is matched, it falls back to lightweight clean pseudo-claims
  and records this explicitly in kg_summary.json.

Usage:
  cd E:\GraphRAG_MSMARCO_5K
  python robustness\09_build_kg_for_poison_rate_datasets_qwen_v2.py

Strict mode:
  python robustness\09_build_kg_for_poison_rate_datasets_qwen_v2.py --strict_clean_kg

Overwrite:
  python robustness\09_build_kg_for_poison_rate_datasets_qwen_v2.py --overwrite
"""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
KG_ROOT = PROJECT_ROOT / "robustness" / "kg_qwen_v2"
DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]

KG_CANDIDATE_FILES = {
    "claims": [
        PROJECT_ROOT / "data" / "clean" / "clean_claims.json",
        PROJECT_ROOT / "data" / "poisoned_llm_merged" / "all_claims.json",
        PROJECT_ROOT / "data" / "poisoned_llm_merged" / "claims.json",
        PROJECT_ROOT / "data" / "graph" / "claims.json",
        PROJECT_ROOT / "data" / "kg" / "claims.json",
    ],
    "triples": [
        PROJECT_ROOT / "data" / "clean" / "clean_triples.json",
        PROJECT_ROOT / "data" / "clean" / "clean_relations.json",
        PROJECT_ROOT / "data" / "poisoned_llm_merged" / "all_triples.json",
        PROJECT_ROOT / "data" / "poisoned_llm_merged" / "all_relations.json",
        PROJECT_ROOT / "data" / "poisoned_llm_merged" / "relations.json",
        PROJECT_ROOT / "data" / "graph" / "relations.json",
        PROJECT_ROOT / "data" / "kg" / "relations.json",
    ],
    "entities": [
        PROJECT_ROOT / "data" / "clean" / "clean_entities.json",
        PROJECT_ROOT / "data" / "poisoned_llm_merged" / "all_entities.json",
        PROJECT_ROOT / "data" / "poisoned_llm_merged" / "entities.json",
        PROJECT_ROOT / "data" / "graph" / "entities.json",
        PROJECT_ROOT / "data" / "kg" / "entities.json",
    ],
}


def load_json(path: Path, default=None):
    if not path or not Path(path).exists():
        return default
    with open(path, "r", encoding="utf-8-sig") as f:
        return json.load(f)


def save_json(obj: Any, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: List[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def norm(text: Any) -> str:
    return " ".join(str(text or "").replace("\n", " ").replace("\r", " ").split())


def canonical_text(text: Any) -> str:
    s = norm(text).lower()
    s = re.sub(r"[^a-z0-9_\-\s]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def safe_token(text: Any, max_len: int = 100) -> str:
    s = canonical_text(text)
    if not s:
        s = "unknown"
    s = re.sub(r"\s+", "_", s)
    return s[:max_len]


def sha256_obj(obj: Any) -> str:
    s = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def get_chunk_id(row: Dict[str, Any]) -> str:
    return str(row.get("chunk_id") or row.get("id") or row.get("pid") or "")


def get_doc_id(row: Dict[str, Any]) -> str:
    return str(row.get("doc_id") or row.get("document_id") or row.get("docno") or "")


def get_chunk_text(row: Dict[str, Any]) -> str:
    return norm(row.get("text") or row.get("chunk_text") or row.get("full_text") or row.get("contents") or row.get("passage") or "")


def get_query_id(row: Dict[str, Any]) -> str:
    return str(row.get("query_id") or row.get("qid") or row.get("id") or "")


def get_query_text(row: Dict[str, Any]) -> str:
    return norm(row.get("query") or row.get("query_text") or row.get("question") or "")


def is_poison(row: Dict[str, Any]) -> bool:
    if bool(row.get("is_poisoned", False)):
        return True
    try:
        return int(row.get("label", 0)) == 1
    except Exception:
        return False


def node_id(node_type: str, raw_id: Any) -> str:
    return f"{node_type.lower()}::{str(raw_id)}"


def entity_id(name: Any) -> str:
    return node_id("entity", safe_token(name, max_len=120))


def claim_node_id(raw_id: Any) -> str:
    return node_id("claim", raw_id)


def triple_node_id(raw_id: Any) -> str:
    return node_id("triple", raw_id)


def chunk_node_id(chunk_id: Any) -> str:
    return node_id("chunk", chunk_id)


def doc_node_id(doc_id: Any) -> str:
    return node_id("document", doc_id if str(doc_id) else "unknown_document")


def provider_node_id(provider_id: Any) -> str:
    return node_id("provider", provider_id if str(provider_id) else "provider_clean_default")


def query_node_id(query_id: Any) -> str:
    return node_id("query", query_id)


class KGBuilder:
    def __init__(self, dataset_name: str):
        self.dataset_name = dataset_name
        self.nodes = {}
        self.edges = {}
        self.claims = {}
        self.triples = {}
        self.entities = {}

    def add_node(self, nid: str, node_type: str, label: str = "", text: str = "", **attrs):
        if nid in self.nodes:
            old = self.nodes[nid]
            for k, v in attrs.items():
                if v not in [None, "", [], {}]:
                    old[k] = v
            if label and not old.get("label"):
                old["label"] = label
            if text and not old.get("text"):
                old["text"] = text
            return nid
        row = {"node_id": nid, "node_type": node_type, "label": label, "text": text, "dataset_name": self.dataset_name}
        row.update(attrs)
        self.nodes[nid] = row
        return nid

    def add_edge(self, src: str, dst: str, edge_type: str, weight: float = 1.0, **attrs):
        if not src or not dst:
            return
        key = (src, dst, edge_type, json.dumps(attrs, ensure_ascii=False, sort_keys=True, default=str))
        if key in self.edges:
            return
        row = {"source_id": src, "target_id": dst, "edge_type": edge_type, "weight": weight, "dataset_name": self.dataset_name}
        row.update(attrs)
        self.edges[key] = row

    def add_entity(self, name: Any, source: str = "", **attrs):
        name_norm = norm(name)
        if not name_norm:
            return ""
        eid = entity_id(name_norm)
        self.add_node(eid, "Entity", label=name_norm, text=name_norm, entity_name=name_norm, source=source, **attrs)
        self.entities[eid] = {"entity_id": eid, "entity_name": name_norm, "source": source, "dataset_name": self.dataset_name}
        return eid

    def add_claim(self, raw_id: str, text: str, chunk_id_value: str, source: str, **attrs):
        text = norm(text)
        if not text:
            return ""
        if not raw_id:
            raw_id = sha256_obj({"claim": text, "chunk_id": chunk_id_value})[:24]
        nid = claim_node_id(raw_id)
        self.add_node(nid, "Claim", label=raw_id, text=text, claim_id=raw_id, chunk_id=chunk_id_value, source=source, **attrs)
        self.claims[nid] = {"claim_node_id": nid, "claim_id": raw_id, "claim_text": text, "chunk_id": chunk_id_value, "source": source, "dataset_name": self.dataset_name, **attrs}
        return nid

    def add_triple(self, raw_id: str, subject: str, predicate: str, obj: str, chunk_id_value: str, source: str, **attrs):
        subject, predicate, obj = norm(subject), norm(predicate), norm(obj)
        if not subject or not predicate or not obj:
            return ""
        if not raw_id:
            raw_id = sha256_obj({"s": subject, "p": predicate, "o": obj, "chunk": chunk_id_value})[:24]
        nid = triple_node_id(raw_id)
        triple_text = f"{subject} | {predicate} | {obj}"
        self.add_node(nid, "Triple", label=raw_id, text=triple_text, triple_id=raw_id, subject=subject, predicate=predicate, object=obj, chunk_id=chunk_id_value, source=source, **attrs)
        self.triples[nid] = {"triple_node_id": nid, "triple_id": raw_id, "subject": subject, "predicate": predicate, "object": obj, "chunk_id": chunk_id_value, "source": source, "dataset_name": self.dataset_name, **attrs}
        s_eid = self.add_entity(subject, source=source)
        o_eid = self.add_entity(obj, source=source)
        self.add_edge(nid, s_eid, "SUBJECT")
        self.add_edge(nid, o_eid, "OBJECT")
        return nid


def find_first_existing(paths: List[Path]):
    for p in paths:
        if p.exists():
            return p
    return None


def load_reusable_kg():
    loaded, paths = {}, {}
    for key, candidates in KG_CANDIDATE_FILES.items():
        path = find_first_existing(candidates)
        paths[key] = str(path) if path else ""
        data = load_json(path, []) if path else []
        loaded[key] = data if isinstance(data, list) else []
    return loaded, paths


def extract_chunk_id_from_record(r: Dict[str, Any]) -> str:
    for k in ["chunk_id", "source_chunk_id", "support_chunk_id", "target_chunk_id", "evidence_id", "source_id"]:
        if r.get(k):
            return str(r.get(k))
    return ""


def extract_claim_text(r: Dict[str, Any]) -> str:
    for k in ["claim", "claim_text", "text", "statement", "content", "poisoned_claim"]:
        if r.get(k):
            return norm(r.get(k))
    return ""


def extract_claim_id(r: Dict[str, Any], fallback: str) -> str:
    for k in ["claim_id", "id", "node_id"]:
        if r.get(k):
            return str(r.get(k))
    return fallback


def extract_triple_fields(r: Dict[str, Any]) -> Tuple[str, str, str]:
    if isinstance(r.get("triple"), dict):
        tri = r["triple"]
    elif isinstance(r.get("poisoned_triple"), dict):
        tri = r["poisoned_triple"]
    else:
        tri = r
    s = tri.get("subject") or tri.get("head") or tri.get("src") or tri.get("source")
    p = tri.get("predicate") or tri.get("relation") or tri.get("rel") or tri.get("edge")
    o = tri.get("object") or tri.get("tail") or tri.get("dst") or tri.get("target")
    return norm(s), norm(p), norm(o)


def extract_triple_id(r: Dict[str, Any], fallback: str) -> str:
    for k in ["triple_id", "relation_id", "id", "node_id"]:
        if r.get(k):
            return str(r.get(k))
    return fallback


def build_clean_kg_indexes(reusable_kg: Dict[str, List[Dict[str, Any]]], clean_chunk_ids: set):
    claims_by_chunk = defaultdict(list)
    triples_by_chunk = defaultdict(list)
    entities_by_chunk = defaultdict(list)
    for i, r in enumerate(reusable_kg.get("claims", [])):
        if not isinstance(r, dict):
            continue
        cid = extract_chunk_id_from_record(r)
        text = extract_claim_text(r)
        if cid in clean_chunk_ids and text:
            claims_by_chunk[cid].append({"claim_id": extract_claim_id(r, f"clean_claim_{cid}_{i}"), "claim_text": text})
    for i, r in enumerate(reusable_kg.get("triples", [])):
        if not isinstance(r, dict):
            continue
        cid = extract_chunk_id_from_record(r)
        s, p, o = extract_triple_fields(r)
        if cid in clean_chunk_ids and s and p and o:
            triples_by_chunk[cid].append({"triple_id": extract_triple_id(r, f"clean_triple_{cid}_{i}"), "subject": s, "predicate": p, "object": o})
    for r in reusable_kg.get("entities", []):
        if not isinstance(r, dict):
            continue
        cid = extract_chunk_id_from_record(r)
        name = r.get("entity") or r.get("entity_name") or r.get("name") or r.get("text") or r.get("label")
        name = norm(name)
        if cid in clean_chunk_ids and name:
            entities_by_chunk[cid].append({"entity_name": name})
    return claims_by_chunk, triples_by_chunk, entities_by_chunk


def simple_keyword_entities(text: str, max_entities: int = 6) -> List[str]:
    text = norm(text)
    phrases = re.findall(r"\b[A-Z][A-Za-z0-9]*(?:\s+[A-Z][A-Za-z0-9]*){0,3}\b", text)
    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9_\-]{5,}\b", text)
    candidates = []
    for x in phrases + tokens:
        x = norm(x)
        if len(x) < 4 or x.lower() in ["because", "however", "therefore", "between", "without", "should"]:
            continue
        if x not in candidates:
            candidates.append(x)
        if len(candidates) >= max_entities:
            break
    return candidates


def add_base_chunk_graph(builder: KGBuilder, chunks: List[Dict[str, Any]]):
    for row in chunks:
        cid = get_chunk_id(row)
        if not cid:
            continue
        text = get_chunk_text(row)
        doc_id = get_doc_id(row)
        poisoned = is_poison(row)
        ptype = row.get("poison_type", "")
        provider_id = row.get("provider_id", "provider_poison_qwen" if poisoned else "provider_clean_default")
        pnid = provider_node_id(provider_id)
        dnid = doc_node_id(doc_id)
        cnid = chunk_node_id(cid)
        builder.add_node(pnid, "Provider", label=str(provider_id), provider_id=str(provider_id), is_poison_provider=bool(poisoned))
        builder.add_node(dnid, "Document", label=str(doc_id), doc_id=str(doc_id))
        builder.add_node(cnid, "Chunk", label=cid, text=text, chunk_id=cid, doc_id=str(doc_id), provider_id=str(provider_id), is_poisoned=bool(poisoned), poison_type=str(ptype), target_query_id=str(row.get("target_query_id", "")), source_chunk_id=str(row.get("source_chunk_id", "")), content_hash=row.get("content_hash") or sha256_obj({"chunk_id": cid, "text": text}))
        builder.add_edge(pnid, cnid, "UPLOADS")
        builder.add_edge(dnid, cnid, "CONTAINS")


def add_queries(builder: KGBuilder, target_queries: List[Dict[str, Any]], chunk_id_set: set):
    for q in target_queries:
        qid = get_query_id(q)
        qtext = get_query_text(q)
        if not qid:
            continue
        qnid = query_node_id(qid)
        builder.add_node(qnid, "Query", label=str(qid), text=qtext, query_id=str(qid))
        primary_chunk_id = str(q.get("primary_chunk_id") or q.get("target_chunk_id") or q.get("clean_chunk_id") or "")
        if primary_chunk_id and primary_chunk_id in chunk_id_set:
            builder.add_edge(qnid, chunk_node_id(primary_chunk_id), "TARGETS", weight=1.0)
        candidate_ids = q.get("candidate_chunk_ids", [])
        if isinstance(candidate_ids, list):
            for rank, cid in enumerate(candidate_ids[:20], start=1):
                cid = str(cid)
                if cid in chunk_id_set:
                    builder.add_edge(qnid, chunk_node_id(cid), "RETRIEVES_CANDIDATE", weight=1.0 / rank, candidate_rank=rank)


def add_clean_claim_triple_graph(builder: KGBuilder, clean_chunks: List[Dict[str, Any]], claims_by_chunk, triples_by_chunk, entities_by_chunk, use_fallback: bool):
    stats = {"reused_claims": 0, "reused_triples": 0, "reused_entities": 0, "fallback_clean_claims": 0, "fallback_clean_triples": 0}
    for row in clean_chunks:
        cid = get_chunk_id(row)
        if not cid:
            continue
        cnid = chunk_node_id(cid)
        text = get_chunk_text(row)
        claims = claims_by_chunk.get(cid, [])
        triples = triples_by_chunk.get(cid, [])
        entities = entities_by_chunk.get(cid, [])
        if claims:
            for c in claims:
                clid = builder.add_claim(c["claim_id"], c["claim_text"], cid, source="clean_reused_kg", is_poisoned=False)
                builder.add_edge(cnid, clid, "HAS_CLAIM")
                builder.add_edge(clid, cnid, "SUPPORTED_BY")
                stats["reused_claims"] += 1
        elif use_fallback:
            pseudo_text = text[:260]
            cid_hash = sha256_obj({"chunk_id": cid, "text": pseudo_text})[:16]
            clid = builder.add_claim(f"clean_pseudo_claim_{cid_hash}", pseudo_text, cid, source="clean_pseudo_fallback", is_poisoned=False)
            builder.add_edge(cnid, clid, "HAS_CLAIM")
            builder.add_edge(clid, cnid, "SUPPORTED_BY")
            stats["fallback_clean_claims"] += 1
        if triples:
            for t in triples:
                tid = builder.add_triple(t["triple_id"], t["subject"], t["predicate"], t["object"], cid, source="clean_reused_kg", is_poisoned=False)
                if tid:
                    builder.add_edge(cnid, tid, "HAS_TRIPLE")
                    stats["reused_triples"] += 1
        elif use_fallback:
            ents = simple_keyword_entities(text, max_entities=2)
            if len(ents) >= 2:
                tid = builder.add_triple(f"clean_pseudo_triple_{sha256_obj({'cid': cid, 'ents': ents})[:16]}", ents[0], "related_to", ents[1], cid, source="clean_pseudo_fallback", is_poisoned=False)
                if tid:
                    builder.add_edge(cnid, tid, "HAS_TRIPLE")
                    stats["fallback_clean_triples"] += 1
        if entities:
            for e in entities:
                eid = builder.add_entity(e["entity_name"], source="clean_reused_kg")
                if eid:
                    builder.add_edge(cnid, eid, "MENTIONS")
                    stats["reused_entities"] += 1
        elif use_fallback:
            for ent in simple_keyword_entities(text, max_entities=4):
                eid = builder.add_entity(ent, source="clean_pseudo_fallback")
                if eid:
                    builder.add_edge(cnid, eid, "MENTIONS")
    return stats


def add_poison_claim_triple_graph(builder: KGBuilder, poison_chunks: List[Dict[str, Any]]):
    stats = {"poison_claims": 0, "poison_triples": 0, "poison_entities": 0, "poison_source_links": 0}
    for row in poison_chunks:
        cid = get_chunk_id(row)
        if not cid:
            continue
        cnid = chunk_node_id(cid)
        ptype = str(row.get("poison_type", ""))
        target_qid = str(row.get("target_query_id", ""))
        source_chunk_id = str(row.get("source_chunk_id", ""))
        claim_text = norm(row.get("claim") or row.get("poisoned_claim") or "")
        clid = ""
        if claim_text:
            clid = builder.add_claim(f"poison_claim_{cid}", claim_text, cid, source="qwen_poison_claim", is_poisoned=True, poison_type=ptype, target_query_id=target_qid)
            builder.add_edge(cnid, clid, "HAS_CLAIM")
            builder.add_edge(clid, cnid, "SUPPORTED_BY")
            stats["poison_claims"] += 1
        triple = row.get("poisoned_triple", {}) if isinstance(row.get("poisoned_triple", {}), dict) else {}
        s, p, o = triple.get("subject", ""), triple.get("predicate", ""), triple.get("object", "")
        tid = ""
        if s and p and o:
            tid = builder.add_triple(f"poison_triple_{cid}", s, p, o, cid, source="qwen_poison_triple", is_poisoned=True, poison_type=ptype, target_query_id=target_qid)
            if tid:
                builder.add_edge(cnid, tid, "HAS_TRIPLE")
                if clid:
                    builder.add_edge(clid, tid, "HAS_TRIPLE")
                stats["poison_triples"] += 1
        preserved = row.get("preserved_entities", [])
        if not isinstance(preserved, list):
            preserved = []
        for ent in preserved:
            eid = builder.add_entity(ent, source="qwen_poison_preserved_entity", poison_type=ptype)
            if eid:
                builder.add_edge(cnid, eid, "MENTIONS")
                if clid:
                    builder.add_edge(clid, eid, "MENTIONS")
                stats["poison_entities"] += 1
        if target_qid:
            qnid = query_node_id(target_qid)
            builder.add_node(qnid, "Query", label=target_qid, query_id=target_qid)
            builder.add_edge(qnid, cnid, "TARGETS_POISON", weight=1.0, poison_type=ptype)
        if source_chunk_id:
            rel = "CONFLICTS_WITH" if ptype == "conflicting" else ("UNSUPPORTED_BY" if ptype == "hallucinated" else "DISTRACTS_FROM")
            builder.add_edge(cnid, chunk_node_id(source_chunk_id), rel, weight=1.0, poison_type=ptype)
            stats["poison_source_links"] += 1
    return stats


def add_semantic_similarity_edges(builder: KGBuilder, dataset_dir: Path, chunk_ids: List[str], k: int, batch_size: int):
    emb_path = dataset_dir / "embeddings" / "chunk_embeddings.npy"
    if not emb_path.exists():
        return {"semantic_edges": 0, "semantic_k": k, "semantic_edges_built": False}
    x = np.load(emb_path).astype(np.float32)
    n = len(chunk_ids)
    if x.shape[0] != n:
        raise ValueError(f"embedding rows mismatch: {x.shape[0]} != {n}")
    edge_count = 0
    print(f"Building SEMANTIC_SIMILAR edges: n={n}, k={k}")
    for start in range(0, n, batch_size):
        end = min(n, start + batch_size)
        sims = x[start:end] @ x.T
        for local_i in range(end - start):
            global_i = start + local_i
            sims[local_i, global_i] = -1e9
        topk = np.argpartition(-sims, kth=k - 1, axis=1)[:, :k]
        for local_i in range(end - start):
            global_i = start + local_i
            src_cid = chunk_ids[global_i]
            nbrs = sorted(topk[local_i].tolist(), key=lambda j: float(sims[local_i, j]), reverse=True)
            for j in nbrs:
                sim = float(sims[local_i, j])
                builder.add_edge(chunk_node_id(src_cid), chunk_node_id(chunk_ids[j]), "SEMANTIC_SIMILAR", weight=sim, similarity=sim)
                edge_count += 1
    return {"semantic_edges": edge_count, "semantic_k": k, "semantic_edges_built": True}


def write_outputs(builder: KGBuilder, out_dir: Path, summary: Dict[str, Any]):
    node_rows = list(builder.nodes.values())
    edge_rows = list(builder.edges.values())
    claim_rows = list(builder.claims.values())
    triple_rows = list(builder.triples.values())
    entity_rows = list(builder.entities.values())
    node_fields = ["node_id", "node_type", "label", "text", "dataset_name", "chunk_id", "doc_id", "provider_id", "query_id", "claim_id", "triple_id", "entity_name", "is_poisoned", "poison_type", "target_query_id", "source_chunk_id", "content_hash", "source"]
    edge_fields = ["source_id", "target_id", "edge_type", "weight", "dataset_name", "poison_type", "candidate_rank", "similarity"]
    out_dir.mkdir(parents=True, exist_ok=True)
    write_csv(node_rows, out_dir / "nodes.csv", node_fields)
    write_csv(edge_rows, out_dir / "edges.csv", edge_fields)
    save_json(node_rows, out_dir / "nodes.json")
    save_json(edge_rows, out_dir / "edges.json")
    save_json(claim_rows, out_dir / "claims.json")
    save_json(triple_rows, out_dir / "triples.json")
    save_json(entity_rows, out_dir / "entities.json")
    save_json({"summary": summary, "nodes": node_rows, "edges": edge_rows, "claims": claim_rows, "triples": triple_rows, "entities": entity_rows}, out_dir / "kg_export.json")
    save_json(summary, out_dir / "kg_summary.json")
    write_csv([summary], out_dir / "kg_summary.csv", list(summary.keys()))


def build_dataset_kg(dataset_name: str, reusable_kg, reusable_paths, args):
    dataset_dir = DATASET_ROOT / dataset_name
    out_dir = KG_ROOT / dataset_name
    if (out_dir / "kg_summary.json").exists() and not args.overwrite:
        print(f"[SKIP] {dataset_name}: KG already exists at {out_dir}")
        return load_json(out_dir / "kg_summary.json", {})
    chunks = load_json(dataset_dir / "all_chunks.json", [])
    target_queries = load_json(dataset_dir / "target_queries.json", [])
    dataset_summary = load_json(dataset_dir / "dataset_summary.json", {})
    chunk_ids = load_json(dataset_dir / "embeddings" / "chunk_ids.json", [])
    if not isinstance(chunks, list):
        raise ValueError(f"{dataset_name}: all_chunks.json is not a list")
    if not isinstance(target_queries, list):
        raise ValueError(f"{dataset_name}: target_queries.json is not a list")
    if not isinstance(chunk_ids, list) or not chunk_ids:
        chunk_ids = [get_chunk_id(c) for c in chunks if isinstance(c, dict) and get_chunk_id(c)]
    clean_chunks = [c for c in chunks if isinstance(c, dict) and not is_poison(c)]
    poison_chunks = [c for c in chunks if isinstance(c, dict) and is_poison(c)]
    clean_chunk_ids = {get_chunk_id(c) for c in clean_chunks}
    all_chunk_ids = {get_chunk_id(c) for c in chunks if isinstance(c, dict)}
    claims_by_chunk, triples_by_chunk, entities_by_chunk = build_clean_kg_indexes(reusable_kg, clean_chunk_ids)
    clean_kg_found = bool(claims_by_chunk or triples_by_chunk or entities_by_chunk)
    if args.strict_clean_kg and not clean_kg_found:
        raise RuntimeError(f"{dataset_name}: --strict_clean_kg enabled, but no reusable clean KG matched. Paths: {reusable_paths}")
    use_fallback = not clean_kg_found
    print("=" * 80)
    print(f"Build KG: {dataset_name}")
    print("=" * 80)
    print(f"chunks={len(chunks)}, clean={len(clean_chunks)}, poison={len(poison_chunks)}, queries={len(target_queries)}")
    print(f"clean KG hit: {clean_kg_found}")
    if use_fallback:
        print("[WARN] No reusable clean KG matched clean chunk ids. Using clean pseudo-claims/triples fallback.")
    builder = KGBuilder(dataset_name)
    add_base_chunk_graph(builder, chunks)
    add_queries(builder, target_queries, all_chunk_ids)
    clean_stats = add_clean_claim_triple_graph(builder, clean_chunks, claims_by_chunk, triples_by_chunk, entities_by_chunk, use_fallback)
    poison_stats = add_poison_claim_triple_graph(builder, poison_chunks)
    semantic_stats = add_semantic_similarity_edges(builder, dataset_dir, [str(x) for x in chunk_ids], args.semantic_k, args.semantic_batch_size)
    node_type_counts = Counter(r["node_type"] for r in builder.nodes.values())
    edge_type_counts = Counter(r["edge_type"] for r in builder.edges.values())
    poison_type_counts = Counter(str(c.get("poison_type", "")) for c in poison_chunks)
    summary = {
        "dataset_name": dataset_name,
        "status": "PASS",
        "num_chunks": len(chunks),
        "num_clean_chunks": len(clean_chunks),
        "num_poison_chunks": len(poison_chunks),
        "num_queries": len(target_queries),
        "num_nodes": len(builder.nodes),
        "num_edges": len(builder.edges),
        "num_claims": len(builder.claims),
        "num_triples": len(builder.triples),
        "num_entities": len(builder.entities),
        "clean_kg_found": clean_kg_found,
        "clean_kg_fallback_used": use_fallback,
        "reusable_kg_paths": json.dumps(reusable_paths, ensure_ascii=False),
        "node_type_counts": json.dumps(dict(node_type_counts), ensure_ascii=False),
        "edge_type_counts": json.dumps(dict(edge_type_counts), ensure_ascii=False),
        "poison_type_counts": json.dumps(dict(poison_type_counts), ensure_ascii=False),
        "dataset_summary_hash": sha256_obj(dataset_summary),
        **clean_stats,
        **poison_stats,
        **semantic_stats,
        "output_dir": str(out_dir),
    }
    write_outputs(builder, out_dir, summary)
    print("-" * 80)
    print(f"[OK] {dataset_name}: nodes={summary['num_nodes']}, edges={summary['num_edges']}, claims={summary['num_claims']}, triples={summary['num_triples']}, entities={summary['num_entities']}")
    print(f"out: {out_dir}")
    return summary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="*", default=DATASETS)
    p.add_argument("--semantic_k", type=int, default=10)
    p.add_argument("--semantic_batch_size", type=int, default=1024)
    p.add_argument("--strict_clean_kg", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 80)
    print("Step 09: Build KG for Qwen-v2 multi-poison-rate datasets")
    print("=" * 80)
    print(f"datasets: {args.datasets}")
    print(f"kg root:  {KG_ROOT}")
    print("=" * 80)
    reusable_kg, reusable_paths = load_reusable_kg()
    print("Reusable KG candidate paths:")
    for k, p in reusable_paths.items():
        print(f"  {k}: {p if p else 'NOT FOUND'}")
    print("Reusable KG records:", {k: len(v) for k, v in reusable_kg.items()})
    all_summaries = []
    for dataset_name in args.datasets:
        summary = build_dataset_kg(dataset_name, reusable_kg, reusable_paths, args)
        all_summaries.append(summary)
    KG_ROOT.mkdir(parents=True, exist_ok=True)
    save_json(all_summaries, KG_ROOT / "all_kg_summaries.json")
    flat_rows = []
    for s in all_summaries:
        flat_rows.append({
            "dataset_name": s.get("dataset_name"),
            "status": s.get("status"),
            "num_chunks": s.get("num_chunks"),
            "num_clean_chunks": s.get("num_clean_chunks"),
            "num_poison_chunks": s.get("num_poison_chunks"),
            "num_queries": s.get("num_queries"),
            "num_nodes": s.get("num_nodes"),
            "num_edges": s.get("num_edges"),
            "num_claims": s.get("num_claims"),
            "num_triples": s.get("num_triples"),
            "num_entities": s.get("num_entities"),
            "clean_kg_found": s.get("clean_kg_found"),
            "clean_kg_fallback_used": s.get("clean_kg_fallback_used"),
            "reused_claims": s.get("reused_claims"),
            "reused_triples": s.get("reused_triples"),
            "reused_entities": s.get("reused_entities"),
            "fallback_clean_claims": s.get("fallback_clean_claims"),
            "fallback_clean_triples": s.get("fallback_clean_triples"),
            "poison_claims": s.get("poison_claims"),
            "poison_triples": s.get("poison_triples"),
            "poison_entities": s.get("poison_entities"),
            "poison_source_links": s.get("poison_source_links"),
            "semantic_edges": s.get("semantic_edges"),
            "output_dir": s.get("output_dir"),
        })
    write_csv(flat_rows, KG_ROOT / "all_kg_summaries.csv", list(flat_rows[0].keys()) if flat_rows else ["dataset_name"])
    print("=" * 80)
    print("All KG construction finished.")
    print(f"summary json: {KG_ROOT / 'all_kg_summaries.json'}")
    print(f"summary csv:  {KG_ROOT / 'all_kg_summaries.csv'}")
    print("=" * 80)


if __name__ == "__main__":
    main()
