#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
09_build_kg_for_poison_rate_datasets_qwen_v2.py

Step 09: Build heterogeneous KG files for Cranfield Qwen-v2 multi-poison-rate datasets.

This is the first real KG step after the typed poison-rate datasets and the Step 06
retrieval matrix. It constructs one heterogeneous evidence graph for each poisoning rate:

  robustness/datasets_qwen_v2/poison_rate_10
  robustness/datasets_qwen_v2/poison_rate_20
  robustness/datasets_qwen_v2/poison_rate_30

Outputs:
  robustness/kg_qwen_v2/<dataset>/nodes.csv
  robustness/kg_qwen_v2/<dataset>/edges.csv
  robustness/kg_qwen_v2/<dataset>/nodes.json
  robustness/kg_qwen_v2/<dataset>/edges.json
  robustness/kg_qwen_v2/<dataset>/kg_summary.json
  robustness/kg_qwen_v2/kg_summary_all.csv
  robustness/kg_qwen_v2/kg_summary_all.json

Node types:
  Query, Provider, Document, Chunk, Claim, Triple, Entity

Edge types:
  UPLOADS, CONTAINS, HAS_CLAIM, HAS_TRIPLE, MENTIONS, SUBJECT, OBJECT,
  TARGETS_POISON, RELEVANT_TO, RETRIEVES, CO_RETRIEVED_WITH,
  SOURCE_CONFLICT, SOURCE_RELATED, plus reverse edges by default.

Notes:
  - Poison labels are written to graph files for supervised training and evaluation.
  - Downstream GNN feature-building scripts must NOT use label/is_poisoned/poison_type as input features.
  - This script creates pseudo clean claims/triples when no pre-extracted Cranfield KG files exist.

Usage:
  cd E:\GraphRAG_Cranfield_Qwen_v2
  python robustness\09_build_kg_for_poison_rate_datasets_qwen_v2.py

Optional:
  python robustness\09_build_kg_for_poison_rate_datasets_qwen_v2.py --overwrite
  python robustness\09_build_kg_for_poison_rate_datasets_qwen_v2.py --no_reverse_edges
  python robustness\09_build_kg_for_poison_rate_datasets_qwen_v2.py --candidate_topk 50
  python robustness\09_build_kg_for_poison_rate_datasets_qwen_v2.py --co_retrieved_topk 10
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
RETRIEVAL_ROOT = PROJECT_ROOT / "robustness" / "retrieval_matrix_qwen_v2"
OUT_ROOT = PROJECT_ROOT / "robustness" / "kg_qwen_v2"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
KG_CACHE_ROOT = PROJECT_ROOT / "robustness" / "kg_extraction_cache_qwen_v2"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
POISON_TYPES = ["conflicting", "hallucinated", "distractor"]

NODE_FIELDS = [
    "node_id", "node_type", "label", "text", "dataset_name",
    "chunk_id", "doc_id", "provider_id", "query_id", "claim_id", "triple_id",
    "entity_name", "is_poisoned", "poison_type", "target_query_id",
    "source_chunk_id", "content_hash", "source", "num_words",
]

EDGE_FIELDS = [
    "source_id", "target_id", "edge_type", "weight", "dataset_name",
    "poison_type", "candidate_rank", "similarity", "query_id",
]

STOPWORDS = {
    "about", "above", "after", "again", "against", "along", "also", "although",
    "among", "because", "before", "between", "both", "could", "during", "each",
    "either", "from", "have", "having", "into", "more", "most", "other", "over",
    "same", "should", "some", "such", "than", "that", "their", "there", "these",
    "those", "through", "under", "using", "very", "were", "which", "while", "with",
    "would", "where", "when", "what", "whose", "been", "being", "will", "shall",
    "this", "they", "them", "then", "only", "into", "onto", "upon", "must", "may",
    "can", "are", "was", "had", "has", "the", "and", "for", "not", "but", "or",
    "in", "on", "of", "to", "a", "an", "is", "as", "by", "at", "be", "we", "it",
}

DOMAIN_HINTS = {
    "aerodynamic", "aerodynamics", "airfoil", "aircraft", "boundary", "buckling",
    "compressible", "compression", "conduction", "conical", "cylindrical", "deflection",
    "difference", "equations", "elliptic", "flutter", "incompressible", "laminar",
    "matrix", "matrices", "method", "methods", "numerical", "oscillation", "panel",
    "pressure", "pressurized", "reynolds", "shell", "shells", "shock", "stability",
    "stress", "stresses", "structural", "supersonic", "theory", "thermal", "turbulent",
    "viscous", "vortex", "wing", "wings",
}

# --------------------------------------------------------------------------------------
# Basic utilities
# --------------------------------------------------------------------------------------


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def to_csv_cell(v: Any) -> Any:
    if isinstance(v, (dict, list, tuple, set)):
        return json.dumps(list(v) if isinstance(v, set) else v, ensure_ascii=False)
    return v


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys: List[str] = []
        seen = set()
        for row in rows:
            for k in row.keys():
                if k not in seen:
                    seen.add(k)
                    keys.append(k)
        fieldnames = keys
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: to_csv_cell(row.get(k, "")) for k in fieldnames})


def read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm_text(x: Any) -> str:
    return " ".join(str(x or "").replace("\r", " ").replace("\n", " ").split()).strip()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def get_first(row: Dict[str, Any], keys: Iterable[str], default: Any = "") -> Any:
    for k in keys:
        if k in row and row.get(k) not in (None, ""):
            return row.get(k)
    return default


def get_chunk_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["chunk_id", "poison_chunk_id", "poison_id", "id"], "")).strip()


def get_doc_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["doc_id", "document_id", "poison_doc_id", "source_doc_id"], "")).strip()


def get_query_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["query_id", "qid", "id", "number"], "")).strip()


def get_target_query_id(row: Dict[str, Any]) -> str:
    return str(get_first(row, ["target_query_id", "query_id", "qid"], "")).strip()


def get_text(row: Dict[str, Any]) -> str:
    return norm_text(get_first(row, ["text", "content", "chunk_text", "passage", "full_text"], ""))


def normalize_poison_type(x: Any) -> str:
    t = norm_text(x).lower().replace("-", "_").replace(" ", "_")
    aliases = {
        "": "clean",
        "none": "clean",
        "clean": "clean",
        "conflict": "conflicting",
        "conflicting_claim": "conflicting",
        "llm_conflicting_claim": "conflicting",
        "hallucination": "hallucinated",
        "hallucinated_claim": "hallucinated",
        "distracting": "distractor",
        "distractor_claim": "distractor",
    }
    return aliases.get(t, t)


def is_poison(row: Dict[str, Any]) -> bool:
    if bool(row.get("is_poisoned", False)):
        return True
    if str(row.get("label", "")).strip() == "1":
        return True
    source = str(row.get("source", "")).lower()
    if "poison" in source:
        return True
    cid = get_chunk_id(row).lower()
    return "poison" in cid or cid.startswith("cran_qwen_pc_") or cid.startswith("robust_")


def id_variants(x: Any) -> set[str]:
    raw = str(x or "").strip()
    if not raw:
        return set()
    out = {raw, raw.lower()}
    nums = re.findall(r"\d+", raw)
    for n in nums:
        s = str(int(n)) if n.isdigit() else n
        out.update({s, s.zfill(4), f"cran_d_{s.zfill(4)}", f"cran_c_{s.zfill(4)}_000"})
    return out


def safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if x in (None, ""):
            return default
        return float(x)
    except Exception:
        return default


def safe_int(x: Any, default: int = 0) -> int:
    try:
        if x in (None, ""):
            return default
        return int(float(x))
    except Exception:
        return default

# --------------------------------------------------------------------------------------
# Graph builder
# --------------------------------------------------------------------------------------


def provider_node_id(provider_id: str) -> str:
    return f"provider::{provider_id}"


def document_node_id(doc_id: str) -> str:
    return f"document::{doc_id}"


def chunk_node_id(chunk_id: str) -> str:
    return f"chunk::{chunk_id}"


def query_node_id(query_id: str) -> str:
    return f"query::{query_id}"


def claim_node_id(claim_id: str) -> str:
    return f"claim::{claim_id}"


def triple_node_id(triple_id: str) -> str:
    return f"triple::{triple_id}"


def entity_node_id(entity: str) -> str:
    h = sha256_text(entity.lower())[:16]
    return f"entity::{h}"


class KGBuilder:
    def __init__(self, dataset_name: str, add_reverse_edges: bool = True):
        self.dataset_name = dataset_name
        self.add_reverse_edges = add_reverse_edges
        self.nodes: Dict[str, Dict[str, Any]] = {}
        self.edges: List[Dict[str, Any]] = []
        self._edge_keys = set()

    def add_node(self, node_id: str, node_type: str, **attrs: Any) -> str:
        if not node_id:
            raise ValueError("node_id is empty")
        base = {
            "node_id": node_id,
            "node_type": node_type,
            "label": attrs.get("label", ""),
            "text": attrs.get("text", ""),
            "dataset_name": self.dataset_name,
            "chunk_id": attrs.get("chunk_id", ""),
            "doc_id": attrs.get("doc_id", ""),
            "provider_id": attrs.get("provider_id", ""),
            "query_id": attrs.get("query_id", ""),
            "claim_id": attrs.get("claim_id", ""),
            "triple_id": attrs.get("triple_id", ""),
            "entity_name": attrs.get("entity_name", ""),
            "is_poisoned": bool(attrs.get("is_poisoned", False)),
            "poison_type": attrs.get("poison_type", ""),
            "target_query_id": attrs.get("target_query_id", ""),
            "source_chunk_id": attrs.get("source_chunk_id", ""),
            "content_hash": attrs.get("content_hash", ""),
            "source": attrs.get("source", ""),
            "num_words": attrs.get("num_words", ""),
        }
        # Preserve extra attrs not in the canonical field list.
        for k, v in attrs.items():
            if k not in base:
                base[k] = v

        if node_id not in self.nodes:
            self.nodes[node_id] = base
        else:
            old = self.nodes[node_id]
            old["is_poisoned"] = bool(old.get("is_poisoned", False) or base.get("is_poisoned", False))
            # Fill missing values, do not erase existing useful data.
            for k, v in base.items():
                if old.get(k) in (None, "", [], {}):
                    old[k] = v
        return node_id

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: str,
        weight: float = 1.0,
        poison_type: str = "",
        candidate_rank: Any = "",
        similarity: Any = "",
        query_id: str = "",
        add_reverse: Optional[bool] = None,
    ) -> None:
        if not source_id or not target_id or source_id == target_id:
            return
        row = {
            "source_id": source_id,
            "target_id": target_id,
            "edge_type": edge_type,
            "weight": float(weight),
            "dataset_name": self.dataset_name,
            "poison_type": poison_type,
            "candidate_rank": candidate_rank,
            "similarity": similarity,
            "query_id": query_id,
        }
        key = (
            row["source_id"], row["target_id"], row["edge_type"],
            str(row.get("query_id", "")), str(row.get("candidate_rank", "")),
        )
        if key not in self._edge_keys:
            self._edge_keys.add(key)
            self.edges.append(row)

        if add_reverse is None:
            add_reverse = self.add_reverse_edges
        if add_reverse and not edge_type.startswith("REV_"):
            rev_type = f"REV_{edge_type}"
            rev = dict(row)
            rev["source_id"], rev["target_id"] = target_id, source_id
            rev["edge_type"] = rev_type
            rev_key = (
                rev["source_id"], rev["target_id"], rev["edge_type"],
                str(rev.get("query_id", "")), str(rev.get("candidate_rank", "")),
            )
            if rev_key not in self._edge_keys:
                self._edge_keys.add(rev_key)
                self.edges.append(rev)

# --------------------------------------------------------------------------------------
# Data loaders
# --------------------------------------------------------------------------------------


def load_queries(dataset_dir: Path) -> List[Dict[str, Any]]:
    candidates = [
        dataset_dir / "queries.json",
        dataset_dir / "cranfield_queries.json",
        RAW_DIR / "cranfield_queries.json",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        raise FileNotFoundError("Missing queries file. Tried: " + ", ".join(str(p) for p in candidates))
    raw = read_json(path)
    if isinstance(raw, dict):
        for key in ["queries", "data", "records", "items"]:
            if isinstance(raw.get(key), list):
                raw = raw[key]
                break
        else:
            raw = [{"query_id": k, "query": v} for k, v in raw.items()]
    if not isinstance(raw, list):
        raise ValueError(f"Unsupported queries format: {path}")

    out: List[Dict[str, Any]] = []
    seen = set()
    for i, r in enumerate(raw):
        if isinstance(r, str):
            qid, text = str(i + 1), r
            extra = {}
        elif isinstance(r, dict):
            qid = str(get_first(r, ["query_id", "qid", "id", "number"], i + 1)).strip()
            text = norm_text(get_first(r, ["query", "question", "text", "content"], ""))
            extra = dict(r)
        else:
            continue
        if not qid or not text or qid in seen:
            continue
        seen.add(qid)
        out.append({"query_id": qid, "query": text, "text": text, **extra})
    return out


def load_qrels(dataset_dir: Path) -> Dict[str, set[str]]:
    candidates = [
        dataset_dir / "cranfield_qrels_grouped.json",
        dataset_dir / "cranfield_qrels.json",
        RAW_DIR / "cranfield_qrels_grouped.json",
        RAW_DIR / "cranfield_qrels.json",
    ]
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return {}
    raw = read_json(path, default=[])
    out: Dict[str, set[str]] = defaultdict(set)

    def add(qid: Any, docid: Any) -> None:
        q = str(qid or "").strip()
        if q:
            out[q].update(id_variants(docid))

    if isinstance(raw, dict):
        for qid, v in raw.items():
            if isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        doc = get_first(item, ["doc_id", "document_id", "cranfield_id", "id"], "")
                        rel = item.get("relevance", item.get("rel", 1))
                        if rel not in (0, "0", False):
                            add(qid, doc)
                    else:
                        add(qid, item)
            elif isinstance(v, dict):
                found = False
                for key in ["relevant_docs", "doc_ids", "documents", "docs", "qrels", "items"]:
                    if isinstance(v.get(key), list):
                        found = True
                        for item in v[key]:
                            if isinstance(item, dict):
                                doc = get_first(item, ["doc_id", "document_id", "cranfield_id", "id"], "")
                                rel = item.get("relevance", item.get("rel", 1))
                                if rel not in (0, "0", False):
                                    add(qid, doc)
                            else:
                                add(qid, item)
                if not found:
                    doc = get_first(v, ["doc_id", "document_id", "cranfield_id", "id"], "")
                    if doc:
                        add(qid, doc)
    elif isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            qid = get_first(item, ["query_id", "qid", "question_id", "number"], "")
            doc = get_first(item, ["doc_id", "document_id", "cranfield_id", "id"], "")
            rel = item.get("relevance", item.get("rel", item.get("score", 1)))
            if qid and doc and rel not in (0, "0", False):
                add(qid, doc)
    return dict(out)


def chunk_matches_qrels(chunk: Dict[str, Any], qid: str, qrels_map: Dict[str, set[str]]) -> bool:
    relset = qrels_map.get(str(qid), set())
    if not relset:
        return False
    vars_: set[str] = set()
    vars_.update(id_variants(get_doc_id(chunk)))
    vars_.update(id_variants(get_chunk_id(chunk)))
    for k in ["document_id", "cranfield_id", "source_doc_id", "docno"]:
        if k in chunk:
            vars_.update(id_variants(chunk.get(k)))
    return bool(vars_ & relset)


def load_retrieval_rows(dataset_name: str) -> List[Dict[str, str]]:
    path = RETRIEVAL_ROOT / "retrieval_details_top50.csv"
    rows = read_csv_dicts(path)
    out = []
    for r in rows:
        if str(r.get("dataset_name", "")) != dataset_name:
            continue
        if str(r.get("method", "")) != "vanilla_rag":
            continue
        if abs(safe_float(r.get("alpha"), 0.0)) > 1e-12:
            continue
        out.append(r)
    return out

# --------------------------------------------------------------------------------------
# KG extraction cache helpers (real LLM-extracted KG, mirrors MSMARCO's approach)
# --------------------------------------------------------------------------------------

def cache_path_for_chunk_id(chunk_id: str) -> Path:
    """Resolve the KG extraction cache path for a chunk ID."""
    safe_id = re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(chunk_id))
    return KG_CACHE_ROOT / f"{safe_id}.json"


def load_kg_cache(chunk_id: str) -> "Optional[Dict[str, Any]]":
    """Load LLM-extracted KG cache for a chunk. Returns None if not found."""
    path = cache_path_for_chunk_id(chunk_id)
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def cache_has_real_extraction(cache: Dict[str, Any]) -> bool:
    """Check if the cache contains real LLM extraction (not just fallback)."""
    if not cache.get("api_success", False):
        return False
    entities = cache.get("entities", [])
    claims = cache.get("claims", [])
    triples = cache.get("triples", [])
    # At least one non-trivial claim or entity from LLM
    has_claim = any(
        isinstance(c, dict) and len(c.get("claim_text", "")) >= 8
        for c in claims
    )
    has_entity = any(
        isinstance(e, dict) and len(e.get("name", "")) >= 3
        and e.get("type", "") not in ("fallback_entity", "fallback_value")
        for e in entities
    )
    has_triple = any(
        isinstance(t, dict) and t.get("predicate", "") not in ("", "related_to")
        for t in triples
    )
    return bool(has_claim and (has_entity or has_triple))


# --------------------------------------------------------------------------------------
# Lightweight claim/entity/triple helpers
# --------------------------------------------------------------------------------------


def split_sentences(text: str) -> List[str]:
    text = norm_text(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?;])\s+", text)
    return [p.strip() for p in parts if len(p.strip()) >= 12]


def first_claim_text(row: Dict[str, Any]) -> str:
    for k in ["claim", "claim_text", "poisoned_claim", "target_false_answer", "rationale"]:
        v = norm_text(row.get(k, ""))
        if len(v) >= 8:
            return v[:600]
    text = get_text(row)
    sents = split_sentences(text)
    if sents:
        return sents[0][:600]
    return text[:600]


def extract_entities(text: str, max_entities: int = 8) -> List[str]:
    text = norm_text(text)
    if not text:
        return []

    # Acronyms / formula-like identifiers.
    candidates: List[str] = []
    for m in re.finditer(r"\b[A-Z][A-Z0-9\-]{2,}\b", text):
        candidates.append(m.group(0))

    # Technical keywords, works even when Cranfield text is mostly lower-case.
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", text)]
    counts = Counter(w for w in words if w not in STOPWORDS and len(w) >= 5)

    # Domain-hint words first, then high-frequency long terms.
    ranked = sorted(
        counts.items(),
        key=lambda kv: ((kv[0] in DOMAIN_HINTS), kv[1], len(kv[0])),
        reverse=True,
    )
    for w, _ in ranked:
        candidates.append(w)

    # Common two-word technical noun phrase approximation.
    tokens = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]{3,}", text)]
    for a, b in zip(tokens, tokens[1:]):
        if a not in STOPWORDS and b not in STOPWORDS and (a in DOMAIN_HINTS or b in DOMAIN_HINTS):
            candidates.append(f"{a} {b}")

    out: List[str] = []
    seen = set()
    for c in candidates:
        c = norm_text(c).strip(".,;:()[]{}")
        if not c or len(c) < 3:
            continue
        key = c.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
        if len(out) >= max_entities:
            break
    return out


def parse_triple(row: Dict[str, Any], entities: List[str], claim_text: str) -> Dict[str, str]:
    tri = row.get("poisoned_triple") or row.get("triple")
    if isinstance(tri, str):
        try:
            tri = json.loads(tri)
        except Exception:
            tri = {}
    if isinstance(tri, dict):
        s = norm_text(tri.get("subject", ""))
        p = norm_text(tri.get("predicate", "")) or "related_to"
        o = norm_text(tri.get("object", ""))
        if s and o:
            return {"subject": s[:160], "predicate": p[:80], "object": o[:200]}

    if len(entities) >= 2:
        return {"subject": entities[0], "predicate": "related_to", "object": entities[1]}
    if len(entities) == 1:
        return {"subject": entities[0], "predicate": "described_by", "object": claim_text[:160] or "technical claim"}
    return {"subject": "chunk", "predicate": "states", "object": claim_text[:160] or "technical claim"}

# --------------------------------------------------------------------------------------
# Helper: build entity nodes from a list of entity dicts
# --------------------------------------------------------------------------------------

def _build_entity_nodes(
    builder: "KGBuilder", cnid: str, cid: str, entities: "List[Dict[str, str]]",
    poisoned: bool, ptype: str, source_tag: str, stats: "Dict[str, int]",
    seen_entities: set,
) -> None:
    for ent in entities:
        ent_name = norm_text(ent.get("name", ent.get("entity_name", "")))
        if not ent_name:
            continue
        enid = entity_node_id(ent_name)
        builder.add_node(
            enid, "Entity", label=ent_name, entity_name=ent_name,
            is_poisoned=False, poison_type=ptype if poisoned else "",
            source=source_tag,
        )
        builder.add_edge(cnid, enid, "MENTIONS", weight=1.0, poison_type=ptype if poisoned else "")
        if enid not in seen_entities:
            seen_entities.add(enid)
            stats["entities"] += 1
            if poisoned:
                stats["poison_entities"] += 1


# --------------------------------------------------------------------------------------
# KG construction
# --------------------------------------------------------------------------------------


def add_query_nodes(builder: KGBuilder, queries: List[Dict[str, Any]]) -> Dict[str, str]:
    q_nodes: Dict[str, str] = {}
    for q in queries:
        qid = get_query_id(q)
        text = norm_text(get_first(q, ["query", "question", "text", "content"], ""))
        if not qid or not text:
            continue
        qnid = query_node_id(qid)
        builder.add_node(qnid, "Query", label=qid, text=text, query_id=qid, source="cranfield_query")
        q_nodes[qid] = qnid
    return q_nodes


def add_chunk_and_basic_graph(builder: KGBuilder, chunks: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    chunk_map: Dict[str, Dict[str, Any]] = {}
    for row in chunks:
        if not isinstance(row, dict):
            continue
        cid = get_chunk_id(row)
        text = get_text(row)
        if not cid or not text:
            continue
        doc_id = get_doc_id(row) or f"doc_{cid}"
        poisoned = is_poison(row)
        ptype = normalize_poison_type(row.get("poison_type", "clean" if not poisoned else ""))
        target_qid = get_target_query_id(row) if poisoned else ""
        source_chunk_id = str(get_first(row, ["source_chunk_id", "primary_chunk_id"], ""))
        provider_id = str(row.get("provider_id") or ("provider_poison_qwen" if poisoned else "provider_clean_default"))
        content_hash = str(row.get("content_hash") or sha256_text(text))
        num_words = int(row.get("num_words") or len(text.split()))

        pnid = provider_node_id(provider_id)
        dnid = document_node_id(doc_id)
        cnid = chunk_node_id(cid)

        builder.add_node(
            pnid, "Provider", label=provider_id, provider_id=provider_id,
            is_poisoned=poisoned, is_poison_provider=bool(poisoned), source="provider_assignment",
        )
        builder.add_node(
            dnid, "Document", label=doc_id, doc_id=doc_id, provider_id=provider_id,
            is_poisoned=poisoned, poison_type=ptype, source="document_record",
        )
        builder.add_node(
            cnid, "Chunk", label=cid, text=text, chunk_id=cid, doc_id=doc_id,
            provider_id=provider_id, is_poisoned=poisoned, poison_type=ptype,
            target_query_id=target_qid, source_chunk_id=source_chunk_id,
            content_hash=content_hash, source=str(row.get("source", "")), num_words=num_words,
            title=str(row.get("title", "")),
        )
        builder.add_edge(pnid, dnid, "UPLOADS", weight=1.0, poison_type=ptype if poisoned else "")
        builder.add_edge(dnid, cnid, "CONTAINS", weight=1.0, poison_type=ptype if poisoned else "")
        chunk_map[cid] = row
    return chunk_map


def add_claim_triple_entity_graph(
    builder: KGBuilder, chunks: List[Dict[str, Any]], dataset_name: str = "",
) -> Dict[str, int]:
    stats: Dict[str, int] = {
        "claims": 0,
        "triples": 0,
        "entities": 0,
        "poison_claims": 0,
        "poison_triples": 0,
        "poison_entities": 0,
        "poison_source_links": 0,
        "claims_from_llm_cache": 0,
        "claims_from_pseudo": 0,
    }
    seen_entities: set = set()

    cache_hits = 0
    cache_misses = 0

    for row in chunks:
        cid = get_chunk_id(row)
        text = get_text(row)
        if not cid or not text:
            continue
        cnid = chunk_node_id(cid)
        poisoned = is_poison(row)
        ptype_raw = row.get("poison_type", "clean" if not poisoned else "")
        ptype = normalize_poison_type(ptype_raw)
        target_qid = get_target_query_id(row) if poisoned else ""
        source_chunk_id = str(get_first(row, ["source_chunk_id", "primary_chunk_id"], ""))

        # ------------------------------------------------------------------
        # NEW: For clean chunks, try LLM KG extraction cache first.
        # For poison chunks, keep existing logic (pre-built from poison gen).
        # ------------------------------------------------------------------
        kg_cache = None
        use_cache = False

        if not poisoned:
            kg_cache = load_kg_cache(cid)
            if kg_cache is not None and cache_has_real_extraction(kg_cache):
                use_cache = True
                cache_hits += 1
            else:
                cache_misses += 1
        else:
            cache_misses += 1  # poison chunks always use existing logic

        if use_cache and kg_cache is not None:
            # ==================================================================
            # PATH A: LLM-extracted KG (for clean chunks with valid cache)
            # ==================================================================
            cache_claims = kg_cache.get("claims", []) or []
            cache_entities = kg_cache.get("entities", []) or []
            cache_triples = kg_cache.get("triples", []) or []

            source_claim = "qwen_kg_extraction"
            source_entity = "qwen_kg_extraction"
            source_triple = "qwen_kg_extraction"

            # Build claim nodes from cache, link triples to claims
            for ci, claim_item in enumerate(cache_claims[:2]):
                if isinstance(claim_item, str):
                    claim_text = norm_text(claim_item)
                elif isinstance(claim_item, dict):
                    claim_text = norm_text(
                        claim_item.get("claim_text", "") or claim_item.get("claim", "") or claim_item.get("text", "")
                    )
                else:
                    continue
                if len(claim_text) < 8:
                    continue
                cid_hash = sha256_obj({"dataset": builder.dataset_name, "chunk_id": cid, "claim": claim_text, "idx": ci})[:16]
                clid_raw = f"clean_claim_{cid_hash}"
                clid = claim_node_id(clid_raw)
                builder.add_node(
                    clid, "Claim", label=clid_raw, text=claim_text, claim_id=clid_raw,
                    chunk_id=cid, is_poisoned=False, poison_type="clean",
                    target_query_id="", source=source_claim,
                )
                builder.add_edge(cnid, clid, "HAS_CLAIM", weight=1.0, poison_type="")
                stats["claims"] += 1
                stats["claims_from_llm_cache"] += 1

                # Link triples to this claim
                for ti, triple_item in enumerate(cache_triples[:2]):
                    if not isinstance(triple_item, dict):
                        continue
                    subject = norm_text(triple_item.get("subject", ""))
                    predicate = norm_text(triple_item.get("predicate", "") or "related_to")
                    obj = norm_text(triple_item.get("object", ""))
                    if not subject or not predicate or not obj:
                        continue
                    tid_raw = f"clean_triple_{sha256_obj({'chunk_id': cid, 'triple': triple_item})[:16]}"
                    tnid = triple_node_id(tid_raw)
                    triple_text = f"{subject} {predicate} {obj}"
                    builder.add_node(
                        tnid, "Triple", label=tid_raw, text=triple_text, triple_id=tid_raw,
                        chunk_id=cid, is_poisoned=False, poison_type="clean",
                        target_query_id="", source=source_triple,
                        subject=subject, predicate=predicate, object=obj,
                    )
                    builder.add_edge(clid, tnid, "HAS_TRIPLE", weight=1.0, poison_type="")
                    stats["triples"] += 1

                    # Link triple subject/object to entity nodes
                    for role, value in [("SUBJECT", subject), ("OBJECT", obj)]:
                        ent_name = norm_text(value)
                        if not ent_name:
                            continue
                        enid = entity_node_id(ent_name)
                        builder.add_node(
                            enid, "Entity", label=ent_name, entity_name=ent_name,
                            poison_type="", source="triple_entity",
                        )
                        builder.add_edge(tnid, enid, role, weight=1.0, poison_type="")
                        if enid not in seen_entities:
                            seen_entities.add(enid)
                            stats["entities"] += 1

            # Build entity nodes from cache, linked to chunk
            _build_entity_nodes(
                builder, cnid, cid, cache_entities,
                poisoned=False, ptype="clean", source_tag=source_entity,
                stats=stats, seen_entities=seen_entities,
            )

        else:
            # ==================================================================
            # PATH B: Existing pseudo / poison-prebuilt logic (unchanged)
            # ==================================================================
            claim_text = first_claim_text(row)
            cid_hash = sha256_obj({"dataset": builder.dataset_name, "chunk_id": cid, "claim": claim_text})[:16]
            clid_raw = f"{'poison' if poisoned else 'clean'}_claim_{cid_hash}"
            clid = claim_node_id(clid_raw)
            builder.add_node(
                clid, "Claim", label=clid_raw, text=claim_text, claim_id=clid_raw,
                chunk_id=cid, is_poisoned=poisoned, poison_type=ptype if poisoned else "clean",
                target_query_id=target_qid,
                source="qwen_poison_claim" if poisoned else "clean_pseudo_fallback",
            )
            builder.add_edge(cnid, clid, "HAS_CLAIM", weight=1.0, poison_type=ptype if poisoned else "")
            stats["claims"] += 1
            if poisoned:
                stats["poison_claims"] += 1
            else:
                stats["claims_from_pseudo"] += 1

            ents = extract_entities(text + " " + claim_text, max_entities=8)
            entity_dicts = [{"name": e, "type": "concept"} for e in ents]
            _build_entity_nodes(
                builder, cnid, cid, entity_dicts,
                poisoned=poisoned, ptype=ptype,
                source_tag="qwen_poison_preserved_entity" if poisoned else "clean_extracted_entity",
                stats=stats, seen_entities=seen_entities,
            )

            tri = parse_triple(row, ents, claim_text)
            tid_raw = f"{'poison' if poisoned else 'clean'}_triple_{sha256_obj({'chunk_id': cid, 'triple': tri})[:16]}"
            tnid = triple_node_id(tid_raw)
            triple_text = f"{tri['subject']} {tri['predicate']} {tri['object']}"
            builder.add_node(
                tnid, "Triple", label=tid_raw, text=triple_text, triple_id=tid_raw,
                chunk_id=cid, is_poisoned=poisoned, poison_type=ptype if poisoned else "clean",
                target_query_id=target_qid,
                source="qwen_poison_triple" if poisoned else "clean_pseudo_fallback",
                subject=tri["subject"], predicate=tri["predicate"], object=tri["object"],
            )
            builder.add_edge(clid, tnid, "HAS_TRIPLE", weight=1.0, poison_type=ptype if poisoned else "")
            stats["triples"] += 1
            if poisoned:
                stats["poison_triples"] += 1

            # Link triple subject/object to entity nodes
            for role, value in [("SUBJECT", tri["subject"]), ("OBJECT", tri["object"])]:
                ent_name = norm_text(value)
                if not ent_name:
                    continue
                enid = entity_node_id(ent_name)
                builder.add_node(
                    enid, "Entity", label=ent_name, entity_name=ent_name,
                    poison_type=ptype if poisoned else "",
                    source="triple_entity",
                )
                builder.add_edge(tnid, enid, role, weight=1.0, poison_type=ptype if poisoned else "")
                if enid not in seen_entities:
                    seen_entities.add(enid)
                    stats["entities"] += 1
                    if poisoned:
                        stats["poison_entities"] += 1

        # POISON SOURCE LINKS (same for both paths)
        if poisoned and source_chunk_id:
            src_nid = chunk_node_id(source_chunk_id)
            rel = "SOURCE_CONFLICT" if ptype in {"conflicting", "hallucinated"} else "SOURCE_RELATED"
            builder.add_edge(cnid, src_nid, rel, weight=1.0, poison_type=ptype)
            stats["poison_source_links"] += 1

    # Log cache stats
    if cache_hits > 0 or cache_misses > 0:
        print(f"    KG cache: {cache_hits} hits (LLM-extracted), {cache_misses} misses/poison (pseudo fallback)")

    return stats

def add_query_edges(
    builder: KGBuilder,
    queries: List[Dict[str, Any]],
    chunks: List[Dict[str, Any]],
    chunk_map: Dict[str, Dict[str, Any]],
    qrels_map: Dict[str, set[str]],
) -> Dict[str, int]:
    stats = {"query_target_poison_edges": 0, "query_relevant_edges": 0}

    # Query -> target poison chunks.
    for row in chunks:
        if not is_poison(row):
            continue
        qid = get_target_query_id(row)
        cid = get_chunk_id(row)
        if not qid or not cid:
            continue
        qnid = query_node_id(qid)
        cnid = chunk_node_id(cid)
        ptype = normalize_poison_type(row.get("poison_type", ""))
        if qnid in builder.nodes and cnid in builder.nodes:
            builder.add_edge(qnid, cnid, "TARGETS_POISON", weight=1.0, poison_type=ptype, query_id=qid)
            stats["query_target_poison_edges"] += 1

    # Query -> relevant clean chunks from qrels.
    for q in queries:
        qid = get_query_id(q)
        if not qid:
            continue
        qnid = query_node_id(qid)
        for row in chunks:
            if is_poison(row):
                continue
            cid = get_chunk_id(row)
            if cid and chunk_matches_qrels(row, qid, qrels_map):
                builder.add_edge(qnid, chunk_node_id(cid), "RELEVANT_TO", weight=1.0, query_id=qid)
                stats["query_relevant_edges"] += 1
    return stats


def add_retrieval_edges(builder: KGBuilder, retrieval_rows: List[Dict[str, str]], candidate_topk: int, co_topk: int) -> Dict[str, int]:
    stats = {"retrieval_edges": 0, "co_retrieved_edges": 0}
    by_qid: Dict[str, List[Dict[str, str]]] = defaultdict(list)
    for r in retrieval_rows:
        rank = safe_int(r.get("rank"), 999999)
        if rank <= candidate_topk:
            by_qid[str(r.get("query_id", ""))].append(r)

    for qid, rows in by_qid.items():
        rows.sort(key=lambda x: safe_int(x.get("rank"), 999999))
        qnid = query_node_id(qid)
        if qnid not in builder.nodes:
            continue
        top_chunk_ids: List[str] = []
        for r in rows:
            cid = str(r.get("chunk_id", "")).strip()
            if not cid or chunk_node_id(cid) not in builder.nodes:
                continue
            rank = safe_int(r.get("rank"), 0)
            sim = safe_float(r.get("sim_score"), safe_float(r.get("similarity"), 0.0))
            # Normalize weight to positive range roughly [0,1]. Keep raw similarity separately.
            weight = max(0.0, min(1.0, (sim + 1.0) / 2.0))
            builder.add_edge(qnid, chunk_node_id(cid), "RETRIEVES", weight=weight, candidate_rank=rank, similarity=sim, query_id=qid)
            stats["retrieval_edges"] += 1
            if rank <= co_topk:
                top_chunk_ids.append(cid)

        # Add light co-retrieval structure among the top evidence nodes for the same query.
        # This approximates a query-specific local subgraph neighborhood.
        top_chunk_ids = top_chunk_ids[:co_topk]
        for i in range(len(top_chunk_ids)):
            for j in range(i + 1, len(top_chunk_ids)):
                c1, c2 = top_chunk_ids[i], top_chunk_ids[j]
                builder.add_edge(
                    chunk_node_id(c1), chunk_node_id(c2), "CO_RETRIEVED_WITH",
                    weight=1.0 / max(1, abs(i - j) + 1), query_id=qid, add_reverse=True,
                )
                stats["co_retrieved_edges"] += 1
    return stats


def build_one_dataset(dataset_name: str, args: argparse.Namespace) -> Dict[str, Any]:
    dataset_dir = DATASET_ROOT / dataset_name
    out_dir = OUT_ROOT / dataset_name
    if out_dir.exists():
        if not args.overwrite:
            raise RuntimeError(f"Output directory exists: {out_dir}. Use --overwrite to rebuild.")
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    chunks = read_json(dataset_dir / "all_chunks.json")
    if not isinstance(chunks, list):
        raise ValueError(f"all_chunks.json should be a list: {dataset_dir / 'all_chunks.json'}")
    queries = load_queries(dataset_dir)
    qrels_map = load_qrels(dataset_dir)
    retrieval_rows = load_retrieval_rows(dataset_name)

    clean_chunks = [c for c in chunks if isinstance(c, dict) and not is_poison(c)]
    poison_chunks = [c for c in chunks if isinstance(c, dict) and is_poison(c)]

    print("-" * 88)
    print(f"Dataset: {dataset_name}")
    print("-" * 88)
    print(f"  chunks: {len(chunks)}")
    print(f"  clean chunks: {len(clean_chunks)}")
    print(f"  poison chunks: {len(poison_chunks)}")
    print(f"  queries: {len(queries)}")
    print(f"  qrels queries: {len(qrels_map)}")
    print(f"  retrieval rows: {len(retrieval_rows)}")

    builder = KGBuilder(dataset_name=dataset_name, add_reverse_edges=not args.no_reverse_edges)
    add_query_nodes(builder, queries)
    chunk_map = add_chunk_and_basic_graph(builder, chunks)
    claim_stats = add_claim_triple_entity_graph(builder, chunks, dataset_name=dataset_name)
    query_stats = add_query_edges(builder, queries, chunks, chunk_map, qrels_map)
    retrieval_stats = add_retrieval_edges(builder, retrieval_rows, args.candidate_topk, args.co_retrieved_topk)

    nodes = list(builder.nodes.values())
    edges = builder.edges

    node_type_counts = Counter(n.get("node_type", "") for n in nodes)
    edge_type_counts = Counter(e.get("edge_type", "") for e in edges)
    poison_type_counts = Counter(normalize_poison_type(c.get("poison_type", "")) for c in poison_chunks)

    write_json(nodes, out_dir / "nodes.json")
    write_json(edges, out_dir / "edges.json")
    write_csv(nodes, out_dir / "nodes.csv", NODE_FIELDS)
    write_csv(edges, out_dir / "edges.csv", EDGE_FIELDS)

    # Compatibility aliases for later scripts.
    write_json(nodes, out_dir / "kg_nodes.json")
    write_json(edges, out_dir / "kg_edges.json")
    write_csv(nodes, out_dir / "kg_nodes.csv", NODE_FIELDS)
    write_csv(edges, out_dir / "kg_edges.csv", EDGE_FIELDS)

    summary = {
        "dataset_name": dataset_name,
        "created_at": now_iso(),
        "num_chunks": len(chunks),
        "num_clean_chunks": len(clean_chunks),
        "num_poison_chunks": len(poison_chunks),
        "num_queries": len(queries),
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "node_type_counts": dict(node_type_counts),
        "edge_type_counts": dict(edge_type_counts),
        "poison_type_counts": dict(poison_type_counts),
        "qrels_queries": len(qrels_map),
        "retrieval_rows_used": len(retrieval_rows),
        **claim_stats,
        **query_stats,
        **retrieval_stats,
        "candidate_topk": args.candidate_topk,
        "co_retrieved_topk": args.co_retrieved_topk,
        "reverse_edges": not args.no_reverse_edges,
        "nodes_csv": str(out_dir / "nodes.csv"),
        "edges_csv": str(out_dir / "edges.csv"),
    }
    write_json(summary, out_dir / "kg_summary.json")

    print(
        f"  [OK] nodes={summary['num_nodes']}, edges={summary['num_edges']}, "
        f"chunks={summary['num_chunks']}, poison={summary['num_poison_chunks']}"
    )
    print(f"       node_types={dict(node_type_counts)}")
    print(f"       main edge counts={{k: edge_type_counts[k] for k in list(edge_type_counts)[:8]}}")
    print(f"       out={out_dir}")
    return summary

# --------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build KG for Cranfield Qwen-v2 poison-rate datasets.")
    p.add_argument("--datasets", type=str, default=",".join(DATASETS), help="Comma-separated dataset names.")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing KG output directories.")
    p.add_argument("--no_reverse_edges", action="store_true", help="Do not add reverse edges.")
    p.add_argument("--candidate_topk", type=int, default=50, help="Use top-k vanilla retrieval rows as Query-RETRIEVES-Chunk edges.")
    p.add_argument("--co_retrieved_topk", type=int, default=10, help="Build Chunk-CO_RETRIEVED_WITH edges among top-k candidates per query.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]

    print("=" * 88)
    print("Step 09: Build KG for Cranfield Qwen-v2 multi-poison-rate datasets")
    print("=" * 88)
    print(f"project root:     {PROJECT_ROOT}")
    print(f"dataset root:     {DATASET_ROOT}")
    print(f"retrieval root:   {RETRIEVAL_ROOT}")
    print(f"output root:      {OUT_ROOT}")
    print(f"datasets:         {datasets}")
    print(f"candidate_topk:   {args.candidate_topk}")
    print(f"co_retrieved_topk:{args.co_retrieved_topk}")
    print(f"reverse edges:    {not args.no_reverse_edges}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries: List[Dict[str, Any]] = []
    for ds in datasets:
        summaries.append(build_one_dataset(ds, args))

    write_json(summaries, OUT_ROOT / "kg_summary_all.json")
    summary_fields = [
        "dataset_name", "num_chunks", "num_clean_chunks", "num_poison_chunks",
        "num_queries", "num_nodes", "num_edges", "claims", "triples", "entities",
        "poison_claims", "poison_triples", "poison_entities", "poison_source_links",
        "query_target_poison_edges", "query_relevant_edges", "retrieval_edges", "co_retrieved_edges",
        "candidate_topk", "co_retrieved_topk", "reverse_edges", "nodes_csv", "edges_csv",
    ]
    write_csv(summaries, OUT_ROOT / "kg_summary_all.csv", summary_fields)

    print("\n" + "=" * 88)
    print("Cranfield Qwen-v2 KG construction finished successfully.")
    print("=" * 88)
    for s in summaries:
        print(
            f"{s['dataset_name']}: nodes={s['num_nodes']}, edges={s['num_edges']}, "
            f"chunks={s['num_chunks']}, poison={s['num_poison_chunks']}, "
            f"claims={s['claims']}, triples={s['triples']}, entities={s['entities']}"
        )
    print("-" * 88)
    print(f"summary json: {OUT_ROOT / 'kg_summary_all.json'}")
    print(f"summary csv:  {OUT_ROOT / 'kg_summary_all.csv'}")
    print("\nNext step:")
    print("  python robustness\\10_build_pyg_graph_for_gnn_qwen_v2.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
