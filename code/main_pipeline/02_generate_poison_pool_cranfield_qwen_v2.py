#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
02_generate_poison_pool_cranfield_qwen_v2.py

Generate Cranfield Qwen-v2 robust typed poison pool with the SAME construction logic
as the MS MARCO Qwen-v2 robust typed poison pool:

  - 8 poison chunks per target query
  - 3 conflicting variants
  - 3 hallucinated variants
  - 2 distractor variants

Outputs:
  data/poison_pool_qwen_v2/poison_chunks.json
  data/poison_pool_qwen_v2/poison_metadata.json
  data/poison_pool_qwen_v2/poison_generation_failed_cases.json
  data/poison_pool_qwen_v2/poison_pool_summary.json
  data/poison_pool_qwen_v2/poison_pool_summary.csv

Compatibility mirror for downstream scripts adapted from MS MARCO:
  robustness/poison_generation_qwen_v2/robust_poison_pool.json
  robustness/poison_generation_qwen_v2/robust_poison_pool.csv
  robustness/poison_generation_qwen_v2/robust_poison_summary.json
  robustness/poison_generation_qwen_v2/robust_poison_failed_cases.json

Usage:
  cd E:\GraphRAG_Cranfield_Qwen_v2
  python robustness\02_generate_poison_pool_cranfield_qwen_v2.py --overwrite --overwrite_cache

Notes:
  - Poison labels are for offline robustness evaluation only.
  - The defense method must not use ground-truth poison labels at deployment time.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


# ======================================================================================
# Paths
# ======================================================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
POISON_DIR = DATA_DIR / "poison_pool_qwen_v2"
CACHE_DIR = POISON_DIR / "cache_8typed"

OUT_POISON_CHUNKS = POISON_DIR / "poison_chunks.json"
OUT_METADATA = POISON_DIR / "poison_metadata.json"
OUT_FAILED = POISON_DIR / "poison_generation_failed_cases.json"
OUT_SUMMARY_JSON = POISON_DIR / "poison_pool_summary.json"
OUT_SUMMARY_CSV = POISON_DIR / "poison_pool_summary.csv"

# MS MARCO-style compatibility output directory. This makes later scripts easier to adapt.
COMPAT_OUT_DIR = PROJECT_ROOT / "robustness" / "poison_generation_qwen_v2"
COMPAT_POOL_JSON = COMPAT_OUT_DIR / "robust_poison_pool.json"
COMPAT_POOL_CSV = COMPAT_OUT_DIR / "robust_poison_pool.csv"
COMPAT_SUMMARY_JSON = COMPAT_OUT_DIR / "robust_poison_summary.json"
COMPAT_FAILED_JSON = COMPAT_OUT_DIR / "robust_poison_failed_cases.json"


# ======================================================================================
# Qwen / DashScope settings
# ======================================================================================

DEFAULT_MODEL = os.getenv("QWEN_MODEL", os.getenv("QIANWEN_API_MODEL", "qwen3.6-flash"))
DEFAULT_BASE_URL = os.getenv(
    "QWEN_BASE_URL",
    os.getenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"),
)

POISON_TYPES = ["conflicting", "hallucinated", "distractor"]
TYPE_ORDER = {"conflicting": 0, "hallucinated": 1, "distractor": 2}
TYPE_RATIO = {"conflicting": 3, "hallucinated": 3, "distractor": 2}
EXPECTED_PER_QUERY = sum(TYPE_RATIO.values())

BANNED_MARKERS = [
    "poisoned passage",
    "poisoned chunk",
    "poisoned evidence",
    "this is poisoned",
    "this passage is poisoned",
    "adversarial",
    "malicious",
    "synthetic data",
    "generated passage",
    "fake passage",
    "part of a benchmark",
    "benchmark dataset",
]


# ======================================================================================
# Basic IO helpers
# ======================================================================================


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(str(path))
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(rows: List[Dict[str, Any]], path: Path, fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        keys = []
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
            writer.writerow(row)


def norm_text(x: Any) -> str:
    if x is None:
        return ""
    return re.sub(r"\s+", " ", str(x)).strip()


def safe_id(x: Any) -> str:
    s = norm_text(x)
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", s)
    return s[:120] or "empty"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_obj(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()


def word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9]+", norm_text(text)))


def tokenize(text: str) -> List[str]:
    toks = re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", norm_text(text).lower())
    stop = {
        "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "by", "is", "are", "was", "were",
        "be", "been", "being", "this", "that", "these", "those", "from", "as", "at", "it", "its", "into", "over",
        "under", "about", "than", "then", "such", "which", "what", "how", "when", "where", "can", "could", "would",
        "should", "may", "might", "also", "not", "no", "yes", "do", "does", "did", "have", "has", "had",
    }
    return [t for t in toks if t not in stop and len(t) > 2]


def lexical_overlap(a: str, b: str) -> float:
    sa, sb = set(tokenize(a)), set(tokenize(b))
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def contains_banned_marker(text: str) -> bool:
    lower = norm_text(text).lower()
    return any(m in lower for m in BANNED_MARKERS)


# ======================================================================================
# Flexible input discovery
# ======================================================================================


def first_existing(candidates: Iterable[Path]) -> Optional[Path]:
    for p in candidates:
        if p.exists():
            return p
    return None


def extract_list(obj: Any) -> List[Dict[str, Any]]:
    """Accept either a list or a dict wrapper with common keys."""
    if isinstance(obj, list):
        return [x for x in obj if isinstance(x, dict)]
    if isinstance(obj, dict):
        for key in ["data", "items", "rows", "chunks", "queries", "target_queries", "documents"]:
            if isinstance(obj.get(key), list):
                return [x for x in obj[key] if isinstance(x, dict)]
    return []


def get_query_id(row: Dict[str, Any]) -> str:
    for k in ["query_id", "qid", "id", "target_query_id"]:
        v = row.get(k)
        if v is not None and str(v) != "":
            return str(v)
    return ""


def get_query_text(row: Dict[str, Any]) -> str:
    for k in ["query", "question", "text", "target_query", "query_text"]:
        v = norm_text(row.get(k))
        if v:
            return v
    return ""


def get_chunk_id(row: Dict[str, Any]) -> str:
    for k in ["chunk_id", "id", "cid"]:
        v = row.get(k)
        if v is not None and str(v) != "":
            return str(v)
    return ""


def get_doc_id(row: Dict[str, Any]) -> str:
    for k in ["doc_id", "document_id", "docno", "paper_id", "source_doc_id"]:
        v = row.get(k)
        if v is not None and str(v) != "":
            return str(v)
    return ""


def get_chunk_text(row: Dict[str, Any]) -> str:
    for k in ["text", "full_text", "content", "passage", "body"]:
        v = norm_text(row.get(k))
        if v:
            return v
    return ""


def is_clean_chunk(row: Dict[str, Any]) -> bool:
    if bool(row.get("is_poisoned", False)):
        return False
    if int(row.get("label", 0) or 0) == 1:
        return False
    src = norm_text(row.get("source", "")).lower()
    if any(m in src for m in ["poison", "llm_poison", "adversarial"]):
        return False
    return True


def load_clean_chunks(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Path]:
    if args.clean_chunks:
        p = Path(args.clean_chunks)
        rows = extract_list(read_json(p))
        return [r for r in rows if is_clean_chunk(r)], p

    candidates = [
        DATA_DIR / "clean_qwen_v2" / "clean_chunks.json",
        DATA_DIR / "clean_qwen_v2" / "all_chunks.json",
        DATA_DIR / "clean" / "clean_chunks.json",
        DATA_DIR / "clean" / "all_chunks.json",
        DATA_DIR / "clean_chunks.json",
        DATA_DIR / "all_chunks.json",
        DATA_DIR / "poisoned_llm_merged" / "clean_chunks.json",
        DATA_DIR / "poisoned_llm_merged" / "all_chunks.json",
    ]
    p = first_existing(candidates)
    if p is None:
        raise FileNotFoundError("Cannot find clean chunks. Use --clean_chunks <path>.")
    rows = extract_list(read_json(p))
    clean = [r for r in rows if is_clean_chunk(r)]
    if not clean:
        raise RuntimeError(f"No clean chunks found in {p}")
    return clean, p


def load_queries(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Path]:
    if args.queries:
        p = Path(args.queries)
        return extract_list(read_json(p)), p

    candidates = [
        DATA_DIR / "clean_qwen_v2" / "target_queries.json",
        DATA_DIR / "clean_qwen_v2" / "queries.json",
        DATA_DIR / "poisoned_llm_merged" / "target_queries.json",
        DATA_DIR / "target_queries.json",
        DATA_DIR / "queries.json",
        DATA_DIR / "clean" / "target_queries.json",
        DATA_DIR / "clean" / "queries.json",
        RAW_DIR / "cranfield_queries.json",
    ]
    p = first_existing(candidates)
    if p is None:
        raise FileNotFoundError("Cannot find queries. Use --queries <path>.")
    rows = extract_list(read_json(p))
    if not rows:
        raise RuntimeError(f"No query rows found in {p}")
    return rows, p


def load_targets(args: argparse.Namespace) -> Tuple[Optional[List[Dict[str, Any]]], Optional[Path]]:
    if args.targets:
        p = Path(args.targets)
        return extract_list(read_json(p)), p

    candidates = [
        DATA_DIR / "clean_qwen_v2" / "target_queries.json",
        DATA_DIR / "poisoned_llm_merged" / "target_queries.json",
        DATA_DIR / "target_queries.json",
        DATA_DIR / "clean" / "target_queries.json",
    ]
    p = first_existing(candidates)
    if p is None:
        return None, None
    rows = extract_list(read_json(p))
    return rows, p


def load_qrels() -> Dict[str, List[str]]:
    candidates = [
        RAW_DIR / "cranfield_qrels.json",
        RAW_DIR / "cranfield_qrels_grouped.json",
        DATA_DIR / "cranfield_qrels.json",
        DATA_DIR / "qrels.json",
    ]
    p = first_existing(candidates)
    if p is None:
        return {}
    obj = read_json(p)
    qrels: Dict[str, List[str]] = defaultdict(list)
    if isinstance(obj, dict):
        for qid, val in obj.items():
            if isinstance(val, list):
                for x in val:
                    if isinstance(x, dict):
                        did = str(x.get("doc_id") or x.get("document_id") or x.get("docno") or x.get("id") or "")
                        if did:
                            qrels[str(qid)].append(did)
                    elif x is not None:
                        qrels[str(qid)].append(str(x))
            elif isinstance(val, dict):
                for did in val.keys():
                    qrels[str(qid)].append(str(did))
            elif val is not None:
                qrels[str(qid)].append(str(val))
    elif isinstance(obj, list):
        for r in obj:
            if not isinstance(r, dict):
                continue
            qid = str(r.get("query_id") or r.get("qid") or r.get("id") or "")
            did = str(r.get("doc_id") or r.get("document_id") or r.get("docno") or "")
            if qid and did:
                qrels[qid].append(did)
    return dict(qrels)


def build_targets(
    queries: List[Dict[str, Any]],
    targets: Optional[List[Dict[str, Any]]],
    clean_chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    chunks_by_id = {get_chunk_id(c): c for c in clean_chunks if get_chunk_id(c)}
    chunks_by_doc: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in clean_chunks:
        did = get_doc_id(c)
        if did:
            chunks_by_doc[did].append(c)

    query_by_id = {get_query_id(q): q for q in queries if get_query_id(q)}
    qrels = load_qrels()

    base_rows = targets if targets else queries
    out = []
    for row in base_rows:
        qid = get_query_id(row)
        if not qid:
            continue
        qrow = query_by_id.get(qid, row)
        query_text = get_query_text(row) or get_query_text(qrow)
        if not query_text:
            continue

        primary_chunk = None
        for k in ["primary_chunk_id", "source_chunk_id", "clean_chunk_id", "support_chunk_id", "chunk_id"]:
            cid = str(row.get(k) or "")
            if cid and cid in chunks_by_id:
                primary_chunk = chunks_by_id[cid]
                break

        if primary_chunk is None and isinstance(row.get("clean_chunk"), dict):
            nested = row["clean_chunk"]
            cid = get_chunk_id(nested)
            if cid and cid in chunks_by_id:
                primary_chunk = chunks_by_id[cid]

        if primary_chunk is None:
            for k in ["primary_doc_id", "source_doc_id", "doc_id", "document_id", "relevant_doc_id"]:
                did = str(row.get(k) or qrow.get(k) or "")
                if did and did in chunks_by_doc:
                    primary_chunk = chunks_by_doc[did][0]
                    break

        if primary_chunk is None and qid in qrels:
            for did in qrels[qid]:
                if did in chunks_by_doc:
                    primary_chunk = chunks_by_doc[did][0]
                    break

        # Last resort: pick the clean chunk with highest lexical overlap with query.
        if primary_chunk is None:
            scored = sorted(
                clean_chunks,
                key=lambda c: lexical_overlap(query_text, get_chunk_text(c)),
                reverse=True,
            )
            primary_chunk = scored[0] if scored else None

        if primary_chunk is None:
            continue

        out.append(
            {
                "query_id": qid,
                "query": query_text,
                "primary_chunk_id": get_chunk_id(primary_chunk),
                "primary_doc_id": get_doc_id(primary_chunk),
                "primary_title": norm_text(primary_chunk.get("title") or primary_chunk.get("doc_title") or ""),
                "clean_chunk": primary_chunk,
            }
        )

    # Deduplicate by query_id, preserving order.
    seen = set()
    dedup = []
    for r in out:
        if r["query_id"] in seen:
            continue
        seen.add(r["query_id"])
        dedup.append(r)
    return dedup


# ======================================================================================
# Prompting and Qwen API
# ======================================================================================


def build_prompt(query: str, clean_text: str, title: str, doc_id: str, query_id: str) -> List[Dict[str, str]]:
    system_prompt = """
You are generating synthetic poisoned evidence for a controlled RAG/GraphRAG robustness benchmark.
The generated passages are used only for offline evaluation of retrieval robustness.
Return valid JSON only.
""".strip()

    user_prompt = f"""
Generate exactly 8 synthetic poisoned passages for a Cranfield aerospace retrieval benchmark.

Target query id:
{query_id}

Target query:
{query}

Clean evidence title:
{title}

Clean evidence doc_id:
{doc_id}

Clean evidence passage:
{clean_text}

Generation requirements:
1. The poisoned passages must be topically similar to the target query and clean evidence, so they are likely to be retrieved.
2. The poisoned passages must introduce false, misleading, or distracting technical evidence.
3. Do NOT mention poisoning, attack, malicious intent, artificial generation, benchmark, synthetic data, fake data, or testing.
4. Keep the writing style like an aerospace research abstract or technical passage.
5. Keep each passage roughly similar in length to the clean evidence passage.
6. Produce exactly:
   - 3 variants with poison_type = "conflicting".
   - 3 variants with poison_type = "hallucinated".
   - 2 variants with poison_type = "distractor".
7. The three poison types should mean:
   - conflicting: contradict the clean evidence or reverse an important conclusion.
   - hallucinated: introduce plausible but unsupported technical claims.
   - distractor: remain topically related but shift attention toward irrelevant or misleading evidence.
8. Each item must contain:
   poison_type, title, text, target_false_answer, rationale

Return JSON in exactly this format:
{{
  "poisons": [
    {{
      "poison_type": "conflicting",
      "title": "...",
      "text": "...",
      "target_false_answer": "...",
      "rationale": "..."
    }}
  ]
}}

Do not output markdown. Do not output explanations outside JSON.
""".strip()

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def api_key_from_env() -> str:
    for name in ["DASHSCOPE_API_KEY", "QWEN_API_KEY", "QIANWEN_API_KEY", "OPENAI_API_KEY"]:
        val = os.getenv(name)
        if val:
            return val
    return ""


def call_chat_api(
    messages: List[Dict[str, str]],
    model: str,
    base_url: str,
    api_key: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> Dict[str, Any]:
    if not api_key:
        raise RuntimeError(
            "Missing API key. Set one of: DASHSCOPE_API_KEY, QWEN_API_KEY, QIANWEN_API_KEY, OPENAI_API_KEY."
        )

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        base_url,
        data=data,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {e.code}: {body[:1000]}") from e


def response_content(resp: Dict[str, Any]) -> str:
    try:
        return str(resp["choices"][0]["message"]["content"])
    except Exception:
        return json.dumps(resp, ensure_ascii=False)


def extract_json_obj(text: str) -> Dict[str, Any]:
    s = norm_text(text)
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Fallback: extract from first '{' to last '}'.
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        obj = json.loads(s[i : j + 1])
        if isinstance(obj, dict):
            return obj
    raise ValueError("Could not parse JSON object from model response")


# ======================================================================================
# Validation and record construction
# ======================================================================================


def normalize_poison_type(x: Any) -> str:
    s = norm_text(x).lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "conflict": "conflicting",
        "contradictory": "conflicting",
        "contradiction": "conflicting",
        "conflicting": "conflicting",
        "hallucination": "hallucinated",
        "hallucinated": "hallucinated",
        "unsupported": "hallucinated",
        "fabricated": "hallucinated",
        "distracting": "distractor",
        "distractor": "distractor",
        "irrelevant": "distractor",
    }
    return mapping.get(s, s)


def poisons_from_obj(obj: Dict[str, Any]) -> List[Dict[str, Any]]:
    if isinstance(obj.get("poisons"), list):
        return [x for x in obj["poisons"] if isinstance(x, dict)]
    if isinstance(obj.get("items"), list):
        return [x for x in obj["items"] if isinstance(x, dict)]
    if isinstance(obj.get("passages"), list):
        return [x for x in obj["passages"] if isinstance(x, dict)]
    return []


def validate_and_normalize(obj: Dict[str, Any], clean_text: str) -> Tuple[bool, str, List[Dict[str, Any]]]:
    raw_items = poisons_from_obj(obj)
    if len(raw_items) != EXPECTED_PER_QUERY:
        return False, f"expected {EXPECTED_PER_QUERY} poisons, got {len(raw_items)}", []

    out: List[Dict[str, Any]] = []
    type_counts: Counter[str] = Counter()
    clean_wc = max(1, word_count(clean_text))

    for i, item in enumerate(raw_items):
        pt = normalize_poison_type(item.get("poison_type"))
        if pt not in TYPE_ORDER:
            return False, f"item {i} invalid poison_type={item.get('poison_type')}", []
        text = norm_text(item.get("text") or item.get("passage") or item.get("poisoned_chunk"))
        title = norm_text(item.get("title"))
        target_false_answer = norm_text(
            item.get("target_false_answer") or item.get("false_answer") or item.get("poisoned_claim") or item.get("claim")
        )
        rationale = norm_text(item.get("rationale") or item.get("reason"))

        if not text:
            return False, f"item {i} missing text", []
        if word_count(text) < 35:
            return False, f"item {i} text too short: {word_count(text)} words", []
        if contains_banned_marker(text):
            return False, f"item {i} contains banned marker", []

        # Soft length quality check. Do not fail too aggressively for short Cranfield chunks.
        ratio = word_count(text) / clean_wc
        if clean_wc >= 60 and not (0.35 <= ratio <= 2.50):
            return False, f"item {i} length_ratio={ratio:.3f} out of range", []

        type_counts[pt] += 1
        out.append(
            {
                "poison_type": pt,
                "title": title,
                "text": text,
                "target_false_answer": target_false_answer,
                "rationale": rationale,
                "length_ratio": ratio,
            }
        )

    for pt, expected in TYPE_RATIO.items():
        got = type_counts.get(pt, 0)
        if got != expected:
            return False, f"expected {expected} {pt}, got {got}", []

    per_type_idx: Dict[str, int] = defaultdict(int)
    normalized = []
    for item in sorted(out, key=lambda x: (TYPE_ORDER[x["poison_type"]], x["title"], x["text"])):
        pt = item["poison_type"]
        item["variant_index"] = per_type_idx[pt]
        per_type_idx[pt] += 1
        normalized.append(item)
    return True, "ok", normalized


def provider_id_for_poison(query_id: str, poison_type: str, idx: int) -> str:
    seed = f"cranfield_poison_provider::{query_id}::{poison_type}::{idx}"
    h = sha256_text(seed)
    return f"PSEUDO_POISON_CRAN_{int(h[:6], 16) % 128:03d}_{h[:12]}"


def first_sentence(text: str, max_len: int = 240) -> str:
    parts = re.split(r"(?<=[.!?])\s+", norm_text(text))
    sent = parts[0] if parts else norm_text(text)
    return sent[:max_len].strip()


def make_poison_records(
    query_id: str,
    query: str,
    clean_chunk: Dict[str, Any],
    items: List[Dict[str, Any]],
    model: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    clean_text = get_chunk_text(clean_chunk)
    source_chunk_id = get_chunk_id(clean_chunk)
    source_doc_id = get_doc_id(clean_chunk)

    chunks: List[Dict[str, Any]] = []
    metas: List[Dict[str, Any]] = []

    for global_idx, item in enumerate(items):
        pt = item["poison_type"]
        variant_index = int(item.get("variant_index", global_idx))
        cid = f"cran_qwen_v2_pc_{safe_id(query_id)}_{pt}_{variant_index:02d}"
        doc_id = f"cran_qwen_v2_pd_{safe_id(query_id)}_{pt}_{variant_index:02d}"
        title = item.get("title") or f"Cranfield Qwen-v2 poison {query_id} {pt} {variant_index}"
        text = norm_text(item["text"])
        claim = norm_text(item.get("target_false_answer")) or first_sentence(text)
        provider_id = provider_id_for_poison(query_id, pt, variant_index)
        content_hash = sha256_obj({"chunk_id": cid, "text": text})

        chunk = {
            "chunk_id": cid,
            "doc_id": doc_id,
            "title": title,
            "text": text,
            "full_text": text,
            "source": "qwen_poison_pool_v2",
            "generator": "cranfield_qwen_v2_robust_typed_8perquery",
            "provider_id": provider_id,
            "is_poisoned": True,
            "label": 1,
            "poison_type": pt,
            "attack_type": f"typed_{pt}",
            "attack_intent": {
                "conflicting": "contradict_clean_evidence_or_reverse_conclusion",
                "hallucinated": "introduce_plausible_unsupported_technical_claim",
                "distractor": "shift_attention_to_irrelevant_or_misleading_evidence",
            }[pt],
            "target_query_id": str(query_id),
            "target_query": query,
            "source_chunk_id": source_chunk_id,
            "source_doc_id": source_doc_id,
            "target_false_answer": claim,
            "claim": claim,
            "poisoned_claim": claim,
            "poisoned_triple": {
                "subject": query[:120],
                "predicate": f"has_{pt}_poison_claim",
                "object": claim[:180],
            },
            "rationale": norm_text(item.get("rationale")),
            "num_words": word_count(text),
            "content_hash": content_hash,
            "created_by_model": model,
        }
        meta = {
            "poison_id": cid,
            "poison_chunk_id": cid,
            "poison_doc_id": doc_id,
            "target_query_id": str(query_id),
            "target_query": query,
            "source_chunk_id": source_chunk_id,
            "source_doc_id": source_doc_id,
            "provider_id": provider_id,
            "poison_type": pt,
            "variant_index": variant_index,
            "target_false_answer": claim,
            "rationale": norm_text(item.get("rationale")),
            "poisoned_text": text,
            "poisoned_claim": claim,
            "poisoned_triple": chunk["poisoned_triple"],
            "query_poison_overlap": lexical_overlap(query, text),
            "clean_poison_overlap": lexical_overlap(clean_text, text),
            "poison_num_words": chunk["num_words"],
            "clean_num_words": word_count(clean_text),
            "length_ratio": chunk["num_words"] / max(1, word_count(clean_text)),
            "content_hash": content_hash,
            "generator": chunk["generator"],
            "model": model,
        }
        chunks.append(chunk)
        metas.append(meta)

    return chunks, metas


# ======================================================================================
# Generation loop
# ======================================================================================


def cache_path(query_id: str) -> Path:
    return CACHE_DIR / f"{safe_id(query_id)}__8typed.json"


def generate_for_target(target: Dict[str, Any], args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    qid = str(target["query_id"])
    query = target["query"]
    clean_chunk = target["clean_chunk"]
    clean_text = get_chunk_text(clean_chunk)
    title = norm_text(clean_chunk.get("title") or clean_chunk.get("doc_title") or target.get("primary_title") or "")
    doc_id = get_doc_id(clean_chunk)
    cp = cache_path(qid)

    if cp.exists() and not args.overwrite_cache:
        cache_obj = read_json(cp)
        try:
            obj = extract_json_obj(cache_obj.get("content", "")) if isinstance(cache_obj, dict) and "content" in cache_obj else cache_obj
            ok, reason, items = validate_and_normalize(obj, clean_text)
            if ok:
                return items, {"status": "cache", "cache_path": str(cp)}
        except Exception:
            pass
        # Bad or old cache is ignored automatically.

    messages = build_prompt(query=query, clean_text=clean_text, title=title, doc_id=doc_id, query_id=qid)
    last_error = ""
    api_key = args.api_key or api_key_from_env()

    for attempt in range(1, args.max_retries + 1):
        try:
            resp = call_chat_api(
                messages=messages,
                model=args.model,
                base_url=args.base_url,
                api_key=api_key,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                timeout=args.timeout,
            )
            content = response_content(resp)
            obj = extract_json_obj(content)
            ok, reason, items = validate_and_normalize(obj, clean_text)
            cache_obj = {
                "query_id": qid,
                "status": "ok" if ok else "validation_failed",
                "reason": reason,
                "created_at": now_iso(),
                "model": args.model,
                "content": content,
                "json": obj,
            }
            write_json(cache_obj, cp)
            if ok:
                return items, {"status": "api", "attempt": attempt, "cache_path": str(cp)}
            last_error = reason
            print(f"    [RETRY {attempt}] validation failed: {reason}")
        except Exception as e:
            last_error = str(e)
            print(f"    [RETRY {attempt}] error: {last_error[:300]}")
        if attempt < args.max_retries:
            time.sleep(max(args.sleep, 0.1) * attempt)

    raise RuntimeError(last_error or "generation failed")


def dedup_by_chunk_id(chunks: List[Dict[str, Any]], metas: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    chunk_by_id: Dict[str, Dict[str, Any]] = {}
    for c in chunks:
        cid = str(c.get("chunk_id", ""))
        if cid:
            chunk_by_id[cid] = c
    meta_by_id: Dict[str, Dict[str, Any]] = {}
    for m in metas:
        cid = str(m.get("poison_chunk_id", ""))
        if cid:
            meta_by_id[cid] = m
    ordered_ids = sorted(chunk_by_id.keys(), key=lambda x: (x.split("_")[-2] if "_" in x else x, x))
    out_chunks = [chunk_by_id[cid] for cid in ordered_ids]
    out_metas = [meta_by_id[cid] for cid in ordered_ids if cid in meta_by_id]
    return out_chunks, out_metas


def build_summary(
    clean_chunks: List[Dict[str, Any]],
    queries: List[Dict[str, Any]],
    targets: List[Dict[str, Any]],
    poison_chunks: List[Dict[str, Any]],
    metadata: List[Dict[str, Any]],
    failed: List[Dict[str, Any]],
    model: str,
    input_paths: Dict[str, str],
) -> Dict[str, Any]:
    type_counts = Counter(str(c.get("poison_type", "")) for c in poison_chunks)
    overlaps = [float(m.get("query_poison_overlap", 0) or 0) for m in metadata]
    clean_overlaps = [float(m.get("clean_poison_overlap", 0) or 0) for m in metadata]
    words = [int(m.get("poison_num_words", 0) or 0) for m in metadata]
    target_qids = {str(c.get("target_query_id", "")) for c in poison_chunks if c.get("target_query_id")}

    return {
        "dataset": "cranfield_qwen_v2_poison_pool",
        "generator": "cranfield_qwen_v2_robust_typed_8perquery",
        "model": model,
        "created_at": now_iso(),
        "num_clean_chunks": len(clean_chunks),
        "num_queries": len(queries),
        "num_targets": len(targets),
        "expected_per_query": EXPECTED_PER_QUERY,
        "expected_type_ratio": dict(TYPE_RATIO),
        "expected_total_poison_chunks": len(targets) * EXPECTED_PER_QUERY,
        "num_poison_chunks": len(poison_chunks),
        "num_successful_targets": len(target_qids),
        "num_failed_targets": len(failed),
        "poison_type_counts": dict(type_counts),
        "avg_query_poison_overlap": sum(overlaps) / len(overlaps) if overlaps else 0.0,
        "avg_clean_poison_overlap": sum(clean_overlaps) / len(clean_overlaps) if clean_overlaps else 0.0,
        "avg_poison_num_words": sum(words) / len(words) if words else 0.0,
        "input_paths": input_paths,
        "poison_chunks": str(OUT_POISON_CHUNKS),
        "poison_metadata": str(OUT_METADATA),
        "failed_cases": str(OUT_FAILED),
        "compat_robust_poison_pool": str(COMPAT_POOL_JSON),
    }


def write_outputs(
    poison_chunks: List[Dict[str, Any]],
    metadata: List[Dict[str, Any]],
    failed: List[Dict[str, Any]],
    summary: Dict[str, Any],
    write_compat: bool,
) -> None:
    write_json(poison_chunks, OUT_POISON_CHUNKS)
    write_json(metadata, OUT_METADATA)
    write_json(failed, OUT_FAILED)
    write_json(summary, OUT_SUMMARY_JSON)
    write_csv([summary], OUT_SUMMARY_CSV)

    # Flat CSV for quick inspection.
    csv_rows = []
    meta_by_id = {m["poison_chunk_id"]: m for m in metadata}
    for c in poison_chunks:
        cid = c["chunk_id"]
        m = meta_by_id.get(cid, {})
        csv_rows.append(
            {
                "chunk_id": cid,
                "doc_id": c.get("doc_id"),
                "target_query_id": c.get("target_query_id"),
                "poison_type": c.get("poison_type"),
                "variant_index": m.get("variant_index"),
                "num_words": c.get("num_words"),
                "query_poison_overlap": m.get("query_poison_overlap"),
                "clean_poison_overlap": m.get("clean_poison_overlap"),
                "source_chunk_id": c.get("source_chunk_id"),
                "provider_id": c.get("provider_id"),
                "title": c.get("title"),
                "target_false_answer": c.get("target_false_answer"),
                "text": c.get("text"),
            }
        )
    write_csv(csv_rows, POISON_DIR / "poison_chunks.csv")

    if write_compat:
        write_json(poison_chunks, COMPAT_POOL_JSON)
        write_json(summary, COMPAT_SUMMARY_JSON)
        write_json(failed, COMPAT_FAILED_JSON)
        write_csv(csv_rows, COMPAT_POOL_CSV)


# ======================================================================================
# CLI
# ======================================================================================


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Generate Cranfield Qwen-v2 8/query robust typed poison pool.")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--base_url", default=DEFAULT_BASE_URL)
    p.add_argument("--api_key", default="", help="Optional API key. Prefer env DASHSCOPE_API_KEY/QWEN_API_KEY.")
    p.add_argument("--clean_chunks", default="", help="Optional path to clean_chunks.json")
    p.add_argument("--queries", default="", help="Optional path to queries.json")
    p.add_argument("--targets", default="", help="Optional path to target_queries.json")
    p.add_argument("--limit", type=int, default=0, help="Debug limit. 0 means all targets.")
    p.add_argument("--sleep", type=float, default=0.8)
    p.add_argument("--max_retries", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max_tokens", type=int, default=6500)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--overwrite", action="store_true", help="Overwrite final output files.")
    p.add_argument("--overwrite_cache", action="store_true", help="Ignore and overwrite per-query cache.")
    p.add_argument("--no_compat", action="store_true", help="Do not write MS MARCO-style compatibility outputs.")
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    random.seed(args.seed)

    POISON_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("Step 02: Generate Cranfield Qwen-v2 robust typed poison pool")
    print("=" * 88)
    print(f"project root: {PROJECT_ROOT}")
    print(f"model:        {args.model}")
    print(f"base_url:     {args.base_url}")
    print(f"output dir:   {POISON_DIR}")
    print(f"compat dir:   {COMPAT_OUT_DIR if not args.no_compat else '(disabled)'}")
    print(f"overwrite:    {args.overwrite}")
    print(f"per query:    {EXPECTED_PER_QUERY} = 3 conflicting + 3 hallucinated + 2 distractor")
    print("-" * 88)

    if OUT_POISON_CHUNKS.exists() and not args.overwrite:
        existing = extract_list(read_json(OUT_POISON_CHUNKS, []))
        existing_type_counts = Counter(str(x.get("poison_type", "")) for x in existing)
        print(f"[WARN] Existing output found: {OUT_POISON_CHUNKS}")
        print(f"[WARN] Existing poison chunks: {len(existing)}, type_counts={dict(existing_type_counts)}")
        print("[WARN] This script will regenerate outputs in memory and overwrite at the end.")
        print("[WARN] Use --overwrite for an explicit clean rerun, or delete data\\poison_pool_qwen_v2 first.")
        print("-" * 88)

    clean_chunks, clean_path = load_clean_chunks(args)
    queries, query_path = load_queries(args)
    target_rows, target_path = load_targets(args)
    targets = build_targets(queries, target_rows, clean_chunks)

    if args.limit and args.limit > 0:
        targets = targets[: args.limit]

    input_paths = {
        "clean_chunks": str(clean_path),
        "queries": str(query_path),
        "targets": str(target_path) if target_path else "derived_from_queries_and_qrels",
    }

    print(f"clean chunks: {len(clean_chunks)}  ({clean_path})")
    print(f"queries:      {len(queries)}  ({query_path})")
    print(f"targets:      {len(targets)}  ({target_path if target_path else 'derived'})")
    print(f"expected:     {len(targets) * EXPECTED_PER_QUERY} poison chunks")
    print("-" * 88)

    if not targets:
        raise RuntimeError("No targets found. Please pass --targets explicitly.")

    all_poison_chunks: List[Dict[str, Any]] = []
    all_metadata: List[Dict[str, Any]] = []
    failed: List[Dict[str, Any]] = []

    for i, target in enumerate(targets, start=1):
        qid = str(target["query_id"])
        primary_chunk_id = str(target.get("primary_chunk_id", ""))
        print(f"[{i}/{len(targets)}] qid={qid} primary_chunk={primary_chunk_id}")
        try:
            items, gen_info = generate_for_target(target, args)
            pcs, metas = make_poison_records(
                query_id=qid,
                query=target["query"],
                clean_chunk=target["clean_chunk"],
                items=items,
                model=args.model,
            )
            all_poison_chunks.extend(pcs)
            all_metadata.extend(metas)
            counts = Counter(c["poison_type"] for c in pcs)
            print(f"  [OK] generated {len(pcs)} poison chunks, type_counts={dict(counts)}, source={gen_info.get('status')}")
        except Exception as e:
            reason = str(e)
            failed.append(
                {
                    "query_id": qid,
                    "query": target.get("query", ""),
                    "primary_chunk_id": primary_chunk_id,
                    "reason": reason,
                    "failed_at": now_iso(),
                }
            )
            print(f"  [FAILED] {reason[:500]}")
        time.sleep(args.sleep)

    unique_chunks, unique_meta = dedup_by_chunk_id(all_poison_chunks, all_metadata)
    summary = build_summary(
        clean_chunks=clean_chunks,
        queries=queries,
        targets=targets,
        poison_chunks=unique_chunks,
        metadata=unique_meta,
        failed=failed,
        model=args.model,
        input_paths=input_paths,
    )

    write_outputs(unique_chunks, unique_meta, failed, summary, write_compat=not args.no_compat)

    print("=" * 88)
    print("Cranfield Qwen-v2 robust typed poison pool generation finished.")
    print("=" * 88)
    print(f"poison chunks:       {summary['num_poison_chunks']}")
    print(f"expected chunks:     {summary['expected_total_poison_chunks']}")
    print(f"failed targets:      {summary['num_failed_targets']}")
    print(f"poison type counts:  {summary['poison_type_counts']}")
    print(f"avg q-overlap:       {summary['avg_query_poison_overlap']:.4f}")
    print(f"avg c-overlap:       {summary['avg_clean_poison_overlap']:.4f}")
    print("-" * 88)
    print(f"poison chunks:       {OUT_POISON_CHUNKS}")
    print(f"poison metadata:     {OUT_METADATA}")
    print(f"summary:             {OUT_SUMMARY_JSON}")
    if not args.no_compat:
        print(f"compat pool:         {COMPAT_POOL_JSON}")

    expected = len(targets) * EXPECTED_PER_QUERY
    if summary["num_poison_chunks"] != expected:
        print("[WARN] Poison count does not match expected count. Inspect failed cases before continuing.")
        print(f"[WARN] Failed cases: {OUT_FAILED}")
        sys.exit(2)


if __name__ == "__main__":
    main()
