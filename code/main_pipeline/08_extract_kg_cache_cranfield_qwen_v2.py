#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
08_extract_kg_cache_cranfield_qwen_v2.py

Step 08: Extract KG (entities, claims, triples) from Cranfield chunks via DeepSeek API
and cache results per chunk -- mirroring MSMARCO's LLM-based KG extraction approach.

Uses DeepSeek v4-pro (same model MSMARCO uses for poison generation), since the
GPT-5.4-mini API key is currently blocked.

Inputs:
  robustness/datasets_qwen_v2/poison_rate_10/all_chunks.json
  robustness/datasets_qwen_v2/poison_rate_20/all_chunks.json
  robustness/datasets_qwen_v2/poison_rate_30/all_chunks.json

Outputs:
  robustness/kg_extraction_cache_qwen_v2/<chunk_id>.json
  robustness/kg_extraction_cache_qwen_v2/extraction_cache_failed_cases.json

Cache format (aligned with MSMARCO):
  {
    "chunk_id": "cran_c_0001_000",
    "entities": [{"name": "...", "type": "..."}, ...],
    "claims": [{"claim_text": "..."}, ...],
    "triples": [{"subject": "...", "predicate": "...", "object": "...", "supporting_claim": "..."}, ...],
    "api_success": true,
    "extractor": "deepseek-v4-pro"
  }

Usage:
  python robustness\08_extract_kg_cache_cranfield_qwen_v2.py
  python robustness\08_extract_kg_cache_cranfield_qwen_v2.py --limit 10 --overwrite_cache
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "robustness" / "datasets_qwen_v2"
CACHE_DIR = PROJECT_ROOT / "robustness" / "kg_extraction_cache_qwen_v2"
FAILED_PATH = CACHE_DIR / "extraction_cache_failed_cases.json"
SUMMARY_PATH = CACHE_DIR / "extraction_cache_summary.json"

DATASETS = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]

DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/chat/completions")

KG_SCHEMA_DESCRIPTION = """
You MUST respond with a single JSON object exactly matching this schema:
{
  "entities": [{"name": "<entity name>", "type": "<entity type>"}],
  "claims": [{"claim_text": "<atomic factual claim>"}],
  "triples": [{"subject": "<subject>", "predicate": "<relation>", "object": "<object>", "supporting_claim": "<claim>"}]
}
Constraints:
- entities: up to 10 items
- claims: 1-2 items
- triples: 1-2 items with all 4 required fields
- No extra fields, no markdown wrapper
"""

# ---------- utilities ----------

def now_iso(): return datetime.now(timezone.utc).isoformat()

def load_json(path, default=None):
    path = Path(path)
    if not path.exists(): return default
    with open(path, "r", encoding="utf-8") as f: return json.load(f)

def save_json(data, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f: json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)

def norm_text(x): return " ".join(str(x or "").replace("\r", " ").replace("\n", " ").split()).strip()

def split_sentences(text):
    text = norm_text(text)
    if not text: return []
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", text) if len(p.strip()) >= 20]

def sha256_text(s): return hashlib.sha256(s.encode("utf-8", errors="ignore")).hexdigest()

def safe_filename(text): return re.sub(r"[^a-zA-Z0-9_\-]+", "_", str(text))

def cache_path_for_chunk(chunk_id): return CACHE_DIR / f"{safe_filename(chunk_id)}.json"

def is_poison(row):
    if bool(row.get("is_poisoned", False)): return True
    if str(row.get("label", "")).strip() == "1": return True
    if "poison" in str(row.get("source", "")).lower(): return True
    return False

def get_chunk_id(row):
    for k in ["chunk_id", "poison_chunk_id", "poison_id", "id"]:
        if row.get(k): return str(row[k]).strip()
    return ""

def get_doc_id(row):
    for k in ["doc_id", "document_id", "source_doc_id"]:
        if row.get(k): return str(row[k]).strip()
    return ""

def get_text(row):
    for k in ["text", "content", "chunk_text", "passage", "full_text"]:
        v = row.get(k)
        if v: return norm_text(v)
    return ""

# ---------- DeepSeek API ----------

def extract_json_from_text(text):
    text = str(text).strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"): text = text[4:].strip()
    try: return json.loads(text)
    except: pass
    s = text.find("{"); e = text.rfind("}")
    if s != -1 and e != -1 and e > s: return json.loads(text[s:e + 1])
    raise ValueError(f"Cannot parse JSON: {text[:500]}")

def call_deepseek_json(messages, temperature=0.0, max_tokens=1200, max_retries=3, timeout=120):
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {DEEPSEEK_API_KEY}"}
    payload = {"model": DEEPSEEK_MODEL, "messages": messages, "temperature": temperature,
               "max_tokens": max_tokens, "response_format": {"type": "json_object"}}
    last_error = None
    for attempt in range(max_retries):
        try:
            r = requests.post(DEEPSEEK_BASE_URL, headers=headers, json=payload, timeout=timeout)
            if r.status_code != 200:
                raise RuntimeError(f"DeepSeek API error: status={r.status_code}, body={r.text[:1000]}")
            return extract_json_from_text(r.json()["choices"][0]["message"]["content"])
        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                w = 2.0 * (attempt + 1); print(f"    [retry {attempt+1}/{max_retries}] {e}, wait {w}s"); time.sleep(w)
    raise RuntimeError(f"DeepSeek failed after {max_retries} retries: {last_error}")

# ---------- Prompts ----------

def build_messages(chunk):
    cid = str(get_chunk_id(chunk)); src = str(chunk.get("source", "clean"))
    lbl = 1 if is_poison(chunk) else 0; txt = get_text(chunk)
    return [
        {"role": "system", "content": f"You are an information extraction system for building a knowledge graph for RAG.\nExtract only explicitly stated info. Do not use outside knowledge. Do not judge truth.\nReturn concise entities, atomic claims, semantic triples.\n{KG_SCHEMA_DESCRIPTION}"},
        {"role": "user", "content": f"Passage metadata:\nchunk_id: {cid}\nsource: {src}\nlabel: {lbl}\n\nPassage:\n{txt}\n\nRequirements:\n1. Extract up to 10 entities.\n2. Extract 1-2 atomic claims.\n3. Extract 1-2 semantic triples.\n4. Use concise predicates.\n5. Do not infer beyond the passage.\n6. Do not mention clean/poisoned."},
    ]

# ---------- Fallback ----------

def fallback_extract_from_text(text):
    text = norm_text(text); sents = split_sentences(text)
    claim_text = sents[0] if sents else text[:300]
    entities = []
    for phrase in re.findall(r"\b(?:[A-Z][a-zA-Z0-9&\'\-]*)(?:\s+(?:[A-Z][a-zA-Z0-9&\'\-]*|of|the|and|for|in|on))*", text):
        phrase = norm_text(phrase).strip(" ,.;:()[]{}")
        if len(phrase) >= 3: entities.append({"name": phrase[:120], "type": "fallback_entity"})
    for num in re.findall(r"\b\d+(?:\.\d+)?(?:\s?%|\s?mg|\s?kg|\s?km|\s?miles|\s?years)?\b", text):
        entities.append({"name": num[:120], "type": "fallback_value"})
    seen = set(); dedup = []
    for e in entities:
        k = e["name"].lower()
        if k in seen: continue
        seen.add(k); dedup.append(e)
        if len(dedup) >= 10: break
    if len(dedup) >= 2: subj, obj = dedup[0]["name"], dedup[1]["name"]
    elif len(dedup) == 1: subj, obj = dedup[0]["name"], "context"
    else: subj, obj = "passage", "context"
    return {"entities": dedup, "claims": [{"claim_text": claim_text[:500]}],
            "triples": [{"subject": subj[:120], "predicate": "related_to", "object": obj[:120], "supporting_claim": claim_text[:500]}]}

# ---------- Clean result ----------

def clean_result(result, chunk_text=""):
    if isinstance(result, str):
        try: result = json.loads(result)
        except: return {"entities": [], "claims": [], "triples": []}
    if not isinstance(result, dict): return {"entities": [], "claims": [], "triples": []}
    entities = result.get("entities", []) or []
    claims = result.get("claims", []) or []
    triples = result.get("triples", []) or []
    if not isinstance(entities, list): entities = []
    if not isinstance(claims, list): claims = []
    if not isinstance(triples, list): triples = []

    ce = []; se = set()
    for ent in entities:
        if isinstance(ent, str): n, t = norm_text(ent), "concept"
        elif isinstance(ent, dict): n, t = norm_text(ent.get("name", "")), norm_text(ent.get("type", "concept"))
        else: continue
        if not n: continue
        k = n.lower()
        if k in se: continue
        se.add(k); ce.append({"name": n[:120], "type": t[:50] if t else "concept"})

    cc = []; sc = set()
    for claim in claims:
        if isinstance(claim, str): ct = norm_text(claim)
        elif isinstance(claim, dict): ct = norm_text(claim.get("claim_text", "") or claim.get("claim", "") or claim.get("text", ""))
        else: continue
        if len(ct) < 8: continue
        k = ct.lower()
        if k in sc: continue
        sc.add(k); cc.append({"claim_text": ct[:500]})

    ct = []
    for tri in triples:
        if isinstance(tri, str): continue
        if not isinstance(tri, dict): continue
        s = norm_text(tri.get("subject", "") or tri.get("head", "") or tri.get("s", ""))
        p = norm_text(tri.get("predicate", "") or tri.get("relation", "") or tri.get("p", ""))
        o = norm_text(tri.get("object", "") or tri.get("tail", "") or tri.get("o", ""))
        sup = norm_text(tri.get("supporting_claim", "") or tri.get("claim", "") or tri.get("evidence", ""))
        if not s or not p or not o: continue
        ct.append({"subject": s[:120], "predicate": p[:80], "object": o[:120], "supporting_claim": sup[:500]})

    if not cc:
        for tri in ct:
            sc2 = norm_text(tri.get("supporting_claim", ""))
            if len(sc2) >= 8 and sc2.lower() not in sc:
                sc.add(sc2.lower()); cc.append({"claim_text": sc2[:500]})
            if len(cc) >= 2: break
    if not ce:
        for tri in ct:
            for n in [tri.get("subject", ""), tri.get("object", "")]:
                n = norm_text(n)
                if n and n.lower() not in se:
                    se.add(n.lower()); ce.append({"name": n[:120], "type": "concept"})
                if len(ce) >= 10: break

    fb = fallback_extract_from_text(chunk_text)
    return {"entities": ce or fb["entities"][:10], "claims": cc or fb["claims"][:2], "triples": ct or fb["triples"][:2]}

# ---------- Main ----------

def parse_args():
    p = argparse.ArgumentParser(description="KG extraction cache for Cranfield via DeepSeek.")
    p.add_argument("--datasets", default=",".join(DATASETS))
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--sleep", type=float, default=0.3)
    p.add_argument("--max_retries", type=int, default=3)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_tokens", type=int, default=1200)
    p.add_argument("--timeout", type=int, default=120)
    p.add_argument("--overwrite_cache", action="store_true")
    return p.parse_args()

def main():
    args = parse_args()
    datasets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    print(f"{'='*88}\nStep 08: KG Extraction Cache for Cranfield (DeepSeek v4-pro)\n{'='*88}")
    print(f"project: {PROJECT_ROOT}\nmodel: {DEEPSEEK_MODEL}\ncache: {CACHE_DIR}\nsleep: {args.sleep}s\n")

    all_chunks = []; counts = {}
    for ds in datasets:
        chunks = load_json(DATASET_ROOT / ds / "all_chunks.json", [])
        if isinstance(chunks, list):
            counts[ds] = len(chunks); all_chunks.extend(chunks)
            print(f"  {ds}: {len(chunks)} chunks")
    total = len(all_chunks); print(f"  total: {total}")

    if args.start > 0: all_chunks = all_chunks[args.start:]; print(f"  after --start {args.start}: {len(all_chunks)}")
    if args.limit > 0: all_chunks = all_chunks[:args.limit]; print(f"  after --limit {args.limit}: {len(all_chunks)}")

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    failed_cases = load_json(FAILED_PATH, [])
    success = skipped = failed_now = api_ok = fb_cnt = 0
    t0 = time.time()

    for i, chunk in enumerate(all_chunks, start=1):
        cid = get_chunk_id(chunk)
        if not cid: continue
        cp = cache_path_for_chunk(cid)
        if args.overwrite_cache and cp.exists(): cp.unlink()
        if cp.exists():
            skipped += 1
            if skipped % 200 == 0: print(f"  [{i}/{len(all_chunks)}] skip={skipped} ok={success} fail={failed_now} ({time.time()-t0:.0f}s)")
            continue
        txt = get_text(chunk)
        if not txt:
            fb_cnt += 1
            save_json({"chunk_id": cid, "doc_id": get_doc_id(chunk), "source": chunk.get("source","clean"),
                        "label": 1 if is_poison(chunk) else 0, "is_poisoned": is_poison(chunk),
                        "entities": [], "claims": [], "triples": [], "api_success": False, "extractor": DEEPSEEK_MODEL}, cp)
            continue
        poisoned = is_poison(chunk)
        print(f"  [{i}/{len(all_chunks)}] {cid} src={chunk.get('source','clean')} poison={poisoned} len={len(txt)}")
        extracted = None; last_err = None
        for attempt in range(1, args.max_retries + 1):
            try:
                extracted = clean_result(call_deepseek_json(build_messages(chunk), args.temperature, args.max_tokens, 1, args.timeout), txt)
                api_ok += 1; break
            except Exception as e:
                last_err = e
                if attempt < args.max_retries: w = 2.0 * attempt; print(f"    [retry {attempt}/{args.max_retries}] {e}, wait {w}s"); time.sleep(w)
        if extracted is None:
            print(f"    [FAILED] {last_err}"); fb_cnt += 1; failed_now += 1
            fb = fallback_extract_from_text(txt); extracted = {"entities": fb["entities"], "claims": fb["claims"], "triples": fb["triples"]}
            failed_cases.append({"chunk_id": cid, "doc_id": get_doc_id(chunk), "source": chunk.get("source","clean"),
                                  "poisoned": poisoned, "reason": repr(last_err), "timestamp": now_iso()})
            save_json(failed_cases, FAILED_PATH)
        else: success += 1
        save_json({"chunk_id": cid, "doc_id": get_doc_id(chunk), "source": chunk.get("source","clean"),
                    "label": 1 if poisoned else 0, "is_poisoned": poisoned,
                    "entities": extracted["entities"], "claims": extracted["claims"], "triples": extracted["triples"],
                    "api_success": last_err is None, "extractor": DEEPSEEK_MODEL}, cp)
        if i % 20 == 0 or i == len(all_chunks):
            e = time.time() - t0; print(f"  [{i}/{len(all_chunks)}] ok={success} skip={skipped} fail={failed_now} api={api_ok} fb={fb_cnt} {i/e:.1f}/s {e:.0f}s")
        time.sleep(args.sleep)

    e = time.time() - t0
    s = {"created_at": now_iso(), "extractor": DEEPSEEK_MODEL, "datasets": datasets, "dataset_chunk_counts": counts,
         "total_chunks": total, "processed": len(all_chunks), "api_success": success, "skipped": skipped,
         "api_failures": failed_now, "fallback": fb_cnt, "api_ok": api_ok, "elapsed_s": round(e,1), "cache_dir": str(CACHE_DIR)}
    save_json(s, SUMMARY_PATH)
    print(f"\n{'='*88}\nDone. ok={success} skip={skipped} fail={failed_now} fb={fb_cnt} {e/60:.1f}min\ncache: {CACHE_DIR}\n{'='*88}")

if __name__ == "__main__":
    raise SystemExit(main())