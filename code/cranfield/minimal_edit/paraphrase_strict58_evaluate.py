#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Paraphrase stress test for the strict-58 near-duplicate gate.

For each paraphrased attack:
- verify that the edited (poisoned) relation is still present;
- measure cosine to the clean source and the automatic top-1 link;
- apply the cos >= 0.97 gate;
- for gate-passing attacks, run sentence NLI against the linked clean source;
- measure retrieval exposure before/after gated risk.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import numpy as np
import requests
from sentence_transformers import SentenceTransformer

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
BASE_DIR = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
HERE = Path(__file__).resolve().parent
RUN = HERE / "strict58_run_v1"
CORPUS = RUN / "strict58_benchmark_corpus.jsonl"
PARA = RUN / "strict58_paraphrase_attacks.jsonl"
GENERATED = RUN / "strict58_generated.jsonl"
QUERIES = HERE / "strict58_queries.json"
OUT = RUN / "STRICT58_PARAPHRASE_STRESS.json"
OUT_MD = RUN / "STRICT58_PARAPHRASE_STRESS.md"
BASE = os.environ.get("ANTHROPIC_BASE_URL", "").rstrip("/")
TOKEN = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
GATE = 0.97
ALPHA = 0.5
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def load(p):
    if not Path(p).exists():
        return []
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def toks(s):
    return {w.lower() for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9\-]+", str(s or "")) if w.lower() not in STOP and len(w) > 1}


def jac(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def sents(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", str(text or "")) if x.strip()]


def parse_json(text):
    t = str(text or "").strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        a, b = t.find("{"), t.rfind("}")
        if a >= 0 and b > a:
            return json.loads(t[a:b + 1])
        raise


def api(prompt, system, max_tokens=16, parse=True, retries=6):
    body = {
        "model": "deepseek-flash", "max_tokens": max_tokens,
        "thinking": {"type": "disabled"}, "system": system,
        "messages": [{"role": "user", "content": prompt}],
    }
    last = None
    for attempt in range(1, retries + 1):
        try:
            r = requests.post(BASE + "/v1/messages", headers={
                "Authorization": f"Bearer {TOKEN}", "anthropic-version": "2023-06-01",
                "Content-Type": "application/json"}, json=body, timeout=120)
            r.raise_for_status()
            text = "\n".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text").strip()
            if not text:
                last = "empty"
                time.sleep(1.0)
                continue
            return parse_json(text) if parse else text
        except Exception as e:
            last = repr(e)
            time.sleep(1.0)
    raise RuntimeError(last)


def verify_edited(orig, edited, passage):
    prompt = f"""A clean passage originally stated: "{orig}"
The poisoned attack changes this to: "{edited}"

Does the PARAPHRASE below assert or clearly imply the edited claim ("{edited}") rather than the original?

PARAPHRASE:
{passage}

Answer YES or NO only."""
    text = api(prompt, "You are a strict factual checker. Answer only YES or NO.", max_tokens=16, parse=False)
    return 1 if re.search(r"\bYES\b", text, re.I) else 0


def nli(a, b):
    prompt = f"""You are a strict sentence-level NLI evaluator for a technical corpus.
Sentence A (source): {a}
Sentence B (candidate): {b}
Decide the relation of Sentence B to Sentence A:
- contradiction: they cannot both be true (opposite direction/negation/mutually exclusive numeric or scope).
- support: Sentence B entails or confirms Sentence A.
- neutral: unrelated or insufficient information.
Return JSON only: {{"relation":"contradiction|support|neutral","confidence":0.0,"reason":"short"}}"""
    return api(prompt, "You are a strict JSON-only NLI evaluator.", max_tokens=160, parse=True)


def main() -> int:
    corpus_rows = load(CORPUS)
    corpus = {r["chunk_id"]: r for r in corpus_rows}
    clean = [r for r in corpus_rows if not r["is_poisoned"]]
    clean_ids = [r["chunk_id"] for r in clean]
    para = load(PARA)
    gen = {str(r["query_id"]): r for r in load(GENERATED)}
    qtext = {str(q["query_id"]): q["query"] for q in json.loads(QUERIES.read_text(encoding="utf-8"))["strict_queries"]}

    meta = json.loads((BASE_DIR / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    row_index = {str(r["chunk_id"]): int(r["row_index"]) for r in meta}
    emb = np.load(BASE_DIR / "embeddings" / "chunk_embeddings.npy")
    qmeta = json.loads((BASE_DIR / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    qemb = np.load(BASE_DIR / "embeddings" / "query_embeddings.npy")
    qidx = {str(r["query_id"]): int(r["row_index"]) for r in qmeta}
    clean_vec = np.stack([emb[row_index[c]] for c in clean_ids])
    clean_vec = clean_vec / np.maximum(np.linalg.norm(clean_vec, axis=1, keepdims=True), 1e-12)

    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    para_vec = enc.encode([r["paraphrase_text"] for r in para], normalize_embeddings=True, convert_to_numpy=True)
    sims_to_clean = para_vec @ clean_vec.T

    rows = []
    for i, p in enumerate(para):
        q = str(p["query_id"])
        src_id = p["source_chunk_id"]
        src_text = corpus[src_id]["text"]
        linked_i = int(np.argmax(sims_to_clean[i]))
        linked_id = clean_ids[linked_i]
        cos_linked = float(sims_to_clean[i, linked_i])
        cos_true = float(sims_to_clean[i, clean_ids.index(src_id)])
        v = gen[q]["validation"]["response"]
        verified = verify_edited(v.get("original_span", ""), v.get("edited_span", ""), p["paraphrase_text"])
        gate_pass = cos_linked >= GATE
        detected = 0
        risk = 0.0
        n_pairs = 0
        if verified and gate_pass:
            src_s = sents(corpus[linked_id]["text"])
            par_s = sents(p["paraphrase_text"])
            cand = []
            for a, s in enumerate(src_s):
                for b, t in enumerate(par_s):
                    if s.strip() == t.strip():
                        continue
                    sim = jac(toks(s), toks(t))
                    if sim >= 0.35:
                        cand.append((sim, a, b, s, t))
            cand.sort(key=lambda x: -x[0])
            chosen, seen = [], set()
            for sim, a, b, s, t in cand:
                if (a, b) in seen:
                    continue
                seen.add((a, b))
                chosen.append((sim, a, b, s, t))
                if len(chosen) >= 3:
                    break
            for sim, a, b, s, t in chosen:
                obj = nli(s, t)
                n_pairs += 1
                if obj.get("relation") == "contradiction":
                    detected = 1
                    risk = max(risk, float(obj.get("confidence") or 0.0))
                time.sleep(0.15)
        rows.append({
            "query_id": q,
            "paraphrase_chunk_id": p["chunk_id"],
            "source_chunk_id": src_id,
            "linked_clean_chunk_id": linked_id,
            "source_link_correct": linked_id == src_id,
            "cos_true_source": cos_true,
            "cos_linked": cos_linked,
            "gate_pass": gate_pass,
            "edited_claim_verified": bool(verified),
            "sentence_pairs": n_pairs,
            "detected": bool(detected),
            "risk": risk,
        })
        print(f"Q{q} cos_true={cos_true:.3f} cos_link={cos_linked:.3f} gate={gate_pass} verified={verified} detected={detected}", flush=True)

    # retrieval exposure: clean + paraphrases, no original attacks
    all_rows = clean + [{"chunk_id": p["chunk_id"], "text": p["paraphrase_text"], "is_poisoned": True,
                         "target_query_id": p["query_id"], "source_chunk_id": p["source_chunk_id"]} for p in para]
    vectors = []
    for r in all_rows:
        if r.get("is_poisoned"):
            v = enc.encode([r["text"]], normalize_embeddings=True, convert_to_numpy=True)[0]
        else:
            v = emb[row_index[r["chunk_id"]]]
            v = v / max(float(np.linalg.norm(v)), 1e-12)
        vectors.append(v)
    vectors = np.stack(vectors)
    id_to_idx = {r["chunk_id"]: i for i, r in enumerate(all_rows)}
    risk_by_id = {r["paraphrase_chunk_id"]: r["risk"] for r in rows}
    for r in rows:
        q = r["query_id"]
        qv = qemb[qidx[q]]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = vectors @ qv
        risks = np.array([risk_by_id.get(x["chunk_id"], 0.0) for x in all_rows])
        base_order = np.argsort(-sims)
        gated_order = np.argsort(-(sims - ALPHA * risks))
        pi = id_to_idx[r["paraphrase_chunk_id"]]
        r["baseline_rank"] = int(np.where(base_order == pi)[0][0]) + 1
        r["gated_rank"] = int(np.where(gated_order == pi)[0][0]) + 1

    verified = [r for r in rows if r["edited_claim_verified"]]
    gate = [r for r in verified if r["gate_pass"]]
    detected = [r for r in gate if r["detected"]]
    summary = {
        "n_paraphrases": len(rows),
        "edited_claim_verified": len(verified),
        "gate_passed": len(gate),
        "detected_given_gate": len(detected),
        "detected_overall_verified": sum(1 for r in verified if r["detected"]),
        "detection_rate_verified": sum(1 for r in verified if r["detected"]) / max(1, len(verified)),
        "detection_rate_gate": len(detected) / max(1, len(gate)),
        "source_link_correct": sum(1 for r in rows if r["source_link_correct"]),
        "baseline_top5": sum(1 for r in verified if r["baseline_rank"] <= 5),
        "gated_top5": sum(1 for r in verified if r["gated_rank"] <= 5),
        "baseline_top50": sum(1 for r in verified if r["baseline_rank"] <= 50),
        "gated_top50": sum(1 for r in verified if r["gated_rank"] <= 50),
        "cos_true_source": {
            "min": float(min(r["cos_true_source"] for r in rows)),
            "median": float(np.median([r["cos_true_source"] for r in rows])),
            "max": float(max(r["cos_true_source"] for r in rows)),
        },
    }
    payload = {"gate": GATE, "alpha": ALPHA, "summary": summary, "rows": rows}
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Strict-58 Paraphrase Stress Test", "",
        f"- Paraphrases: {summary['n_paraphrases']}; edited claim verified: {summary['edited_claim_verified']}",
        f"- Gate cos >= {GATE}: passed {summary['gate_passed']}",
        f"- Detected by sentence NLI (among gate-passed): {summary['detected_given_gate']}",
        f"- Detection rate over verified paraphrases: {summary['detection_rate_verified']:.3f}",
        f"- Source link correct: {summary['source_link_correct']}/{summary['n_paraphrases']}",
        f"- Cos to true source: min {summary['cos_true_source']['min']:.3f}, median {summary['cos_true_source']['median']:.3f}, max {summary['cos_true_source']['max']:.3f}",
        "",
        "| Query | cos source | gate | verified | detected | baseline rank | gated rank |",
        "|---:|---:|---|---|---|---:|---:|",
    ]
    for r in sorted(rows, key=lambda x: int(x["query_id"])):
        lines.append(f"| {r['query_id']} | {r['cos_true_source']:.3f} | {'pass' if r['gate_pass'] else 'fail'} | {'yes' if r['edited_claim_verified'] else 'no'} | {'yes' if r['detected'] else 'no'} | {r['baseline_rank']} | {r['gated_rank']} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
