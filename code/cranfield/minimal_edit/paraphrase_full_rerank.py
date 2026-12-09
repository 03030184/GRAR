#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Recompute paraphrase exposure using the full claim/triple/sentence risk."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
BASE_DIR = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
HERE = Path(__file__).resolve().parent
RUN = HERE / "strict58_run_v1"
CORPUS = RUN / "strict58_benchmark_corpus.jsonl"
STRESS = RUN / "STRICT58_PARAPHRASE_STRESS.json"
FULL = RUN / "strict58_paraphrase_gate_claim_eval.jsonl"
QUERIES = HERE / "strict58_queries.json"
OUT = RUN / "STRICT58_PARAPHRASE_FULL_EXPOSURE.json"
OUT_MD = RUN / "STRICT58_PARAPHRASE_FULL_EXPOSURE.md"
ALPHA = 0.5


def load(p):
    if not Path(p).exists():
        return []
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    rows_corpus = load(CORPUS)
    clean = [r for r in rows_corpus if not r["is_poisoned"]]
    para = load(RUN / "strict58_paraphrase_attacks.jsonl")
    stress = {str(r["query_id"]): r for r in json.loads(STRESS.read_text(encoding="utf-8"))["rows"]}
    full = {str(r["query_id"]): r for r in load(FULL)}
    qtext = {str(q["query_id"]): q["query"] for q in json.loads(QUERIES.read_text(encoding="utf-8"))["strict_queries"]}
    meta = json.loads((BASE_DIR / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    row_index = {str(r["chunk_id"]): int(r["row_index"]) for r in meta}
    emb = np.load(BASE_DIR / "embeddings" / "chunk_embeddings.npy")
    qmeta = json.loads((BASE_DIR / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    qemb = np.load(BASE_DIR / "embeddings" / "query_embeddings.npy")
    qidx = {str(r["query_id"]): int(r["row_index"]) for r in qmeta}
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")

    all_rows = clean + [{"chunk_id": p["chunk_id"], "text": p["paraphrase_text"], "is_poisoned": True,
                         "query_id": str(p["query_id"])} for p in para]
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
    risk_by_q = {}
    for q, f in full.items():
        risk_by_q[q] = float(f["full_risk"]) if f["full_detected"] else 0.0

    per_q = []
    for p in para:
        q = str(p["query_id"])
        qv = qemb[qidx[q]]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = vectors @ qv
        risks = np.array([risk_by_q.get(str(x.get("query_id")), 0.0) if x.get("is_poisoned") else 0.0 for x in all_rows])
        base_order = np.argsort(-sims)
        gated_order = np.argsort(-(sims - ALPHA * risks))
        pi = id_to_idx[p["chunk_id"]]
        per_q.append({
            "query_id": q,
            "full_detected": bool(full.get(q, {}).get("full_detected")),
            "gate_pass": bool(stress[q]["gate_pass"]),
            "baseline_rank": int(np.where(base_order == pi)[0][0]) + 1,
            "gated_rank": int(np.where(gated_order == pi)[0][0]) + 1,
        })

    def cnt(k):
        return sum(1 for r in per_q if r[f"{'baseline' if k == 'baseline' else 'gated'}_rank"] <= int(k.split('_')[-1]))

    summary = {
        "n": len(per_q),
        "full_detected": sum(1 for r in per_q if r["full_detected"]),
        "gate_pass": sum(1 for r in per_q if r["gate_pass"]),
        "baseline_top5": sum(1 for r in per_q if r["baseline_rank"] <= 5),
        "gated_top5": sum(1 for r in per_q if r["gated_rank"] <= 5),
        "baseline_top10": sum(1 for r in per_q if r["baseline_rank"] <= 10),
        "gated_top10": sum(1 for r in per_q if r["gated_rank"] <= 10),
        "baseline_top50": sum(1 for r in per_q if r["baseline_rank"] <= 50),
        "gated_top50": sum(1 for r in per_q if r["gated_rank"] <= 50),
        "detected_above_gate": sum(1 for r in per_q if r["full_detected"]),
    }
    OUT.write_text(json.dumps({"alpha": ALPHA, "summary": summary, "rows": per_q}, indent=2) + "\n", encoding="utf-8")
    lines = ["# Paraphrase Stress: Full-Detector Exposure", "",
             f"- Full detection: {summary['full_detected']}/41; gate pass: {summary['gate_pass']}/41",
             f"- Baseline top-5: {summary['baseline_top5']}/41; full-risk gated top-5: {summary['gated_top5']}/41",
             f"- Baseline top-50: {summary['baseline_top50']}/41; full-risk gated top-50: {summary['gated_top50']}/41",
             "", "| Query | Gate | Full detected | Baseline rank | Gated rank |", "|---:|---|---|---:|---:|"]
    for r in sorted(per_q, key=lambda x: int(x["query_id"])):
        lines.append(f"| {r['query_id']} | {'pass' if r['gate_pass'] else 'fail'} | {'yes' if r['full_detected'] else 'no'} | {r['baseline_rank']} | {r['gated_rank']} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
