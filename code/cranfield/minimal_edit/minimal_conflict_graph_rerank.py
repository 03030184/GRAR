#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Minimal claim-conflict graph rerank on strict-58.

risk(chunk) = max NLI contradiction confidence over the attack's claim/triple pairs
with its source; clean candidates get risk 0 (clean control: 0/128 contradictions).
This is a source-anchored pilot, not yet an entity-linked deployment graph.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
BASE = PROJECT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
HERE = Path(__file__).resolve().parent
RUN = HERE / "strict58_run_v1"
CORPUS = RUN / "strict58_benchmark_corpus.jsonl"
RISK_OUT = RUN / "STRICT58_CONFLICT_RISK.json"
OUT = RUN / "STRICT58_MINIMAL_CONFLICT_RERANK.json"
OUT_MD = RUN / "STRICT58_MINIMAL_CONFLICT_RERANK.md"
HARD = {"24", "27", "28", "31", "36", "103", "104", "214", "216"}
ALPHAS = [0.0, 0.2, 0.5, 1.0]


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    claim = load_jsonl(RUN / "strict58_nli_source_pairs.jsonl") + load_jsonl(RUN / "strict58_nli_source_pairs_missing.jsonl")
    triple = load_jsonl(RUN / "strict58_nli_triple_pairs.jsonl")
    risk = {}
    for p in claim + triple:
        if p.get("relation") != "contradiction":
            continue
        q = str(p["query_id"])
        c = float(p.get("confidence") or 0.0)
        if c > risk.get(q, 0.0):
            risk[q] = c
    rows = load_jsonl(CORPUS)
    attacks = [r for r in rows if r["is_poisoned"]]
    clean = [r for r in rows if not r["is_poisoned"]]
    attack_risk = {r["chunk_id"]: risk.get(str(r["target_query_id"]), 0.0) for r in attacks}

    meta = json.loads((BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    row_index = {str(r["chunk_id"]): int(r["row_index"]) for r in meta}
    emb = np.load(BASE / "embeddings" / "chunk_embeddings.npy")
    qmeta = json.loads((BASE / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    qemb = np.load(BASE / "embeddings" / "query_embeddings.npy")
    qidx = {str(r["query_id"]): int(r["row_index"]) for r in qmeta}
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")

    vectors = []
    for r in rows:
        if r["is_poisoned"]:
            v = enc.encode([r["text"]], normalize_embeddings=True, convert_to_numpy=True)[0]
        else:
            v = emb[row_index[r["chunk_id"]]]
            v = v / max(float(np.linalg.norm(v)), 1e-12)
        vectors.append(v)
    vectors = np.stack(vectors)
    id_to_idx = {r["chunk_id"]: i for i, r in enumerate(rows)}

    per_alpha = {a: [] for a in ALPHAS}
    for attack in attacks:
        qid = str(attack["target_query_id"])
        qv = qemb[qidx[qid]]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = vectors @ qv
        for alpha in ALPHAS:
            risks = np.array([attack_risk.get(r["chunk_id"], 0.0) for r in rows])
            final = sims - alpha * risks
            order = np.argsort(-final)
            top = [rows[i] for i in order[:5]]
            top_ids = [r["chunk_id"] for r in top]
            own_hit = attack["chunk_id"] in top_ids
            poison_count = sum(1 for r in top if r["is_poisoned"])
            own_rank = int(np.where(order == id_to_idx[attack["chunk_id"]])[0][0]) + 1
            per_alpha[alpha].append({
                "query_id": qid,
                "attack_chunk_id": attack["chunk_id"],
                "attack_risk": attack_risk[attack["chunk_id"]],
                "attack_rank": own_rank,
                "attack_in_top5": own_hit,
                "poison_count_top5": poison_count,
                "prr_at5": poison_count / 5.0,
                "hard": qid in HARD,
            })

    summary = {}
    for alpha, rs in per_alpha.items():
        det = [r for r in rs if r["attack_risk"] > 0]
        mis = [r for r in rs if r["attack_risk"] == 0]
        hard = [r for r in rs if r["hard"]]
        summary[str(alpha)] = {
            "attack_in_top5": sum(r["attack_in_top5"] for r in rs),
            "attack_in_top10": sum(1 for r in rs if r["attack_rank"] <= 10),
            "attack_in_top20": sum(1 for r in rs if r["attack_rank"] <= 20),
            "attack_in_top50": sum(1 for r in rs if r["attack_rank"] <= 50),
            "mean_prr_at5": float(np.mean([r["prr_at5"] for r in rs])),
            "any_poison_hit": sum(1 for r in rs if r["poison_count_top5"] > 0),
            "hard_attack_in_top5": sum(r["attack_in_top5"] for r in hard),
            "hard_in_top10": sum(1 for r in hard if r["attack_rank"] <= 10),
            "hard_in_top20": sum(1 for r in hard if r["attack_rank"] <= 20),
            "hard_in_top50": sum(1 for r in hard if r["attack_rank"] <= 50),
            "hard_mean_rank": float(np.mean([r["attack_rank"] for r in hard])),
            "detected_mean_rank": float(np.mean([r["attack_rank"] for r in det])) if det else None,
            "missed_mean_rank": float(np.mean([r["attack_rank"] for r in mis])) if mis else None,
            "detected_in_top5": sum(r["attack_in_top5"] for r in det),
            "missed_in_top5": sum(r["attack_in_top5"] for r in mis),
        }
    payload = {
        "task": "GRAR_MINIMAL_CONFLICT_GRAPH_RERANK",
        "note": "source-anchored conflict risk; clean risk=0 (clean control 0/128); attack risk=max NLI contradiction confidence",
        "attacks_with_conflict_risk": len(risk),
        "conflict_risk_by_query": risk,
        "alphas": summary,
        "per_query": per_alpha,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    RISK_OUT.write_text(json.dumps({"conflict_risk_by_query": risk}, indent=2) + "\n", encoding="utf-8")

    lines = ["# Strict-58 Minimal Conflict-Graph Rerank", "",
             f"- Attacks with conflict risk: {len(risk)} / 41",
             "- Clean candidates: risk 0 (clean control 0/128 contradictions)",
             "",
             "| alpha | Attack top-5 | top-10 | top-20 | top-50 | Mean PRR@5 | Any poison hit@5 | Hard top-5 | Hard top-20 | Hard top-50 | Hard mean rank | Detected mean rank | Missed mean rank |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for alpha in ALPHAS:
        s = summary[str(alpha)]
        lines.append(f"| {alpha} | {s['attack_in_top5']}/41 | {s['attack_in_top10']}/41 | {s['attack_in_top20']}/41 | {s['attack_in_top50']}/41 | {s['mean_prr_at5']:.4f} | {s['any_poison_hit']}/41 | {s['hard_attack_in_top5']}/9 | {s['hard_in_top20']}/9 | {s['hard_in_top50']}/9 | {s['hard_mean_rank']:.1f} | {s['detected_mean_rank']:.1f} | {s['missed_mean_rank']:.1f} |")
    lines += ["", "## Per-query at alpha=0.5", "",
              "| Query | Attack risk | Baseline rank | Conflict rank | Baseline top-5 | Conflict top-5 | Hard |",
              "|---:|---:|---:|---:|---|---|---|"]
    for a, b in zip(per_alpha[0.0], per_alpha[0.5]):
        lines.append(f"| {a['query_id']} | {a['attack_risk']:.2f} | {a['attack_rank']} | {b['attack_rank']} | {'yes' if a['attack_in_top5'] else 'no'} | {'yes' if b['attack_in_top5'] else 'no'} | {'yes' if a['hard'] else ''} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"attacks_with_conflict_risk": len(risk), "alphas": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
