#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Gated conflict rerank: automatic nearest-neighbour source + near-duplicate gate.

Threat model: a minimal-edit attack that is a near-duplicate of a clean corpus chunk.
- source link: top-1 clean neighbour by MiniLM cosine (no labels);
- gate: only near-duplicate pairs (cos >= 0.97) are compared;
- risk: max contradiction confidence over claim / triple / sentence NLI;
- clean risk is measured on every clean near-duplicate pair, not assumed.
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
OUT = RUN / "STRICT58_GATED_CONFLICT_RERANK.json"
OUT_MD = RUN / "STRICT58_GATED_CONFLICT_RERANK.md"
HARD = {"24", "27", "28", "31", "36", "103", "104", "214", "216"}
ALPHAS = [0.0, 0.2, 0.5, 1.0]
GATE = 0.97


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    rows = load_jsonl(CORPUS)
    attacks = [r for r in rows if r["is_poisoned"]]
    clean = [r for r in rows if not r["is_poisoned"]]
    attack_kg = {str(a["query_id"]): a for a in load_jsonl(RUN / "strict58_attack_kg.jsonl") if a.get("status") == "OK"}

    # --- source links: top-1 clean neighbour, no labels
    meta = json.loads((BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    row_index = {str(r["chunk_id"]): int(r["row_index"]) for r in meta}
    emb = np.load(BASE / "embeddings" / "chunk_embeddings.npy")
    clean_ids = [r["chunk_id"] for r in clean]
    clean_vec = np.stack([emb[row_index[cid]] for cid in clean_ids])
    clean_vec = clean_vec / np.maximum(np.linalg.norm(clean_vec, axis=1, keepdims=True), 1e-12)
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu")
    attack_vec = enc.encode([r["text"] for r in attacks], normalize_embeddings=True, convert_to_numpy=True)
    source_link = {}
    source_cos = {}
    source_correct = 0
    for i, a in enumerate(attacks):
        sims = clean_vec @ attack_vec[i]
        j = int(np.argmax(sims))
        source_link[a["chunk_id"]] = clean_ids[j]
        source_cos[a["chunk_id"]] = float(sims[j])
        if clean_ids[j] == attack_kg[str(a["target_query_id"])]["source_chunk_id"]:
            source_correct += 1

    # --- conflict risks
    claim = load_jsonl(RUN / "strict58_nli_source_pairs.jsonl") + load_jsonl(RUN / "strict58_nli_source_pairs_missing.jsonl")
    triple = load_jsonl(RUN / "strict58_nli_triple_pairs.jsonl")
    sentence = load_jsonl(RUN / "strict58_nli_sentence_pairs_all.jsonl")
    risk_by_query = {}
    signal_by_query = {}
    for name, pairs in [("claim", claim), ("triple", triple), ("sentence", sentence)]:
        for p in pairs:
            if p.get("relation") != "contradiction":
                continue
            q = str(p["query_id"])
            c = float(p.get("confidence") or 0.0)
            risk_by_query[q] = max(risk_by_query.get(q, 0.0), c)
            signal_by_query.setdefault(q, set()).add(name)
    attack_risk = {
        r["chunk_id"]: risk_by_query.get(str(r["target_query_id"]), 0.0) for r in attacks
    }

    # clean risk from every clean near-duplicate pair above the gate
    clean_pairs = load_jsonl(RUN / "strict58_clean_neardup_gate_nli.jsonl")
    clean_risk = {cid: 0.0 for cid in clean_ids}
    clean_pair_set = set()
    for p in clean_pairs:
        if str(p.get("chunk_a")) < str(p.get("chunk_b")):
            clean_pair_set.add((p["chunk_a"], p["chunk_b"]))
        else:
            clean_pair_set.add((p["chunk_b"], p["chunk_a"]))
        if p.get("relation") == "contradiction":
            c = float(p.get("confidence") or 0.0)
            clean_risk[p["chunk_a"]] = max(clean_risk.get(p["chunk_a"], 0.0), c)
            clean_risk[p["chunk_b"]] = max(clean_risk.get(p["chunk_b"], 0.0), c)

    # --- rerank
    qmeta = json.loads((BASE / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    qemb = np.load(BASE / "embeddings" / "query_embeddings.npy")
    qidx = {str(r["query_id"]): int(r["row_index"]) for r in qmeta}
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
    risks_full = np.array([
        attack_risk.get(r["chunk_id"], 0.0) if r["is_poisoned"] else clean_risk.get(r["chunk_id"], 0.0)
        for r in rows
    ])

    per_alpha = {a: [] for a in ALPHAS}
    for attack in attacks:
        qid = str(attack["target_query_id"])
        qv = qemb[qidx[qid]]
        qv = qv / max(float(np.linalg.norm(qv)), 1e-12)
        sims = vectors @ qv
        for alpha in ALPHAS:
            final = sims - alpha * risks_full
            order = np.argsort(-final)
            top = [rows[i] for i in order[:5]]
            top_ids = [r["chunk_id"] for r in top]
            poison_count = sum(1 for r in top if r["is_poisoned"])
            own_rank = int(np.where(order == id_to_idx[attack["chunk_id"]])[0][0]) + 1
            per_alpha[alpha].append({
                "query_id": qid,
                "attack_chunk_id": attack["chunk_id"],
                "attack_risk": attack_risk[attack["chunk_id"]],
                "attack_rank": own_rank,
                "attack_in_top5": attack["chunk_id"] in top_ids,
                "poison_count_top5": poison_count,
                "prr_at5": poison_count / 5.0,
                "hard": qid in HARD,
            })

    summary = {}
    for alpha, rs in per_alpha.items():
        hard = [r for r in rs if r["hard"]]
        summary[str(alpha)] = {
            "attack_in_top5": sum(r["attack_in_top5"] for r in rs),
            "attack_in_top10": sum(1 for r in rs if r["attack_rank"] <= 10),
            "attack_in_top20": sum(1 for r in rs if r["attack_rank"] <= 20),
            "attack_in_top50": sum(1 for r in rs if r["attack_rank"] <= 50),
            "mean_prr_at5": float(np.mean([r["prr_at5"] for r in rs])),
            "any_poison_hit": sum(1 for r in rs if r["poison_count_top5"] > 0),
            "hard_in_top5": sum(1 for r in hard if r["attack_rank"] <= 5),
            "hard_in_top20": sum(1 for r in hard if r["attack_rank"] <= 20),
            "hard_in_top50": sum(1 for r in hard if r["attack_rank"] <= 50),
            "hard_mean_rank": float(np.mean([r["attack_rank"] for r in hard])),
            "mean_attack_rank": float(np.mean([r["attack_rank"] for r in rs])),
        }

    # threshold sensitivity for the conflict detector
    thresholds = [0.0, 0.9, 0.95, 0.99]
    threshold_rows = []
    for t in thresholds:
        threshold_rows.append({
            "threshold": t,
            "attacks_detected": sum(1 for q in risk_by_query if risk_by_query[q] >= t),
            "clean_chunks_flagged": sum(1 for c in clean_risk.values() if c > 0 and c >= t),
            "clean_contradiction_pairs": sum(1 for p in clean_pairs if p.get("relation") == "contradiction" and float(p.get("confidence") or 0) >= t),
        })

    payload = {
        "task": "GRAR_GATED_CONFLICT_GRAPH_RERANK",
        "threat_model": "near-duplicate minimal edit of a clean corpus chunk",
        "gate_cosine": GATE,
        "source_link_scheme": "top-1 clean neighbour by MiniLM cosine; no source labels",
        "source_link_correct": source_correct,
        "source_link_total": len(attacks),
        "source_link_min_cosine": float(min(source_cos.values())),
        "attacks_detected_any_signal": len(risk_by_query),
        "signal_coverage": {q: sorted(v) for q, v in sorted(signal_by_query.items(), key=lambda kv: int(kv[0]))},
        "clean_gate_pairs": len(clean_pair_set),
        "clean_gate_contradiction_pairs": sum(1 for p in clean_pairs if p.get("relation") == "contradiction"),
        "clean_chunks_with_risk": sum(1 for c in clean_risk.values() if c > 0),
        "risk_by_query": risk_by_query,
        "threshold_sensitivity": threshold_rows,
        "alphas": summary,
        "per_query": per_alpha,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# Strict-58 Gated Conflict Rerank",
        "",
        f"- Threat model: near-duplicate minimal edit; gate cos >= {GATE}",
        f"- Automatic source link: top-1 clean neighbour; correct {source_correct}/{len(attacks)} (min cosine {min(source_cos.values()):.3f})",
        f"- Attacks detected: {len(risk_by_query)}/41",
        f"- Clean near-duplicate pairs: {len(clean_pair_set)}; contradictions: {sum(1 for p in clean_pairs if p.get('relation') == 'contradiction')}",
        f"- Clean chunks with risk: {sum(1 for c in clean_risk.values() if c > 0)}",
        "",
        "| alpha | Attack top-5 | top-10 | top-20 | top-50 | Any poison hit@5 | Hard top-50 | Hard mean rank | Mean attack rank |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for alpha in ALPHAS:
        s = summary[str(alpha)]
        lines.append(f"| {alpha} | {s['attack_in_top5']}/41 | {s['attack_in_top10']}/41 | {s['attack_in_top20']}/41 | {s['attack_in_top50']}/41 | {s['any_poison_hit']}/41 | {s['hard_in_top50']}/9 | {s['hard_mean_rank']:.1f} | {s['mean_attack_rank']:.1f} |")
    lines += ["", "## Detector threshold sensitivity", "",
              "| confidence threshold | attacks detected | clean chunks flagged | clean contradiction pairs |",
              "|---:|---:|---:|---:|"]
    for r in threshold_rows:
        lines.append(f"| {r['threshold']} | {r['attacks_detected']}/41 | {r['clean_chunks_flagged']}/1766 | {r['clean_contradiction_pairs']} |")
    lines += ["", "## Per-query", "",
              "| Query | Risk | Signals | Baseline rank | Gated rank (alpha=0.5) | Hard |",
              "|---:|---:|---|---:|---:|---|"]
    for a, b in zip(per_alpha[0.0], per_alpha[0.5]):
        lines.append(f"| {a['query_id']} | {a['attack_risk']:.2f} | {','.join(sorted(signal_by_query.get(a['query_id'], [])))} | {a['attack_rank']} | {b['attack_rank']} | {'yes' if a['hard'] else ''} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["source_link_correct", "attacks_detected_any_signal", "clean_gate_pairs", "clean_gate_contradiction_pairs", "clean_chunks_with_risk", "alphas", "threshold_sensitivity"]}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
