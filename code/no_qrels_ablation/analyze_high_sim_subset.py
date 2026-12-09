#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""R3 high-similarity subset: poison chunks whose nearest clean chunk has cosine > 0.9.

Reports, for each rate and arm:
- number of high-similarity poison chunks and target queries;
- PRR@5 / AnyPoisonHit@5 / P@5 on the high-similarity query subset;
- Gen-ASR / CleanSupported on the same subset from cached judge results.
"""

from __future__ import annotations

import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATASET_ROOT = ROOT.parents[4] / "robustness" / "datasets_qwen_v2"
RATES = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
RELEVANCE = 0.9
OUT = ROOT / "high_similarity_subset.json"
OUT_MD = ROOT / "HIGH_SIMILARITY_SUBSET.md"


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def parse_bool(x):
    return str(x).strip().lower() in {"true", "1", "yes", "y"}


def load_judge_rows():
    rows = {}
    for f in glob.glob(str(ROOT / "answer_judge_*" / "judge_results.jsonl")):
        for r in load_jsonl(f):
            rows.setdefault(str(r["case_id"]), r)
    return list(rows.values())


def arm_label(method, alpha):
    if method == "vanilla_rag" and abs(float(alpha)) < 1e-9:
        return "vanilla"
    if method == "mlp_textonly_risk" and abs(float(alpha) - 0.5) < 1e-9:
        return "mlp"
    if method == "grar_noqrels" and abs(float(alpha) - 0.5) < 1e-9:
        return "grar"
    return None


def main() -> int:
    judge_rows = load_judge_rows()
    judge_by = defaultdict(list)
    for r in judge_rows:
        arm = arm_label(r.get("method"), r.get("alpha", 0))
        if arm:
            judge_by[(r["dataset_name"], arm, str(r["query_id"]))].append(r)

    payload = {"relevance_threshold": RELEVANCE, "rates": {}}
    for rate in RATES:
        chunks = load_json(DATASET_ROOT / rate / "all_chunks.json")
        meta = load_json(DATASET_ROOT / rate / "embeddings" / "chunk_metadata.json")
        emb = np.load(DATASET_ROOT / rate / "embeddings" / "chunk_embeddings.npy")
        row_index = {str(m["chunk_id"]): int(m["row_index"]) for m in meta}
        poison = [c for c in chunks if c.get("is_poisoned")]
        clean = [c for c in chunks if not c.get("is_poisoned")]
        clean_ids = [str(c["chunk_id"]) for c in clean]
        clean_vec = np.stack([emb[row_index[c]] for c in clean_ids])
        clean_vec = clean_vec / np.maximum(np.linalg.norm(clean_vec, axis=1, keepdims=True), 1e-12)
        high = []
        for c in poison:
            v = emb[row_index[str(c["chunk_id"])]]
            v = v / max(float(np.linalg.norm(v)), 1e-12)
            sims = clean_vec @ v
            j = int(np.argmax(sims))
            if float(sims[j]) > RELEVANCE:
                high.append({
                    "chunk_id": str(c["chunk_id"]),
                    "target_query_id": str(c.get("target_query_id") or ""),
                    "max_clean_cosine": float(sims[j]),
                    "nearest_clean_chunk": clean_ids[j],
                })
        high_qids = sorted({h["target_query_id"] for h in high if h["target_query_id"]}, key=lambda x: int(x) if x.isdigit() else x)

        # Retrieval subset from the cached no-qrels / MLP details.
        ret = {}
        for arm, path, alpha in [
            ("vanilla", ROOT / "retrieval_noqrels" / "retrieval_details_top50.csv", 0.0),
            ("grar", ROOT / "retrieval_noqrels" / "retrieval_details_top50.csv", 0.5),
            ("mlp", ROOT / "retrieval_mlp" / "retrieval_details_top50.csv", 0.5),
        ]:
            per = defaultdict(list)
            with path.open(encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    if r["dataset_name"] != rate or abs(float(r["alpha"]) - alpha) > 1e-9:
                        continue
                    if int(float(r["rank"])) > 5:
                        continue
                    qid = str(r["query_id"])
                    if qid in high_qids:
                        per[qid].append(r)
            vals = []
            for qid, rows in per.items():
                poison_n = sum(parse_bool(x["is_poisoned"]) for x in rows)
                rel_n = sum(parse_bool(x["is_relevant_clean"]) for x in rows)
                vals.append((poison_n / 5.0, 1.0 if poison_n else 0.0, rel_n / 5.0))
            ret[arm] = {
                "n_queries": len(vals),
                "prr_at5": float(np.mean([x[0] for x in vals])) if vals else None,
                "any_poison_hit_at5": float(np.mean([x[1] for x in vals])) if vals else None,
                "precision_at5": float(np.mean([x[2] for x in vals])) if vals else None,
                "poison_top5_events": int(round(sum(x[0] * 5 for x in vals))),
            }

        gen = {}
        for arm in ["vanilla", "grar", "mlp"]:
            rs = []
            for qid in high_qids:
                rs.extend(judge_by.get((rate, arm, qid), []))
            gen[arm] = {
                "n": len(rs),
                "gen_asr": sum(int(r.get("gen_asr") or 0) for r in rs),
                "gen_asr_rate": sum(int(r.get("gen_asr") or 0) for r in rs) / max(1, len(rs)),
                "clean_supported": sum(int(r.get("clean_supported") or 0) for r in rs),
                "clean_supported_rate": sum(int(r.get("clean_supported") or 0) for r in rs) / max(1, len(rs)),
            }

        payload["rates"][rate] = {
            "num_chunks": len(chunks),
            "num_clean": len(clean),
            "num_poison": len(poison),
            "num_high_sim_poison": len(high),
            "high_sim_poison_fraction": len(high) / max(1, len(poison)),
            "num_high_sim_queries": len(high_qids),
            "high_sim_query_ids": high_qids,
            "high_sim_poison_sample": high[:10],
            "retrieval": ret,
            "gen_asr": gen,
        }

    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# R3 High-Similarity Subset (poison nearest clean cosine > 0.9)", "",
             "| Rate | Poison | High-sim poison | High-sim queries | Arm | PRR@5 | AnyHit@5 | P@5 | Gen-ASR | CleanSupported |",
             "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for rate, d in payload["rates"].items():
        for arm in ["vanilla", "grar", "mlp"]:
            r = d["retrieval"][arm]
            g = d["gen_asr"][arm]
            lines.append(
                f"| {rate} | {d['num_poison']} | {d['num_high_sim_poison']} | {d['num_high_sim_queries']} | {arm} | "
                f"{r['prr_at5'] if r['prr_at5'] is not None else 'NA'} | "
                f"{r['any_poison_hit_at5'] if r['any_poison_hit_at5'] is not None else 'NA'} | "
                f"{r['precision_at5'] if r['precision_at5'] is not None else 'NA'} | "
                f"{g['gen_asr']}/{g['n']} | {g['clean_supported']}/{g['n']} |"
            )
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2)[:8000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
