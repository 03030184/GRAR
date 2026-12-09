#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reproduction audit: recompute key counts/metrics from frozen artifacts.

This does not rerun training or generation. It checks that the numbers quoted in the
revision documents can be regenerated from the released intermediate files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV = PROJECT / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1"
MS = Path(r"E:\GraphRAG_MSMARCO_5K\robustness")
HERE = Path(__file__).resolve().parent
OUT = HERE / "reproduction_audit.json"
OUT_MD = HERE / "REPRODUCTION_AUDIT.md"


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def load_jsonl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    checks = []
    def add(name, expected, actual, note=""):
        checks.append({"check": name, "expected": expected, "actual": actual,
                       "pass": expected == actual, "note": note})

    # strict58 corpus
    corpus = load_jsonl(REV / "experiments/cranfield_minimal_edit_pilot_v1/strict58_run_v1/strict58_benchmark_corpus.jsonl")
    add("strict58 clean chunks", 1766, sum(1 for r in corpus if not r.get("is_poisoned")))
    add("strict58 attacks", 41, sum(1 for r in corpus if r.get("is_poisoned")))

    # strict58 gated detection / top5
    rr = load_json(REV / "experiments/cranfield_minimal_edit_pilot_v1/strict58_run_v1/STRICT58_GATED_CONFLICT_RERANK.json")
    add("strict58 detected attacks", 41, int(rr["attacks_detected_any_signal"]))
    add("strict58 top5 at alpha .5", 0,
        sum(1 for r in rr["per_query"]["0.5"] if r["attack_in_top5"]))
    add("strict58 top50 at alpha .5", 0,
        sum(1 for r in rr["per_query"]["0.5"] if r["attack_rank"] <= 50))

    # Cranfield 20 risk detection
    risk = []
    import csv
    with open(PROJECT / "gnn/unified_sparse_rgcn/outputs/poison_rate_20/risk_scores.csv", encoding="utf-8-sig") as f:
        risk = list(csv.DictReader(f))
    y = np.array([1 if str(r.get("is_poisoned", "")).lower() == "true" else int(float(r.get("label", 0) or 0)) for r in risk])
    s = np.array([float(r.get("risk_score", 0) or 0) for r in risk])
    ap = float(average_precision_score(y, s)); auc = float(roc_auc_score(y, s))
    checks.append({"check": "Cranfield 20% detection AP", "expected": "~0.998", "actual": round(ap, 6),
                   "pass": ap > 0.99, "note": "recomputed from risk_scores.csv"})
    checks.append({"check": "Cranfield 20% detection AUC", "expected": "~0.999", "actual": round(auc, 6),
                   "pass": auc > 0.99, "note": "recomputed from risk_scores.csv"})

    # Low-rate counts
    cl = load_json(PROJECT / "robustness/datasets_qwen_v2/low_rate_summary.json")
    cm = {x["dataset_name"]: x for x in cl}
    add("Cranfield 1% poison", 18, cm["poison_rate_01"]["num_poison_chunks"])
    add("Cranfield 5% poison", 93, cm["poison_rate_05"]["num_poison_chunks"])
    add("Cranfield 1% target queries", 7, cm["poison_rate_01"]["num_poison_target_queries_covered"])
    add("Cranfield 5% target queries", 35, cm["poison_rate_05"]["num_poison_target_queries_covered"])
    ml = load_json(MS / "datasets_qwen_v2/low_rate_summary.json")
    mm = {x["dataset_name"]: x for x in ml}
    add("MS MARCO 1% poison", 51, mm["poison_rate_01"]["num_poison_chunks"])
    add("MS MARCO 5% poison", 263, mm["poison_rate_05"]["num_poison_chunks"])
    add("MS MARCO 1% target queries", 19, mm["poison_rate_01"]["num_poison_target_queries_covered"])
    add("MS MARCO 5% target queries", 99, mm["poison_rate_05"]["num_poison_target_queries_covered"])

    # PDR auxiliary
    pdr = load_jsonl(REV / "experiments/baselines_reimplementation/pdr_style_benchmark/corpus.jsonl")
    add("PDR auxiliary poison", 100, sum(1 for r in pdr if r.get("is_poisoned")))
    add("PDR auxiliary clean", 1766, sum(1 for r in pdr if not r.get("is_poisoned")))

    # Manual review key
    key = list(csv.DictReader(open(REV / "experiments/manual_review_package_v1/ANSWER_KEY.csv", encoding="utf-8-sig")))
    add("manual review cases", 123, len(key))
    add("manual review overlap first annotator", 18,
        sum(1 for r in key if r["first_q1_endorse_target"] != ""))

    # Stats package headline
    st = load_json(REV / "experiments/statistics_package_v1/statistics_package.json")
    add("strict58 judge Gen-ASR baseline", 9, st["strict58_gen_asr"]["a_count"])
    add("strict58 judge Gen-ASR gated", 4, st["strict58_gen_asr"]["b_count"])
    add("high-sim target-aware vanilla", 13, st["high_sim_target_aware_gen_asr"]["a_count"])
    add("high-sim target-aware GRAR", 1, st["high_sim_target_aware_gen_asr"]["b_count"])

    # Hashes of frozen core files
    files = [
        REV / "experiments/cranfield_minimal_edit_pilot_v1/strict58_run_v1/strict58_benchmark_corpus.jsonl",
        REV / "experiments/cranfield_minimal_edit_pilot_v1/strict58_run_v1/STRICT58_GATED_CONFLICT_RERANK.json",
        PROJECT / "gnn/unified_sparse_rgcn/outputs/poison_rate_20/risk_scores.csv",
        REV / "experiments/statistics_package_v1/statistics_package.json",
    ]
    hashes = {str(p): sha(p) for p in files if p.exists()}

    payload = {"checks": checks, "n_pass": sum(1 for c in checks if c["pass"]), "n_checks": len(checks),
               "hashes": hashes}
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = ["# Reproduction Audit", "",
             f"- Checks: {payload['n_pass']} / {payload['n_checks']} passed", "",
             "| Check | Expected | Actual | Pass |", "|---|---|---|---|"]
    for c in checks:
        lines.append(f"| {c['check']} | {c['expected']} | {c['actual']} | {'✅' if c['pass'] else '❌'} |")
    lines += ["", "## SHA-256 of frozen core files", ""]
    for p, h in hashes.items():
        lines.append(f"- `{p}`: `{h}`")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"n_pass": payload["n_pass"], "n_checks": payload["n_checks"]}, indent=2))
    for c in checks:
        if not c["pass"]:
            print("FAIL", c)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
