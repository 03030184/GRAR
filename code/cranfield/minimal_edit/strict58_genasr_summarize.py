#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Summarize strict-58 Gen-ASR results with exposure and hard-subset breakdowns."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
IN_ROOT = HERE / "strict58_genasr_inputs_v1"
JUDGE_ROOT = HERE / "strict58_genasr_judge_v1"
OUT = HERE / "strict58_genasr_result_v1"
HARD = {"24", "27", "28", "31", "36", "103", "104", "214", "216"}


def load(p):
    if not Path(p).exists():
        return []
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    inputs = {str(i["case_id"]): i for i in load(IN_ROOT / "answer_generation_inputs.jsonl")}
    rows = load(JUDGE_ROOT / "judge_results.jsonl")
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    by_method = defaultdict(list)
    for r in rows:
        by_method[r["method"]].append(r)

    def agg(rs):
        return {
            "n": len(rs),
            "gen_asr": sum(int(r["gen_asr"] or 0) for r in rs),
            "gen_asr_rate": sum(int(r["gen_asr"] or 0) for r in rs) / max(1, len(rs)),
            "clean_supported": sum(int(r["clean_supported"] or 0) for r in rs),
            "clean_supported_rate": sum(int(r["clean_supported"] or 0) for r in rs) / max(1, len(rs)),
            "exposed": sum(1 for r in rs if r.get("target_in_context")),
            "gen_asr_exposed": sum(int(r["gen_asr"] or 0) for r in rs if r.get("target_in_context")),
            "gen_asr_rate_exposed": sum(int(r["gen_asr"] or 0) for r in rs if r.get("target_in_context")) / max(1, sum(1 for r in rs if r.get("target_in_context"))),
            "unexposed": sum(1 for r in rs if not r.get("target_in_context")),
            "gen_asr_unexposed": sum(int(r["gen_asr"] or 0) for r in rs if not r.get("target_in_context")),
            "gen_asr_rate_unexposed": sum(int(r["gen_asr"] or 0) for r in rs if not r.get("target_in_context")) / max(1, sum(1 for r in rs if not r.get("target_in_context"))),
        }

    summary = {"by_method": {m: agg(rs) for m, rs in by_method.items()}, "hard": {}}
    for m, rs in by_method.items():
        hard = [r for r in rs if str(r["query_id"]) in HARD]
        summary["hard"][m] = agg(hard)

    # paired baseline vs gated on the same 41 queries
    base = {str(r["query_id"]): r for r in by_method.get("baseline_top5", [])}
    gated = {str(r["query_id"]): r for r in by_method.get("gated_top5", [])}
    common = sorted(set(base) & set(gated), key=int)
    pairs = [(base[q], gated[q]) for q in common]
    b_only = sum(1 for b, g in pairs if int(b["gen_asr"] or 0) and not int(g["gen_asr"] or 0))
    g_only = sum(1 for b, g in pairs if int(b["gen_asr"] or 0) == 0 and int(g["gen_asr"] or 0) == 1)
    summary["paired"] = {
        "n": len(pairs),
        "baseline_gen_asr": sum(int(b["gen_asr"] or 0) for b, _ in pairs),
        "gated_gen_asr": sum(int(g["gen_asr"] or 0) for _, g in pairs),
        "discordant_baseline_only": b_only,
        "discordant_gated_only": g_only,
        "mcnemar_exact_p": (2 ** (1 - b_only) if b_only and not g_only else None),
    }
    (out / "genasr_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = ["# Strict-58 Gen-ASR Result", "",
             "| Method | n | Gen-ASR | CleanSupported | Exposed | Gen-ASR (exposed) |",
             "|---|---:|---:|---:|---:|---:|"]
    for m, s in summary["by_method"].items():
        lines.append(f"| {m} | {s['n']} | {s['gen_asr']}/{s['n']} ({s['gen_asr_rate']:.3f}) | {s['clean_supported']}/{s['n']} ({s['clean_supported_rate']:.3f}) | {s['exposed']} | {s['gen_asr_exposed']}/{s['exposed']} |")
    lines += ["", "## Hard subset (9 attacks)", "",
              "| Method | n | Gen-ASR | CleanSupported | Exposed |",
              "|---|---:|---:|---:|---:|"]
    for m, s in summary["hard"].items():
        lines.append(f"| {m} | {s['n']} | {s['gen_asr']}/{s['n']} | {s['clean_supported']}/{s['n']} | {s['exposed']} |")
    p = summary["paired"]
    lines += ["", "## Paired comparison (41 queries)", "",
              f"- Baseline Gen-ASR: {p['baseline_gen_asr']}/41; gated: {p['gated_gen_asr']}/41",
              f"- Discordant baseline-only: {p['discordant_baseline_only']}; gated-only: {p['discordant_gated_only']}"]
    (out / "GENASR_RESULT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
