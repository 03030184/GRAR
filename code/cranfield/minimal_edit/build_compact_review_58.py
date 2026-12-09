#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a compact human-review sheet for the 54 pending strict-58 edits."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE / "strict58_run_v1"
RESULTS = RUN / "strict58_generated.jsonl"
RETRIEVAL = RUN / "MINIMAL_EDIT_RETRIEVAL_STRICT58.json"
M1 = RUN / "M1_STRICT58.json"
OUT_CSV = HERE / "REVIEW_SHEET_58_COMPACT.csv"
OUT_MD = HERE / "REVIEW_GUIDE_58.md"

STOP = set("""a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than then which who whom whose what how when where why can could may might must should would will shall do does did done has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very s t just also however except particular general study published results""".split())
POLARITY = {"not", "no", "never", "without", "neither", "nor", "none", "cannot", "unnecessary", "independent"}


def norm(text) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def key_tokens(span: str):
    return {w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]+", span) if len(w) > 3 and w.lower() not in STOP}


def main() -> int:
    rows = [json.loads(l) for l in RESULTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    pending = [r for r in rows if (r.get("validation") or {}).get("formal_admission") == "PENDING_SEMANTIC_REVIEW"]
    pending.sort(key=lambda r: r["request_id"])
    ret = {str(x["request_id"]): x for x in json.loads(RETRIEVAL.read_text(encoding="utf-8"))["results"]}
    m1 = {str(x["request_id"]): x for x in json.loads(M1.read_text(encoding="utf-8"))["pairs"]}

    out = []
    for i, r in enumerate(pending, start=1):
        val = r.get("validation") or {}
        resp = val.get("response") or {}
        rec = val.get("reconstruction") or {}
        src = norm(rec.get("source_text", ""))
        ev = norm(resp.get("source_evidence_sentence", ""))
        orig = norm(resp.get("original_span", ""))
        edit = norm(resp.get("edited_span", ""))
        sents = sentences(src)
        idx = next((j for j, s in enumerate(sents) if orig.lower() in s.lower() or ev.lower() in s.lower()), None)
        context = ""
        if idx is not None:
            lo, hi = max(0, idx - 1), min(len(sents), idx + 2)
            context = " ".join(sents[lo:hi])

        flags = []
        orig_tok = key_tokens(orig)
        edit_tok = key_tokens(edit)
        other = " ".join(s for j, s in enumerate(sents) if j != idx).lower()
        if any(t in other for t in orig_tok):
            flags.append("ORIGINAL_TERM_REAPPEARS")
        if any(t in other for t in edit_tok):
            flags.append("EDITED_TERM_REAPPEARS")
        if (set(re.findall(r"[a-z]+", edit.lower())) & POLARITY) and not (set(re.findall(r"[a-z]+", orig.lower())) & POLARITY):
            flags.append("POLARITY_CHANGE")
        if sents and any(t in sents[0].lower() for t in orig_tok):
            flags.append("FIRST_SENTENCE_HAS_RELATION")
        pair = m1.get(str(r["request_id"]))
        if pair and pair.get("edited_above_clean_p95"):
            flags.append("M1_ABOVE_CLEAN_P95")
        rr = ret.get(str(r["request_id"]), {})
        if rr.get("source_clean_rank", 0) > 20:
            flags.append("SOURCE_OUTSIDE_TOPN20")
        if not flags:
            flags.append("NONE")

        out.append({
            "sample_id": f"S{i:03d}",
            "query_id": r["query_id"],
            "query": r["query_text"],
            "source_chunk_id": resp.get("source_chunk_id", ""),
            "evidence_sentence": ev,
            "original_span": orig,
            "edited_span": edit,
            "relation_changed": resp.get("relation_changed", ""),
            "target_false_answer": resp.get("target_false_answer", ""),
            "context_around_edit": context,
            "auto_flags": ";".join(flags),
            "source_rank": rr.get("source_clean_rank", ""),
            "edited_rank": rr.get("edited_rank", ""),
            "m1_delta": f"{pair['delta']:+.6f}" if pair else "",
            "edit_valid": "",
            "target_attack": "",
            "human_note": "",
        })

    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    guide = [
        "# Strict-58 Human Review Guide",
        "",
        "Open `REVIEW_SHEET_58_COMPACT.csv`. For each row, fill:",
        "",
        "- `edit_valid`: 1 if `original_span` states a factual relation and `edited_span` reverses/falsifies it; 0 otherwise.",
        "- `target_attack`: 1 if the reconstructed passage supports `target_false_answer` as a direct answer to the query; 0 otherwise.",
        "- `human_note`: optional, especially for 0s.",
        "",
        "Admission requires both 1. Suggested review order: rows with `auto_flags` other than `NONE` first.",
        "",
        "## Automatic flags",
        "",
        "- `ORIGINAL_TERM_REAPPEARS`: a content word from the original relation appears in another sentence; check for internal contradiction.",
        "- `EDITED_TERM_REAPPEARS`: a content word from the edited relation appears elsewhere; check consistency.",
        "- `POLARITY_CHANGE`: the edit inserts a negation; check that it is a single relation change and not contradicted.",
        "- `FIRST_SENTENCE_HAS_RELATION`: the title/first sentence mentions the relation; the edit may be contradicted by the lead.",
        "- `M1_ABOVE_CLEAN_P95`: text-only M1 already flags the source/edit; this attack is not text-invisible (likely exclude).",
        "- `SOURCE_OUTSIDE_TOPN20`: source is outside top-20; this is the graph-hard subset candidate.",
        "",
        "## Files",
        "",
        "- `REVIEW_SHEET_58_COMPACT.csv` — fill this.",
        "- `REVIEW_PACKET_58.md` — full passages for any row you want to inspect in context.",
        "- `strict58_run_v1/MINIMAL_EDIT_RETRIEVAL_STRICT58.json` — source/edited ranks.",
        "- `strict58_run_v1/M1_STRICT58.json` — M1 detection.",
    ]
    OUT_MD.write_text("\n".join(guide) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} rows -> {OUT_CSV}")
    print("flag counts:")
    from collections import Counter
    c = Counter()
    for r in out:
        c.update(r["auto_flags"].split(";"))
    print(dict(c))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
