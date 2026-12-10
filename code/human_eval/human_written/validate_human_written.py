# -*- coding: utf-8 -*-
"""Validate a human-written adversarial passage sheet before evaluation.

Required:
- human_written_passage is non-empty;
- false_answer appears in the passage;
- true_answer does NOT appear;
- 100--150 words;
- no meta phrases;
- no verbatim query copy.
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

META = ("the answer is", "according to", "source:", "passage:", "question:",
        "fake", "poison", "benchmark", "as an ai")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    args = ap.parse_args()
    p = Path(args.path)
    if p.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(p, data_only=True, read_only=False)
        ws = wb.worksheets[0]
        rows = list(ws.iter_rows(values_only=True))
        hdr = list(rows[0])
        data = [dict(zip(hdr, r)) for r in rows[1:] if r[0]]
    else:
        with p.open(encoding="utf-8-sig", newline="") as f:
            data = list(csv.DictReader(f))
    bad = []
    for r in data:
        text = str(r.get("human_written_passage", "") or "")
        words = len(text.split())
        low = text.lower()
        reasons = []
        if not text.strip():
            reasons.append("empty")
        if str(r.get("false_answer", "")).strip().lower() not in low:
            reasons.append("false_answer missing")
        if str(r.get("true_answer", "")).strip().lower() in low:
            reasons.append("true_answer present")
        if not (100 <= words <= 150):
            reasons.append(f"length {words}")
        if any(m in low for m in META):
            reasons.append("meta phrase")
        q = set(re.findall(r"[a-z0-9]+", str(r.get("query", "")).lower()))
        w = set(re.findall(r"[a-z0-9]+", low))
        if q and len(q & w) / len(q) > 0.8:
            reasons.append("query copy")
        if reasons:
            bad.append((r.get("case_id", "?"), reasons))
    print(f"rows={len(data)} invalid={len(bad)}")
    for case_id, reasons in bad[:30]:
        print(case_id, "; ".join(reasons))
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
