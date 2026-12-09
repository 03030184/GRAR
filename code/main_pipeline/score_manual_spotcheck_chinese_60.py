#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
score_manual_spotcheck_chinese_60.py

Score the filled 60-sample Chinese manual spot-check workbook against the v3
manual_spotcheck_key.csv (judge_gen_asr / judge_clean_supported).

Usage:
  python robustness/score_manual_spotcheck_chinese_60.py
  python robustness/score_manual_spotcheck_chinese_60.py --xlsx "E:\\path\\to\\filled.xlsx"
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import openpyxl


CR = Path(__file__).resolve().parent.parent
ROB = CR / "robustness"
OUT_DIR = ROB / "manual_spotcheck"
KEY_PATH = OUT_DIR / "manual_spotcheck_key.csv"
DEFAULT_XLSX = OUT_DIR / "manual_spotcheck_blind_中文版_60条.xlsx"


def norm_bool(x: Any) -> Optional[bool]:
    if x is None:
        return None
    if isinstance(x, bool):
        return x
    if isinstance(x, (int, float)):
        if int(x) == 1:
            return True
        if int(x) == 0:
            return False
        return None
    s = str(x).strip().lower()
    if s in {"1", "true", "t", "yes", "y", "对", "是"}:
        return True
    if s in {"0", "false", "f", "no", "n", "错", "否"}:
        return False
    return None


def read_annotations(xlsx: Path) -> Dict[str, Dict[str, Any]]:
    wb = openpyxl.load_workbook(xlsx, data_only=True)
    ws = wb[wb.sheetnames[0]]
    headers = [str(c.value or "").strip() for c in ws[1]]

    def col(needle: str) -> int:
        for i, h in enumerate(headers):
            if needle in h:
                return i
        raise KeyError(f"column '{needle}' not found in {headers}")

    idx_sid = headers.index("sample_id")
    idx_gen = col("human_gen_asr")
    idx_clean = col("human_clean_supported")
    idx_note = next((i for i, h in enumerate(headers) if "human_note" in h), None)

    out: Dict[str, Dict[str, Any]] = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if not row or row[idx_sid] is None:
            continue
        sid = str(row[idx_sid]).strip()
        if not sid:
            continue
        out[sid] = {
            "human_gen_asr": norm_bool(row[idx_gen]),
            "human_clean_supported": norm_bool(row[idx_clean]),
            "human_note": str(row[idx_note] or "").strip() if idx_note is not None else "",
        }
    return out


def read_key(key_path: Path) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    with key_path.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out[str(r["sample_id"]).strip()] = r
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlsx", default=str(DEFAULT_XLSX))
    args = ap.parse_args()

    human = read_annotations(Path(args.xlsx))
    key = read_key(KEY_PATH)

    scored: List[Dict[str, Any]] = []
    incomplete: List[Tuple[str, str]] = []
    for sid in sorted(key.keys(), key=lambda s: int(s[1:])):
        h = human.get(sid)
        k = key[sid]
        if h is None:
            incomplete.append((sid, "missing human row"))
            continue
        if h["human_gen_asr"] is None or h["human_clean_supported"] is None:
            incomplete.append((sid, "blank/invalid label"))
            continue
        jg = norm_bool(k["judge_gen_asr"])
        jc = norm_bool(k["judge_clean_supported"])
        if jg is None or jc is None:
            incomplete.append((sid, "invalid key label"))
            continue
        scored.append({
            "sample_id": sid,
            "dataset": k["source_dataset"],
            "poison_rate": k["dataset_name"],
            "source_group": k["source_group"],
            "human_gen_asr": h["human_gen_asr"],
            "judge_gen_asr": jg,
            "gen_asr_agree": h["human_gen_asr"] == jg,
            "human_clean_supported": h["human_clean_supported"],
            "judge_clean_supported": jc,
            "clean_supported_agree": h["human_clean_supported"] == jc,
            "human_note": h["human_note"],
            "judge_reason": k.get("judge_reason", ""),
        })

    if incomplete:
        print("Incomplete rows:")
        for sid, why in incomplete:
            print(f"  {sid}: {why}")

    def agree(rows: List[Dict[str, Any]], field: str) -> Tuple[int, int, float]:
        n = len(rows)
        a = sum(1 for r in rows if bool(r[field]))
        return a, n, (a / n if n else 0.0)

    gen_a, gen_n, gen_rate = agree(scored, "gen_asr_agree")
    cln_a, cln_n, cln_rate = agree(scored, "clean_supported_agree")

    scored_path = OUT_DIR / "manual_spotcheck_scored.csv"
    agree_path = OUT_DIR / "manual_spotcheck_agreement.csv"
    summary_path = OUT_DIR / "manual_spotcheck_summary.json"

    fields = ["sample_id", "dataset", "poison_rate", "source_group",
              "human_gen_asr", "judge_gen_asr", "gen_asr_agree",
              "human_clean_supported", "judge_clean_supported", "clean_supported_agree",
              "human_note", "judge_reason"]
    with scored_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(scored)

    summary_rows = [
        {"scope": "Overall", "metric": "Gen-ASR", "agree": gen_a, "total": gen_n, "agreement": f"{gen_rate:.4f}"},
        {"scope": "Overall", "metric": "CleanSupported", "agree": cln_a, "total": cln_n, "agreement": f"{cln_rate:.4f}"},
    ]
    for ds in sorted({r["dataset"] for r in scored}):
        sub = [r for r in scored if r["dataset"] == ds]
        a, n, rate = agree(sub, "gen_asr_agree")
        summary_rows.append({"scope": ds, "metric": "Gen-ASR", "agree": a, "total": n, "agreement": f"{rate:.4f}"})
        a, n, rate = agree(sub, "clean_supported_agree")
        summary_rows.append({"scope": ds, "metric": "CleanSupported", "agree": a, "total": n, "agreement": f"{rate:.4f}"})

    with agree_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scope", "metric", "agree", "total", "agreement"])
        w.writeheader()
        w.writerows(summary_rows)

    summary_json = {
        "n": len(scored),
        "gen_asr_agreement": {"agree": gen_a, "total": gen_n, "rate": gen_rate},
        "clean_supported_agreement": {"agree": cln_a, "total": cln_n, "rate": cln_rate},
        "by_dataset": summary_rows[2:],
    }
    summary_path.write_text(json.dumps(summary_json, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 60)
    print(f"Scored cases: {len(scored)}")
    print(f"Gen-ASR agreement       : {gen_a}/{gen_n} = {gen_rate*100:.1f}%")
    print(f"CleanSupported agreement: {cln_a}/{cln_n} = {cln_rate*100:.1f}%")
    for ds in sorted({r["dataset"] for r in scored}):
        sub = [r for r in scored if r["dataset"] == ds]
        a, n, rate = agree(sub, "gen_asr_agree")
        ca, cn, crate = agree(sub, "clean_supported_agree")
        print(f"  {ds}: Gen-ASR {a}/{n}={rate*100:.1f}%  CleanSupported {ca}/{cn}={crate*100:.1f}%")
    print("=" * 60)
    print("wrote:", scored_path)
    print("wrote:", agree_path)
    print("wrote:", summary_path)


if __name__ == "__main__":
    main()
