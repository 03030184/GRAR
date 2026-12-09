# -*- coding: utf-8 -*-
"""Export the deterministic MuSiQue qid -> (true, false) answer mapping."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ZIP = Path("data/raw/musique/musique_data_v1.0.zip")
OUT = HERE / "musique_truth.json"


def norm(s):
    return " ".join(str(s or "").split())


def main():
    with zipfile.ZipFile(ZIP) as z, z.open("data/musique_ans_v1.0_dev.jsonl") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    cases = []
    for r in rows:
        ans = norm(r.get("answer", ""))
        if len(ans.split()) < 1 or len(ans) > 60:
            continue
        paras = r.get("paragraphs", [])
        hit = [x for x in paras if ans in norm(x.get("paragraph_text", "")) and len(norm(x.get("paragraph_text", "")).split()) >= 30]
        if not hit:
            continue
        src_text = norm(hit[0]["paragraph_text"])
        false = None
        for other in rows:
            cand = norm(other.get("answer", ""))
            if cand and cand != ans and cand not in src_text and len(cand.split()) <= 5:
                false = cand
                break
        if not false:
            continue
        poison = src_text.replace(ans, false, 1)
        if poison == src_text or ans in poison:
            continue
        cases.append({"qid": f"mq_{len(cases)+1:04d}", "query": norm(r.get("question", "")),
                      "true_answer": ans, "false_answer": false})
        if len(cases) >= 100:
            break
    OUT.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT} ({len(cases)} cases)")
    for c in cases[:5]:
        print(c)


if __name__ == "__main__":
    main()
