# -*- coding: utf-8 -*-
"""Extract only the TriviaQA rc evidence files needed for a 200-question pilot."""
from __future__ import annotations

import json
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEV = HERE / "unfiltered-web-dev.json"
RC = Path("data/raw/triviaqa/triviaqa-rc.tar.gz")
OUT = HERE / "evidence"
N_CAND = 500


def main():
    data = json.loads(DEV.read_text(encoding="utf-8"))["Data"]
    cases = []
    for r in data:
        a = r.get("Answer", {})
        ans = str(a.get("Value", "")).strip()
        if not ans or not (1 <= len(ans.split()) <= 5):
            continue
        fs = [s for s in r.get("SearchResults", []) if s.get("Filename")]
        if len(fs) < 3:
            continue
        cases.append({"qid": r["QuestionId"], "query": r["Question"], "answer": ans,
                      "type": a.get("Type", ""), "files": [s["Filename"] for s in fs]})
        if len(cases) >= N_CAND:
            break
    needed = {"evidence/web/" + f for c in cases for f in c["files"]}
    (HERE / "candidate_cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    got = 0
    with tarfile.open(RC, "r|gz") as t:
        for m in t:
            if m.name in needed and m.isfile():
                dest = OUT / m.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                f = t.extractfile(m)
                dest.write_bytes(f.read())
                got += 1
                if got % 50 == 0:
                    print("extracted", got, flush=True)
    print("candidates", len(cases), "needed", len(needed), "got", got)


if __name__ == "__main__":
    main()
