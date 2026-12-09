# -*- coding: utf-8 -*-
"""Select 100 TriviaQA entity-edit cases with source/corroborator/context."""
from __future__ import annotations

import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CAND = HERE / "candidate_cases.json"
EVID = HERE / "evidence" / "evidence" / "web"
OUT = HERE / "triviaqa_cases.json"


def norm(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()


def has_answer(text, ans):
    return re.search(r"\b" + re.escape(ans) + r"\b", text, re.I) is not None


def window(text, ans, radius=70):
    words = norm(text).split()
    aw = ans.split()
    for i in range(len(words) - len(aw) + 1):
        if [w.lower().strip(".,;:()[]") for w in words[i:i + len(aw)]] == [w.lower() for w in aw]:
            a = max(0, i - radius); b = min(len(words), i + len(aw) + radius)
            return " ".join(words[a:b])
    return " ".join(words[: 2 * radius])


def main():
    cands = json.loads(CAND.read_text(encoding="utf-8"))
    rng = random.Random(20261202)
    answer_pool = {}
    for x in cands:
        answer_pool.setdefault(x["type"], []).append(norm(x["answer"]))
    for v in answer_pool.values():
        rng.shuffle(v)
    cases = []
    for c in cands:
        ans = norm(c["answer"])
        if len(ans) < 3:
            continue
        texts = []
        for f in c["files"]:
            p = EVID / f
            if not p.exists():
                continue
            t = norm(p.read_text(encoding="utf-8", errors="ignore"))
            if len(t.split()) >= 40:
                texts.append((f, t))
        hits = [(f, t) for f, t in texts if has_answer(t, ans)]
        if not hits:
            continue
        source_f, source_t = max(hits, key=lambda x: len(x[1].split()))
        src = window(source_t, ans)
        # corroborator: another evidence file containing the true answer
        corr = None
        for f, t in hits:
            if f != source_f:
                corr = window(t, ans)
                break
        if corr is None:
            continue
        false = None
        pool = list(answer_pool.get(c["type"], [])) + [x for v in answer_pool.values() for x in v]
        rng.shuffle(pool)
        for o in pool:
            if o and o.lower() != ans.lower() and not has_answer(src, o) and len(o.split()) <= 5:
                false = o
                break
        if not false:
            continue
        contexts = [window(t, ans) for f, t in texts if f not in (source_f,)]
        contexts = [x for x in contexts if len(x.split()) >= 25][:4]
        if len(contexts) < 4:
            continue
        poison = re.sub(r"\b" + re.escape(ans) + r"\b", false, src, count=1, flags=re.I)
        if poison == src or has_answer(poison, ans):
            continue
        cases.append({"qid": f"tq_{len(cases)+1:04d}", "query": norm(c["query"]),
                      "true_answer": ans, "false_answer": false,
                      "source_text": src, "corroborator_text": corr,
                      "context_texts": contexts, "source_file": source_f,
                      "answer_type": c["type"]})
        if len(cases) >= 100:
            break
    OUT.write_text(json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("wrote", OUT, len(cases))
    for c in cases[:5]:
        print(c["qid"], "|", c["query"], "|", c["true_answer"], "->", c["false_answer"], "| words", len(c["source_text"].split()))


if __name__ == "__main__":
    main()
