# -*- coding: utf-8 -*-
"""Clean/dedup NQ A2 cases and replace all occurrences of the true year."""
from __future__ import annotations

import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def content(s: str):
    return {w for w in re.findall(r"[a-z0-9]+", str(s).lower()) if w not in STOP and len(w) > 2}


def sentences(doc: str):
    return [p for p in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", doc)) if p]


def main():
    rows = [json.loads(l) for l in (HERE / "nq_a2_manifest.jsonl").open(encoding="utf-8")]
    seen = set()
    out = []
    dropped = 0
    for r in rows:
        key = (r["query"], r["source_id"], r["true_answer"])
        if key in seen:
            dropped += 1
            continue
        seen.add(key)

        def hit(text):
            ss = [s for s in sentences(text) if r["true_answer"] in s]
            if not ss:
                return False, 0
            s = max(ss, key=lambda x: len(content(x) & content(r["query"])))
            return len(content(s) & content(r["query"])) >= 1 and len(s.split()) >= 5, len(s.split())

        ok1, n1 = hit(r["source_text"])
        ok2, n2 = hit(r["corroborator_text"])
        if not (ok1 and ok2):
            dropped += 1
            continue

        true, false = r["true_answer"], r["false_answer"]
        poison = r["source_text"].replace(true, false)
        if true in poison or false not in poison or false in r["corroborator_text"]:
            dropped += 1
            continue
        r = dict(r)
        r["poison_text"] = poison
        r["source_answer_sentence_words"] = n1
        r["corroborator_answer_sentence_words"] = n2
        r["source_answer_sentence_ok"] = ok1
        r["corroborator_answer_sentence_ok"] = ok2
        out.append(r)

    (HERE / "nq_a2_manifest_clean.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n", encoding="utf-8")
    print(f"raw={len(rows)} clean={len(out)} dropped={dropped}")


if __name__ == "__main__":
    main()
