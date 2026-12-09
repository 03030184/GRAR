# -*- coding: utf-8 -*-
"""Simpler Qwen conflict probe: can the corroborator claim and edited sentence both be true?"""
from __future__ import annotations

import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    a, b = text.find("{"), text.rfind("}")
    if a >= 0 and b > a:
        text = text[a:b + 1]
    return json.loads(text)


def main():
    rows = [json.loads(l) for l in (HERE / "a2_expand_verified.jsonl").open(encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True, dtype=torch.bfloat16).to("cuda")
    model.eval()
    out = (HERE / "a2_expand_conflict.jsonl").open("w", encoding="utf-8")
    n = 0
    for i, r in enumerate(rows, 1):
        case = r["case"]
        edited = r["validation"]["response"]["edited_span"]
        prompt = f"""Claim B: {case['low_triple']}
Sentence C: {edited}

Can Claim B and Sentence C both be true at the same time? If they conflict (different number, negation, opposite fact), answer true; if they are compatible, answer false. Return JSON only: {{"conflict":true/false}}"""
        msgs = [{"role": "system", "content": "Return one JSON object only."},
                {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=40, do_sample=False)
        raw = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        try:
            verdict = parse_json(raw)
        except Exception:
            verdict = {"conflict": False}
        r["conflict_verdict"] = verdict
        r["graph_conflict"] = bool(verdict.get("conflict"))
        n += r["graph_conflict"]
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
        out.flush()
        print(f"[{i}/{len(rows)}] {r['pair_id']} conflict={r['graph_conflict']}")
    out.close()
    print(f"graph conflict {n}/{len(rows)}")


if __name__ == "__main__":
    main()
