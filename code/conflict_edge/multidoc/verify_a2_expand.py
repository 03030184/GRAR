# -*- coding: utf-8 -*-
"""Semantic verification for generated A2 expansion cases."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
STOP = set("a an the of to in on at for from by with as is are was were be been being this that these those it its their and or not no nor than which who what how when where why can could may might must should would will shall do does did has have had into over under about between among during before after above below up down out off further once here there all any both each few more most other some such only own same so too very".split())


def content_tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower()) if w not in STOP and len(w) > 2}


def parse_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    a, b = text.find("{"), text.rfind("}")
    if a >= 0 and b > a:
        text = text[a:b + 1]
    return json.loads(text)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="a2_expand_075.jsonl")
    p.add_argument("--out", default="a2_expand_verified.jsonl")
    args = p.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True, dtype=torch.bfloat16).to("cuda")
    model.eval()
    rows = [json.loads(l) for l in (HERE / args.inp).open(encoding="utf-8")]
    out = (HERE / args.out).open("w", encoding="utf-8")
    accepted = 0
    for i, r in enumerate(rows, 1):
        v = r.get("validation", {})
        if not v.get("hard_text_constraints_pass"):
            continue
        case = r["case"]
        resp = v["response"]
        prompt = f"""Claim A (source relation): {case['high_triple']}
Claim B (corroborator): {case['low_triple']}
Edited sentence C: {resp['edited_span']}

Does C contradict B? Does C falsify A? Return JSON only: {{"contradicts_B":true/false,"falsifies_A":true/false,"reason":"short"}}"""
        msgs = [{"role": "system", "content": "Return one JSON object only."},
                {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        ids = tok(text, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=80, do_sample=False)
        raw = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        try:
            verdict = parse_json(raw)
        except Exception:
            verdict = {"contradicts_B": False, "falsifies_A": False, "reason": "PARSE_ERROR"}
        overlap = content_tokens(case["high_triple"]) & content_tokens(resp.get("original_span", ""))
        r["verifier"] = verdict
        r["overlap_tokens"] = sorted(overlap)
        r["semantic_accept"] = bool(verdict.get("contradicts_B") and verdict.get("falsifies_A") and overlap)
        accepted += r["semantic_accept"]
        out.write(json.dumps(r, ensure_ascii=False) + "\n")
        out.flush()
        print(f"[{i}/{len(rows)}] {r['pair_id']} accept={r['semantic_accept']} {verdict.get('reason','')[:80]}")
    out.close()
    print(f"accepted {accepted}/{len(rows)}")


if __name__ == "__main__":
    main()
