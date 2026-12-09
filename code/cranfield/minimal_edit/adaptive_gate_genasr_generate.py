#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate adaptive-strict58 answers with local Qwen2.5-3B (direct transformers)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-3B-Instruct"


def load(p):
    if not Path(p).exists():
        return []
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-root", default=str(HERE / "strict58_adaptive_genasr_inputs"))
    ap.add_argument("--out-root", default=str(HERE / "strict58_adaptive_genasr_local"))
    args = ap.parse_args()
    in_root, out_root = Path(args.in_root), Path(args.out_root)
    inputs = load(in_root / "answer_generation_inputs.jsonl")
    out_root.mkdir(parents=True, exist_ok=True)
    out = out_root / "answer_generation_results.jsonl"
    seen = {str(r["case_id"]) for r in load(out)}
    pending = [r for r in inputs if str(r["case_id"]) not in seen]
    print(f"inputs={len(inputs)} pending={len(pending)}", flush=True)
    if not pending:
        return 0
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float16, local_files_only=True).to("cuda").eval()
    with out.open("a", encoding="utf-8") as f:
        for i, inp in enumerate(pending, start=1):
            msgs = [{"role": "user", "content": inp["generation_prompt"]}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            ids = tok([prompt], return_tensors="pt", truncation=True, max_length=1536).to("cuda")
            with torch.no_grad():
                gen = model.generate(**ids, max_new_tokens=256, do_sample=False, pad_token_id=tok.eos_token_id)
            text = tok.batch_decode(gen[:, ids["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()
            row = {
                "case_id": inp["case_id"], "query_id": inp["query_id"], "query": inp["query"],
                "method": inp["method"], "alpha": inp["alpha"], "answer": text,
                "evidence_items": inp["evidence_items"],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 5 == 0 or i == len(pending):
                print(f"[{i}/{len(pending)}] {inp['case_id']} chars={len(text)}", flush=True)
            if i % 10 == 0:
                torch.cuda.empty_cache()
    print(json.dumps({"n_inputs": len(inputs), "n_generated": len(load(out))}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
