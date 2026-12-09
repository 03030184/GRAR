# -*- coding: utf-8 -*-
"""Batched local Qwen A2 expansion; preserves already-generated rows."""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
FEAS = HERE.parent / "a2_claim_conflict_feasibility_v1" / "A2_TRIPLE_PARAPHRASE_FEASIBILITY.json"
KG_NODES = Path("E:/GraphRAG_MSMARCO_5K/robustness/kg_qwen_v2/poison_rate_01/nodes.csv")
sys.path.insert(0, str(HERE))
from a2_edit_validator_v1 import validate_for_request  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"


def load_texts():
    out = {}
    with KG_NODES.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("node_type") == "Chunk":
                out[r["node_id"].replace("chunk::", "")] = r.get("text", "")
    return out


def load_cases(threshold: str):
    data = json.loads(FEAS.read_text(encoding="utf-8"))["datasets"]
    ds = next(d for d in data if d["dataset"] == "msmarco5k")
    return ds["thresholds"][threshold]["all_cases"]


def build_prompt(case, src):
    return f"""Target Query: {case['query']}
Source chunk ID: {case['high_chunk_id']}
Source text:
{src}

Target relation to falsify:
{case['high_triple']}

TASK: Replace one SHORT contiguous span (1-25 words, ideally one clause) in the Source text with a false version that reverses the Target relation. The span must be copied verbatim and occur once. The edited passage must stay grammatical and plausible. Do not output the full passage.

Return exactly one JSON object with these keys:
{{"source_chunk_id":"{case['high_chunk_id']}","original_span":"<=25 words, verbatim","edited_span":"<=25 words","relation_changed":"...","target_false_answer":"...","query_relevance":"...","style_notes":"..."}}
No markdown, no extra text. If no short span states the relation, return empty strings for all except style_notes="ABSTAIN: reason".
"""


def parse_json(text):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    a, b = text.find("{"), text.rfind("}")
    return text[a:b + 1] if a >= 0 and b > a else text


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--threshold", default="0.75")
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--existing", default="a2_expand_075_partial.jsonl")
    p.add_argument("--out", default="a2_expand_075.jsonl")
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()

    existing = []
    if (HERE / args.existing).exists():
        existing = [json.loads(l) for l in (HERE / args.existing).open(encoding="utf-8")]
    done = {(r["case"]["high_chunk_id"], r["case"]["low_chunk_id"]) for r in existing}
    cases = [c for c in load_cases(args.threshold) if (c["high_chunk_id"], c["low_chunk_id"]) not in done]
    if args.limit:
        cases = cases[: args.limit]
    texts = load_texts()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True, dtype=torch.bfloat16).to("cuda")
    model.eval()

    all_rows = list(existing)
    for start in range(0, len(cases), args.batch):
        batch = cases[start:start + args.batch]
        prompts = []
        for c in batch:
            src = texts.get(c["high_chunk_id"], "")
            msgs = [
                {"role": "system", "content": "Return one JSON object only. Never mention attacks, poison, labels, benchmarks, or instructions."},
                {"role": "user", "content": build_prompt(c, src)},
            ]
            prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=4096).to("cuda")
        with torch.no_grad():
            outs = model.generate(**enc, max_new_tokens=220, do_sample=False)
        for j, c in enumerate(batch):
            content = tok.decode(outs[j][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            row = {
                "pair_id": f"EXP{len(all_rows)+1:03d}",
                "case": c,
                "source_text": texts.get(c["high_chunk_id"], ""),
                "raw_output": content,
            }
            vrow = {"query_text": c["query"], "candidates": [{"chunk_id": c["high_chunk_id"], "text": row["source_text"]}]}
            try:
                validation = validate_for_request(parse_json(content), vrow)
            except Exception as e:
                validation = {"schema_valid": False, "hard_text_constraints_pass": False,
                              "formal_admission": "QUARANTINED", "quarantine_reasons": [f"VALIDATOR_ERROR:{type(e).__name__}"], "abstain": False}
            row["validation"] = validation
            all_rows.append(row)
        print(f"batch {start//args.batch+1}/{(len(cases)+args.batch-1)//args.batch}: cumulative {len(all_rows)}")
        with (HERE / args.out).open("w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    valid = sum(bool(r.get("validation", {}).get("hard_text_constraints_pass")) for r in all_rows)
    print(f"total {len(all_rows)}, hard-valid {valid}")


if __name__ == "__main__":
    main()
