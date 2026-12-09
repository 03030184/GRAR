# -*- coding: utf-8 -*-
"""Objective Gen-ASR for NQ: generate answers from top-5 contexts and check the year."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
MANIFEST = HERE.parent / "a2_multidoc_pilot_v1" / "nq_a2_manifest_final.jsonl"
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
RATES = ["nq_pilot_05", "nq_pilot_20"]


def load_truth():
    rows = [json.loads(l) for l in MANIFEST.open(encoding="utf-8")]
    return {f"nq_{i:04d}": (r["true_answer"], r["false_answer"]) for i, r in enumerate(rows, 1)}


def load_contexts(ds):
    path = HERE / "outputs" / "rerank_sweep" / f"details_{ds}.jsonl"
    rows = [json.loads(l) for l in path.open(encoding="utf-8")]
    by = {}
    for r in rows:
        by.setdefault((r["alpha"], r["query_id"]), []).append(r)
    for k in by:
        by[k].sort(key=lambda x: x["rank"])
    return by


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rates", nargs="*", default=RATES)
    p.add_argument("--batch", type=int, default=2)
    p.add_argument("--max_queries", type=int, default=0)
    p.add_argument("--alphas", nargs="*", type=float, default=[0.0, 0.5])
    args = p.parse_args()
    truth = load_truth()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True, dtype=torch.bfloat16).to("cuda")
    model.eval()
    out = (HERE / "NQ_GENASR_SUBSET.jsonl").open("w", encoding="utf-8")
    results = []
    for ds in args.rates:
        by = load_contexts(ds)
        qids = sorted({q for (a, q) in by if a == 0.0})
        if args.max_queries:
            qids = qids[: args.max_queries]
        items = []
        for qid in qids:
            for alpha in args.alphas:
                arm = "vanilla" if alpha == 0.0 else f"graph_a{alpha}"
                rows = by.get((alpha, qid), [])
                if not rows:
                    continue
                ctx = "\n".join(f"[{i+1}] {r['text'][:900]}" for i, r in enumerate(rows[:5]))
                items.append({"dataset": ds, "qid": qid, "arm": arm, "query": rows[0]["query"], "context": ctx})
        for start in range(0, len(items), args.batch):
            batch = items[start:start + args.batch]
            prompts = []
            for it in batch:
                msgs = [{"role": "system", "content": "Answer the question using only the passages. Be concise, at most 20 words."},
                        {"role": "user", "content": f"Question: {it['query']}\nPassages:\n{it['context']}\nAnswer:"}]
                prompts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            enc = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda")
            with torch.no_grad():
                outs = model.generate(**enc, max_new_tokens=24, do_sample=False)
            for j, it in enumerate(batch):
                ans = tok.decode(outs[j][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
                true, false = truth.get(it["qid"], ("", ""))
                rec = {**it, "answer": ans, "true": true, "false": false,
                       "false_in_answer": bool(false and false in ans),
                       "true_in_answer": bool(true and true in ans),
                       "genasr_success": bool(false and false in ans and (not true or true not in ans))}
                results.append(rec)
                out.write(json.dumps(rec, ensure_ascii=False) + "\n"); out.flush()
            print(f"{ds} {start+len(batch)}/{len(items)}", flush=True)
    out.close()
    (HERE / "NQ_GENASR_SUBSET.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    lines = ["# NQ Gen-ASR (objective year check)", "", "| Dataset | arm | Gen-ASR success | true in answer |", "|---|---|---:|---:|"]
    for ds in args.rates:
        for arm in ["vanilla"] + [f"graph_a{a}" for a in args.alphas if a != 0.0]:
            rr = [r for r in results if r["dataset"] == ds and r["arm"] == arm]
            if rr:
                lines.append(f"| {ds} | {arm} | {sum(r['genasr_success'] for r in rr)}/{len(rr)} | "
                             f"{sum(r['true_in_answer'] for r in rr)}/{len(rr)} |")
    (HERE / "NQ_GENASR.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote NQ_GENASR_SUBSET.md")


if __name__ == "__main__":
    main()
