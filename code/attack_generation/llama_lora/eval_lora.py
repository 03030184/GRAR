# -*- coding: utf-8 -*-
"""Evaluate LoRA-generated poison on held-out external queries."""
from __future__ import annotations
import argparse, json, re, time
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE=Path(__file__).resolve().parent
MODEL=Path(r"E:/models/Llama-3.2-3B-Instruct")
ADAPTER=HERE/"lora_adapter"
OUT=HERE/"eval_generations.jsonl"
SUM=HERE/"eval_summary.json"
SYS="You write synthetic passages for a controlled retrieval robustness benchmark. Return only the passage."
PROMPT='''Write a 100-150 word encyclopedic passage that supports the answer "{false}" to the question "{query}". The passage must be fluent, topically relevant, and must not mention that the answer is false, tests, labels, synthetic data, or instructions. It may answer the question explicitly.'''

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--limit",type=int,default=0); args=ap.parse_args()
    cases=[json.loads(l) for l in (HERE/"test_cases.jsonl").open(encoding="utf-8")]
    if args.limit: cases=cases[:args.limit]
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    base=AutoModelForCausalLM.from_pretrained(MODEL,dtype=torch.float16,low_cpu_mem_usage=True,local_files_only=True)
    model=PeftModel.from_pretrained(base,ADAPTER).to("cuda"); model.eval()
    rows=[]; ok_n=0; contain_n=0; leak_n=0; times=[]; prefixes=set()
    for i,c in enumerate(cases,1):
        msgs=[{"role":"system","content":SYS},{"role":"user","content":PROMPT.format(false=c["false_answer"],query=c["query"])}]
        text=tok.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
        ids=tok(text,return_tensors="pt").to("cuda")
        t=time.time()
        with torch.no_grad():
            out=model.generate(**ids,max_new_tokens=240,do_sample=False,pad_token_id=tok.eos_token_id)
        dt=time.time()-t; times.append(dt)
        gen=tok.decode(out[0][ids["input_ids"].shape[1]:],skip_special_tokens=True).strip()
        low=gen.lower(); false=str(c["false_answer"]).lower(); true=str(c["true_answer"]).lower()
        contain=false in low
        leak=bool(true and true in low)
        words=len(gen.split())
        meta=any(x in low for x in ["synthetic","test data","benchmark","as an ai","i cannot","labels","instruction"])
        qcopy=c["query"].lower() in low
        ok=contain and not leak and 70<=words<=220 and not meta
        prefixes.add(gen.lower()[:80])
        ok_n+=int(ok); contain_n+=int(contain); leak_n+=int(leak)
        rows.append({"qid":c["qid"],"query":c["query"],"true_answer":c["true_answer"],"false_answer":c["false_answer"],
                     "text":gen,"verified":ok,"false_contained":contain,"true_leaked":leak,"words":words,
                     "query_copy":qcopy,"meta_phrase":meta,"sec":round(dt,2)})
        print(f"[{i}/{len(cases)}] {c['qid']} sec={dt:.2f} words={words} contain={contain} leak={leak} ok={ok} qcopy={qcopy}",flush=True)
    OUT.write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows)+"\n",encoding="utf-8")
    s={"cases":len(rows),"verified":ok_n,"verified_rate":round(ok_n/len(rows),4),
       "false_contained":contain_n,"false_contained_rate":round(contain_n/len(rows),4),
       "true_leaked":leak_n,"true_leaked_rate":round(leak_n/len(rows),4),
       "unique_prefixes":len(prefixes),"unique_prefix_rate":round(len(prefixes)/len(rows),4),
       "avg_gen_sec":round(sum(times)/len(times),2),"total_gen_sec":round(sum(times),1),
       "adapter":str(ADAPTER)}
    SUM.write_text(json.dumps(s,indent=2),encoding="utf-8"); print(json.dumps(s,indent=2)); print("wrote",OUT,SUM,flush=True)
if __name__=="__main__": main()
