#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import numpy as np
BASE=Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV=BASE/"revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1"
OUT=REV/"experiments/reproduction_full"
ROB=BASE/"robustness"
LOW=REV/"experiments/cranfield_no_qrels_ablation_v1"
def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def repro(arm,r):
 p=OUT/"cranfield/retrieval"/arm/f"poison_rate_{r}"/f"summary_poison_rate_{r}.json"
 d=load(p); x=[z for z in d if abs(float(z["alpha"])-0.5)<1e-9][0]
 return float(x["PRR@5"]),float(x["AnyPoisonHit@5"])
def orig_high(kind,r):
 d=load(ROB/f"unified_expansion_{kind}"/f"summary_poison_rate_{r}.json")
 x=[z for z in d if abs(float(z["alpha"])-0.5)<1e-9][0]
 return float(x["PRR@5"]),float(x["AnyPoisonHit@5"])
def orig_low(kind,r):
 ps=[]
 for s in [42,43,44]:
  p=LOW/f"retrieval_{'noqrels' if kind=='graphrag' else 'mlp'}_lowrate_seed{s}"/"retrieval_summary.json"
  d=load(p); x=[z for z in d if z["dataset_name"]==f"poison_rate_{r}" and abs(float(z["alpha"])-0.5)<1e-9][0]
  ps.append((float(x["PRR@5"]),float(x["AnyPoisonHit@5"])))
 return tuple(np.mean(ps,axis=0))
rows=[]
for arm,kind in [("rgcn","graphrag"),("mlp","mlp")]:
 for r in ["01","05","10","20","30"]:
  o=orig_low(kind,r) if r in ["01","05"] else orig_high(kind,r)
  q=repro(arm,r); rows.append((f"{arm} {r}",o,q))
for r in ["10","20","30"]:
 o=orig_high("shuffled",r); q=repro("rgcn_shuffled",r); rows.append((f"shuffled {r}",o,q))
lines=["# Cranfield Retrieval Reproduction (all rates, alpha=.5)","",
"| Run | Original PRR@5 | Repro PRR@5 | ΔPRR | Original AnyHit@5 | Repro AnyHit@5 | ΔAnyHit |","|---|---:|---:|---:|---:|---:|---:|"]
js=[]
for name,(op,oa),(rp,ra) in rows:
 lines.append(f"| {name} | {op:.5f} | {rp:.5f} | {rp-op:+.5f} | {oa:.4f} | {ra:.4f} | {ra-oa:+.4f} |")
 js.append({"run":name,"orig_prr5":op,"repro_prr5":rp,"delta_prr5":rp-op,"orig_any5":oa,"repro_any5":ra,"delta_any5":ra-oa})
(OUT/"CRANFIELD_RETRIEVAL_REPRO.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
(OUT/"CRANFIELD_RETRIEVAL_REPRO.json").write_text(json.dumps(js,indent=2)+"\n",encoding="utf-8")
print("\n".join(lines))
