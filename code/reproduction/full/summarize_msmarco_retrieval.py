#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
from pathlib import Path
MS=Path(r"E:\GraphRAG_MSMARCO_5K\robustness")
OUT=Path(r"e:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\reproduction_full")
def load(p): return json.loads(Path(p).read_text(encoding="utf-8"))
def pick(ds,rows):
 x=[z for z in rows if z.get("dataset_name")==ds and abs(float(z.get("alpha",0))-0.5)<1e-9]
 return float(x[0]["PRR@5"]),float(x[0]["AnyPoisonHit@5"])
def orig(arm,r):
 ds=f"poison_rate_{r}"
 if arm=="rgcn":
  if r in ("01","05"): rows=load(MS/f"real_gnn_graphrag_lowrate_rgcn/summary_poison_rate_{r}.json")
  else: rows=load(MS/"real_gnn_graphrag_qwen_v2/real_gnn_graphrag_summary.json")
 elif arm=="mlp":
  if r in ("01","05"): rows=load(MS/f"real_gnn_graphrag_lowrate_mlp/summary_poison_rate_{r}.json")
  else: rows=load(MS/f"real_gnn_graphrag_mlp/summary_poison_rate_{r}.json")
 else:
  if r in ("01","05"): rows=load(MS/f"real_gnn_graphrag_lowrate_shuffled/summary_poison_rate_{r}.json")
  else: rows=load(MS/f"real_gnn_graphrag_shuffled/summary_poison_rate_{r}.json")
 return pick(ds,rows)
def repro(arm,r):
 d=load(OUT/f"msmarco/retrieval/{arm}/poison_rate_{r}/summary_poison_rate_{r}.json")
 return pick(f"poison_rate_{r}",d)
rows=[]
for arm in ["rgcn","mlp","rgcn_shuffled"]:
 for r in ["01","05","10","20","30"]:
  try: rows.append((f"{arm} {r}",orig(arm,r),repro(arm,r)))
  except Exception as e: print("missing",arm,r,e)
lines=["# MS MARCO Retrieval Reproduction (all rates, alpha=.5)","",
"| Run | Original PRR@5 | Repro PRR@5 | ΔPRR | Original AnyHit@5 | Repro AnyHit@5 | ΔAnyHit |","|---|---:|---:|---:|---:|---:|---:|"]
js=[]
for name,(op,oa),(rp,ra) in rows:
 lines.append(f"| {name} | {op:.5f} | {rp:.5f} | {rp-op:+.5f} | {oa:.4f} | {ra:.4f} | {ra-oa:+.4f} |")
 js.append({"run":name,"orig_prr5":op,"repro_prr5":rp,"delta_prr5":rp-op,"orig_any5":oa,"repro_any5":ra,"delta_any5":ra-oa})
(OUT/"MSMARCO_RETRIEVAL_REPRO.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
(OUT/"MSMARCO_RETRIEVAL_REPRO.json").write_text(json.dumps(js,indent=2)+"\n",encoding="utf-8")
print("\n".join(lines))
