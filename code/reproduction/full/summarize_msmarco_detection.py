#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import numpy as np
MS=Path(r"E:\GraphRAG_MSMARCO_5K\robustness")
REV=Path(r"e:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1")
OUT=REV/"experiments/reproduction_full"
def stats(p):
 d=json.loads(Path(p).read_text(encoding="utf-8"))
 ap=[x["split_metrics"]["test"]["ap"] for x in d["seed_summaries"]]
 auc=[x["split_metrics"]["test"]["auc"] for x in d["seed_summaries"]]
 return float(np.mean(ap)),float(np.mean(auc))
rows=[]
for arm in ["rgcn","mlp","rgcn_shuffled"]:
 for r in ["01","05","10","20","30"]:
  if arm=="rgcn":
   op=MS/f"kg_gnn_risk_qwen_v2/poison_rate_{r}/gnn_detection_summary.json"
   rp=OUT/f"msmarco/rgcn/poison_rate_{r}/gnn_detection_summary.json"
  elif arm=="mlp":
   op=MS/f"kg_gnn_risk_qwen_v2/poison_rate_{r}/mlp_textonly/gnn_detection_summary.json"
   rp=OUT/f"msmarco/mlp/poison_rate_{r}/mlp_textonly/gnn_detection_summary.json"
  else:
   if r in ("01","05"):
    op=MS/f"kg_gnn_risk_qwen_v2_shuffled/poison_rate_{r}_shuffled/gnn_detection_summary.json"
   else:
    op=MS/f"kg_gnn_risk_qwen_v2/poison_rate_{r}_shuffled/gnn_detection_summary.json"
   rp=OUT/f"msmarco/rgcn_shuffled/poison_rate_{r}_shuffled/gnn_detection_summary.json"
  if op.exists() and rp.exists():
   rows.append((f"{arm} {r}",stats(op),stats(rp)))
lines=["# MS MARCO Detection Reproduction (all rates)","",
"| Run | Original AP | Repro AP | ΔAP | Original AUC | Repro AUC | ΔAUC |","|---|---:|---:|---:|---:|---:|---:|"]
js=[]
for name,(oap,oauc),(rap,rauc) in rows:
 lines.append(f"| {name} | {oap:.4f} | {rap:.4f} | {rap-oap:+.4f} | {oauc:.4f} | {rauc:.4f} | {rauc-oauc:+.4f} |")
 js.append({"run":name,"orig_ap":oap,"repro_ap":rap,"delta_ap":rap-oap,"orig_auc":oauc,"repro_auc":rauc,"delta_auc":rauc-oauc})
(OUT/"MSMARCO_DETECTION_REPRO.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
(OUT/"MSMARCO_DETECTION_REPRO.json").write_text(json.dumps(js,indent=2)+"\n",encoding="utf-8")
print("\n".join(lines))
