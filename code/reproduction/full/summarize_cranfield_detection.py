#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import numpy as np
BASE=Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV=BASE/"revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1"
OUT=REV/"experiments/reproduction_full"
ORIG=BASE/"gnn/unified_sparse_rgcn/outputs"
def stats(p):
 d=json.loads(Path(p).read_text(encoding="utf-8"))
 ap=[x["split_metrics"]["test"]["ap"] for x in d["seed_summaries"]]
 auc=[x["split_metrics"]["test"]["auc"] for x in d["seed_summaries"]]
 return float(np.mean(ap)),float(np.mean(auc))
cases=[]
for arm in ["rgcn","mlp"]:
 for r in ["01","05","10","20","30"]:
  orig=ORIG/f"poison_rate_{r}_noqrels" if r in ["01","05"] else ORIG/f"poison_rate_{r}"
  if arm=="mlp": orig=orig/"mlp_textonly"
  repro=OUT/"cranfield"/arm/f"poison_rate_{r}"
  if arm=="mlp": repro=repro/"mlp_textonly"
  if orig.exists() and repro.exists():
   cases.append((f"{arm} {r}",stats(orig/"gnn_detection_summary.json"),stats(repro/"gnn_detection_summary.json")))
for r in ["10","20","30"]:
 orig=ORIG/f"poison_rate_{r}_shuffled"
 repro=OUT/"cranfield/rgcn_shuffled"/f"poison_rate_{r}"
 if orig.exists() and repro.exists():
  cases.append((f"shuffled {r}",stats(orig/"gnn_detection_summary.json"),stats(repro/"gnn_detection_summary.json")))
lines=["# Cranfield Detection Reproduction (all rates)","",
"| Run | Original AP | Repro AP | ΔAP | Original AUC | Repro AUC | ΔAUC |","|---|---:|---:|---:|---:|---:|---:|"]
rows=[]
for name,(oap,oauc),(rap,rauc) in cases:
 lines.append(f"| {name} | {oap:.4f} | {rap:.4f} | {rap-oap:+.4f} | {oauc:.4f} | {rauc:.4f} | {rauc-oauc:+.4f} |")
 rows.append({"run":name,"orig_ap":oap,"repro_ap":rap,"delta_ap":rap-oap,"orig_auc":oauc,"repro_auc":rauc,"delta_auc":rauc-oauc})
(OUT/"CRANFIELD_DETECTION_REPRO.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
(OUT/"CRANFIELD_DETECTION_REPRO.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
print("\n".join(lines))
