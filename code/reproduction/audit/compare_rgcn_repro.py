#!/usr/bin/env python
# -*- coding: utf-8 -*-
import json
from pathlib import Path
import numpy as np
P=Path(r"E:\GraphRAG_Cranfield_Qwen_v2\gnn\unified_sparse_rgcn\outputs\poison_rate_20\gnn_detection_summary.json")
R=Path(__file__).resolve().parent/"rgcn_repro"/"poison_rate_20"/"gnn_detection_summary.json"
def s(p):
 d=json.loads(p.read_text(encoding="utf-8"))
 return [(x["seed"],x["split_metrics"]["test"]["ap"],x["split_metrics"]["test"]["auc"]) for x in d["seed_summaries"]]
a=s(P); b=s(R)
print("original",a); print("repro",b)
print("AP mean original/repro",np.mean([x[1] for x in a]),np.mean([x[1] for x in b]))
print("AUC mean original/repro",np.mean([x[2] for x in a]),np.mean([x[2] for x in b]))
