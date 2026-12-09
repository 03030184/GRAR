#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Rebuild aggregate detection summaries from original per-run summaries.

The training scripts always write an aggregate file into their global output root,
even when --out_dir is overridden. The full reproduction therefore overwrote the
aggregate indexes (per-run files are intact). This script rebuilds the indexes from
the original per-run files only (it does not include reproduction_full outputs).
"""
from pathlib import Path
import json, csv

def rebuild(root, out_json, out_csv):
    root=Path(root)
    files=sorted(root.rglob("gnn_detection_summary.json"))
    items=[json.loads(p.read_text(encoding="utf-8")) for p in files]
    Path(out_json).write_text(json.dumps(items,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    rows=[]
    for d in items:
        for s in d.get("seed_summaries",[]):
            for split,m in s.get("split_metrics",{}).items():
                rows.append({"dataset_name":d.get("dataset_name"),"seed":s.get("seed"),"split":split,
                             "best_epoch":s.get("best_epoch"),"threshold":m.get("threshold"),
                             "auc":m.get("auc"),"ap":m.get("ap"),"accuracy":m.get("accuracy"),
                             "precision":m.get("precision"),"recall":m.get("recall"),"f1":m.get("f1"),
                             "num_nodes":m.get("num_nodes"),"num_pos":m.get("num_pos"),"num_neg":m.get("num_neg"),
                             "tp":m.get("tp"),"fp":m.get("fp"),"tn":m.get("tn"),"fn":m.get("fn")})
    fields=["dataset_name","seed","split","best_epoch","threshold","auc","ap","accuracy","precision","recall","f1","num_nodes","num_pos","num_neg","tp","fp","tn","fn"]
    with open(out_csv,"w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(out_json,len(items),"summaries",len(rows),"seed-split rows")

rebuild(r"E:\GraphRAG_Cranfield_Qwen_v2\gnn\unified_sparse_rgcn\outputs",
        r"E:\GraphRAG_Cranfield_Qwen_v2\gnn\unified_sparse_rgcn\outputs\all_gnn_detection_summaries.json",
        r"E:\GraphRAG_Cranfield_Qwen_v2\gnn\unified_sparse_rgcn\outputs\all_gnn_detection_summaries.csv")
rebuild(r"E:\GraphRAG_MSMARCO_5K\robustness\kg_gnn_risk_qwen_v2",
        r"E:\GraphRAG_MSMARCO_5K\robustness\kg_gnn_risk_qwen_v2\all_gnn_detection_summaries.json",
        r"E:\GraphRAG_MSMARCO_5K\robustness\kg_gnn_risk_qwen_v2\all_gnn_detection_summaries.csv")
