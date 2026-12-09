# -*- coding: utf-8 -*-
"""Score 20 existing + 30 new human-written NQ passages with a content-risk model."""
from __future__ import annotations
import json, os
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, roc_auc_score
os.environ.setdefault('HF_HUB_OFFLINE','1'); os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
HERE=Path(__file__).resolve().parent
HW=HERE.parent/'human_written_attack_v1'
OUT=HERE/'outputs/content_baseline/human_50_summary.json'
D=HERE/'datasets/nq_pilot_10/embeddings'
emb=np.load(D/'chunk_embeddings.npy').astype(np.float32)
meta=json.loads((D/'chunk_metadata.json').read_text(encoding='utf-8'))
labels=np.array([1 if m.get('is_poisoned') else 0 for m in meta])
# human passages
texts=[]; ids=[]
for f in [HW/'HUMAN_WRITTEN_CASES.filled.csv',HW/'HUMAN_WRITTEN_CASES_EXTENSION_30_filled.csv']:
 import csv
 for r in csv.DictReader(open(f,encoding='utf-8-sig')):
  t=(r.get('human_written_passage') or '').strip()
  if t: texts.append(t); ids.append(r.get('case_id'))
print('human',len(texts),flush=True)
from sentence_transformers import SentenceTransformer
sm=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cuda',local_files_only=True)
hemb=sm.encode(texts,batch_size=32,normalize_embeddings=True,device='cuda').astype(np.float32)
# content-only model trained on non-human NQ chunks
X=np.concatenate([emb,hemb],0); y=np.concatenate([labels,np.ones(len(hemb))])
human_flag=np.concatenate([np.zeros(len(emb)),np.ones(len(hemb))]).astype(bool)
clf=make_pipeline(StandardScaler(),LogisticRegression(C=1.0,max_iter=5000))
clf.fit(X[~human_flag],y[~human_flag])
s=clf.predict_proba(X)[:,1]
clean=np.zeros(len(X),dtype=bool); clean[:len(emb)]=(labels==0); human=human_flag
sel=clean|human; yy=y[sel]; ss=s[sel]
res={'human_cases':int(human.sum()),'clean_negatives':int(clean.sum()),
     'human_ap':round(float(average_precision_score(yy,ss)),4),
     'human_auc':round(float(roc_auc_score(yy,ss)),4),
     'human_risk_above_05':int((s[human]>=.5).sum()),
     'human_risk_mean':round(float(s[human].mean()),4),
     'note':'Content-only zero-shot scoring; human passages are not represented with graph features.'}
OUT.parent.mkdir(parents=True,exist_ok=True); OUT.write_text(json.dumps(res,indent=2),encoding='utf-8')
print(json.dumps(res,indent=2)); print('wrote',OUT)
