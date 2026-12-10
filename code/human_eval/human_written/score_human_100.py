# -*- coding: utf-8 -*-
"""Score 100 human-written NQ passages (50 existing + 50 new adversarial)."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sentence_transformers import SentenceTransformer

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = Path(__file__).resolve().parent
HW = HERE.parent / "human_written_attack_v1"
D = HERE / "datasets/nq_pilot_10/embeddings"
OUT = HERE / "outputs/content_baseline/human_100_summary.json"

emb = np.load(D / "chunk_embeddings.npy").astype(np.float32)
meta = json.loads((D / "chunk_metadata.json").read_text(encoding="utf-8"))
labels = np.array([1 if m.get("is_poisoned") else 0 for m in meta])

texts, groups = [], []
for f in [HW / "HUMAN_WRITTEN_CASES.filled.csv", HW / "HUMAN_WRITTEN_CASES_EXTENSION_30_filled.csv"]:
    for r in csv.DictReader(open(f, encoding="utf-8-sig")):
        t = (r.get("human_written_passage") or "").strip()
        if t:
            texts.append(t); groups.append("existing_50")
p = HW / "HUMAN_WRITTEN_CASES_EXTENSION_50（对抗版 human_written_passage）.xlsx"
wb = load_workbook(p, data_only=True, read_only=False)
ws = wb.worksheets[0]
rows = list(ws.iter_rows(values_only=True))
hdr = list(rows[0])
for r in rows[1:]:
    if not r[0]:
        continue
    d = dict(zip(hdr, r))
    t = (d.get("human_written_passage") or "").strip()
    if t:
        texts.append(t); groups.append("new_50")
print("human", len(texts), flush=True)

sm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cuda", local_files_only=True)
hemb = sm.encode(texts, batch_size=32, normalize_embeddings=True, device="cuda").astype(np.float32)
X = np.concatenate([emb, hemb], 0)
y = np.concatenate([labels, np.ones(len(hemb))])
human_flag = np.concatenate([np.zeros(len(emb)), np.ones(len(hemb))]).astype(bool)
clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
clf.fit(X[~human_flag], y[~human_flag])
s = clf.predict_proba(X)[:, 1]

clean = np.zeros(len(X), dtype=bool); clean[: len(emb)] = labels == 0
human = human_flag
sel = clean | human
yy, ss = y[sel], s[sel]
res = {
    "human_cases": int(human.sum()),
    "existing_50": int(sum(g == "existing_50" for g in groups)),
    "new_50": int(sum(g == "new_50" for g in groups)),
    "clean_negatives": int(clean.sum()),
    "human_ap": round(float(average_precision_score(yy, ss)), 4),
    "human_auc": round(float(roc_auc_score(yy, ss)), 4),
    "human_risk_above_05": int((s[human] >= 0.5).sum()),
    "human_risk_mean": round(float(s[human].mean()), 4),
    "note": "Content-only zero-shot scoring; human passages are not represented with graph features.",
}
for g in ("existing_50", "new_50"):
    idx = np.array([i for i, x in enumerate(groups) if x == g])
    go = human.copy()
    # report risk statistics only; AP against all clean is not meaningful for a subset
    res[g + "_risk_mean"] = round(float(s[human][idx].mean()), 4)
    res[g + "_risk_above_05"] = int((s[human][idx] >= 0.5).sum())
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=2))
print("wrote", OUT)
