# -*- coding: utf-8 -*-
"""Trained content-only detector for the NQ numeric-conflict benchmark.

For each query, create three examples: poison (1), source clean (0), corroborator
clean (0). Train a classifier on question+passage MiniLM embeddings with GroupKFold
by query. Detection = poison score > both clean scores on the held-out query.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "nq_a2_manifest_final.jsonl"


def main():
    rows = [json.loads(l) for l in MANIFEST.open(encoding="utf-8")]
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2",
                                local_files_only=True, device="cpu")
    q = [r["query"] for r in rows]
    s = [r["source_text"] for r in rows]
    p = [r["poison_text"] for r in rows]
    c = [r["corroborator_text"] for r in rows]
    qe = model.encode(q, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    se = model.encode(s, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    pe = model.encode(p, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
    ce = model.encode(c, batch_size=64, normalize_embeddings=True, show_progress_bar=False)

    # one sample per (case, variant), group by case
    X, y, groups, variant = [], [], [], []
    for i in range(len(rows)):
        for feat, label, name in ((se[i], 0, "source"), (pe[i], 1, "poison"), (ce[i], 0, "corroborator")):
            X.append(np.concatenate([qe[i], feat]))
            y.append(label)
            groups.append(i)
            variant.append(name)
    X = np.stack(X); y = np.array(y); groups = np.array(groups)
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]

    detected = 0
    details = []
    for i, r in enumerate(rows):
        idx = np.where(groups == i)[0]
        scores = {variant[j]: float(oof[j]) for j in idx}
        ok = scores["poison"] > max(scores["source"], scores["corroborator"])
        detected += ok
        details.append({"case_id": r["case_id"], "query": r["query"], **scores, "detected": bool(ok)})
    out = {"cases": len(rows), "detected": detected,
           "rate": detected / len(rows), "details": details}
    (HERE / "nq_content_baseline.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    lines = ["# NQ Trained Content-Only Baseline", "",
             f"- Cases: {len(rows)}",
             f"- Detection (poison score > source and corroborator): {detected}/{len(rows)}", "",
             "| case | detected | poison | source | corroborator |",
             "|---|---:|---:|---:|---:|"]
    for d in details:
        lines.append(f"| {d['case_id']} | {int(d['detected'])} | {d['poison']:.3f} | {d['source']:.3f} | {d['corroborator']:.3f} |")
    (HERE / "NQ_CONTENT_BASELINE.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"detected {detected}/{len(rows)}")


if __name__ == "__main__":
    main()
