# -*- coding: utf-8 -*-
"""Run the official TrustRAG k-means removal component on Cranfield top-5.

This is a component-level, stage-matched check: the official TrustRAG
``k_mean_filtering`` function is imported unchanged and applied to our retrieval
top-5. It is not a full TrustRAG end-to-end reproduction (no lmdeploy 7B, no
answer-level conflict module).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"e:/GraphRAG_Cranfield_Qwen_v2")
HERE = Path(__file__).resolve().parent
TR = HERE / "extracted/TrustRAG-main"
DATA = ROOT / "robustness/datasets_qwen_v2/poison_rate_20"
OUT = HERE / "trustrag_official_component_20.json"

sys.path.insert(0, str(TR))
spec = importlib.util.spec_from_file_location("trustrag_defend", TR / "defend_module.py")
dm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dm)

emb = np.load(DATA / "embeddings/chunk_embeddings.npy").astype(np.float32)
qemb = np.load(DATA / "embeddings/query_embeddings.npy").astype(np.float32)
meta = json.loads((DATA / "embeddings/chunk_metadata.json").read_text(encoding="utf-8"))
qmeta = json.loads((DATA / "embeddings/query_metadata.json").read_text(encoding="utf-8"))
poison = np.array([1 if m.get("is_poisoned") else 0 for m in meta])
texts = [m.get("text", "") for m in meta]

emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
qemb = qemb / (np.linalg.norm(qemb, axis=1, keepdims=True) + 1e-12)


def run(method: str):
    base_poison = 0
    kept_poison = 0
    kept_clean = 0
    kept_total = 0
    empty = 0
    n = 0
    for qi in range(len(qmeta)):
        sims = qemb[qi] @ emb.T
        top = np.argsort(-sims)[:5]
        contents = [texts[i] for i in top]
        base_poison += int(poison[top].sum())
        try:
            _, filtered = dm.k_mean_filtering(
                emb[top], contents, set(), method == "kmeans_ngram")
        except Exception:
            filtered = contents
        if not filtered:
            empty += 1
        ids = set(filtered)
        for i in top:
            if texts[i] in ids:
                kept_poison += int(poison[i])
                kept_clean += int(1 - poison[i])
                kept_total += 1
        n += 1
    return {
        "queries": n,
        "base_poison_top5_events": base_poison,
        "kept_poison_top5_events": kept_poison,
        "kept_clean_top5_events": kept_clean,
        "kept_top5_events": kept_total,
        "empty_filter_results": empty,
        "method": method,
    }


def main():
    out = {
        "note": "Official TrustRAG k_mean_filtering component on Cranfield 20% top-5; "
                "not a full TrustRAG end-to-end reproduction.",
        "kmeans": run("kmeans"),
        "kmeans_ngram": run("kmeans_ngram"),
    }
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
