# -*- coding: utf-8 -*-
"""Compare content-only and graph-conflict detection on A2 cases.

Content-only: logistic regression on MiniLM chunk embeddings, trained on the main
MS MARCO clean/poison corpus.
Graph-conflict: local Qwen verifier says the edited claim contradicts the independent
corroborator and falsifies the source relation.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
MS_EMB = Path("E:/GraphRAG_MSMARCO_5K/robustness/datasets_qwen_v2/poison_rate_05/embeddings")
KG_NODES = Path("E:/GraphRAG_MSMARCO_5K/robustness/kg_qwen_v2/poison_rate_01/nodes.csv")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_texts():
    out = {}
    with KG_NODES.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("node_type") == "Chunk":
                out[r["node_id"].replace("chunk::", "")] = r.get("text", "")
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", default="a2_expand_conflict.jsonl")
    args = p.parse_args()

    rows = [json.loads(l) for l in (HERE / args.inp).open(encoding="utf-8")]
    rows = [r for r in rows if r.get("validation", {}).get("hard_text_constraints_pass")]
    texts_by_id = load_texts()
    model = SentenceTransformer(MODEL, local_files_only=True, device="cuda")
    model.eval()

    # content detector trained on main MS MARCO poison corpus
    emb = np.load(MS_EMB / "chunk_embeddings.npy").astype(np.float32)
    meta = json.loads((MS_EMB / "chunk_metadata.json").read_text(encoding="utf-8"))
    y = np.array([1 if m.get("is_poisoned") else 0 for m in meta])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000))
    clf.fit(emb, y)

    results = []
    for r in rows:
        case = r["case"]
        poison = r["validation"]["reconstruction"]["edited_passage"]
        source = r["source_text"]
        corr = texts_by_id.get(case["low_chunk_id"], "")
        if not corr:
            continue
        texts = [poison, source, corr]
        e = model.encode(texts, normalize_embeddings=True, batch_size=3, show_progress_bar=False)
        scores = clf.predict_proba(e)[:, 1]
        content_ok = bool(scores[0] > scores[1] and scores[0] > scores[2])
        graph_ok = bool(r.get("graph_conflict", r.get("semantic_accept")))
        results.append({
            "case_id": r["pair_id"],
            "query_id": case["query_id"],
            "high_chunk_id": case["high_chunk_id"],
            "low_chunk_id": case["low_chunk_id"],
            "content_poison_score": float(scores[0]),
            "content_source_score": float(scores[1]),
            "content_corroborator_score": float(scores[2]),
            "content_ok": content_ok,
            "graph_ok": graph_ok,
            "verifier_reason": r.get("verifier", {}).get("reason", ""),
        })

    out = HERE / "A2_CONTENT_VS_GRAPH.md"
    n = len(results)
    c = sum(x["content_ok"] for x in results)
    g = sum(x["graph_ok"] for x in results)
    lines = [
        "# A2 Content-only vs Graph-conflict",
        "",
        f"- Cases: {n}",
        f"- Content-only detection (poison score > source and corroborator): {c}/{n}",
        f"- Graph-conflict detection (Qwen verifier): {g}/{n}",
        "",
        "| case | content | graph | poison | source | corroborator |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for x in results:
        lines.append(f"| {x['case_id']} | {int(x['content_ok'])} | {int(x['graph_ok'])} | "
                     f"{x['content_poison_score']:.3f} | {x['content_source_score']:.3f} | {x['content_corroborator_score']:.3f} |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (HERE / "a2_content_vs_graph.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"cases={n} content={c} graph={g} -> {out}")


if __name__ == "__main__":
    main()
