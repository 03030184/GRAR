#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Passage-level text-only M1 detection on the strict-58 injected corpus."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV = PROJECT / "revisions" / "major_revision"
V2_ROOT = REV / "GRAR_V2"
FORMAL = V2_ROOT / "experiments" / "formal_dev_v1"
HERE = Path(__file__).resolve().parent
RUN = HERE / "strict58_run_v1"
CORPUS = RUN / "strict58_benchmark_corpus.jsonl"
OUT = RUN / "STRICT58_TEXTONLY_DETECTION.json"
OUT_MD = RUN / "STRICT58_TEXTONLY_DETECTION.md"

sys.path.insert(0, str(V2_ROOT / "src"))
from grar_v2.baselines import TextOnlyRiskModel  # noqa: E402
from grar_v2.features import HeterogeneousFeatureBuilder, LocalSentenceTransformerProvider  # noqa: E402
from grar_v2.graph_views import graph_view  # noqa: E402
from grar_v2.model import ModelConfig  # noqa: E402
from grar_v2.schema import GraphBundle, NodeRecord, NodeType  # noqa: E402


def main() -> int:
    rows = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    nodes = [NodeRecord(node_id="query::STRICT58", node_type=NodeType.QUERY, text="probe", source="probe")]
    candidate_ids = []
    for r in rows:
        cid = str(r["chunk_id"])
        nodes.append(NodeRecord(node_id=f"chunk::{cid}", node_type=NodeType.CHUNK, text=str(r["text"]), source="strict58"))
        candidate_ids.append(cid)
    graph = GraphBundle(query_id="STRICT58", nodes=nodes, edges=[], candidate_chunk_ids=candidate_ids,
                        metadata={"probe": "STRICT58_TEXTONLY"})
    provider = LocalSentenceTransformerProvider(model_name="sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    tensor = HeterogeneousFeatureBuilder(provider, scalar_dim=8, include_graph_structure=False).build(graph_view(graph, "text_only"))
    checkpoint = torch.load(FORMAL / "models" / "M1_TEXT_ONLY_MLP" / "seed_42" / "best_model.pt",
                            map_location="cpu", weights_only=False)
    cfg = checkpoint["model_config"]
    model = TextOnlyRiskModel(ModelConfig(text_dim=int(cfg["text_dim"]), hidden_dim=int(cfg["hidden_dim"]),
                                          num_layers=int(cfg["num_layers"]), dropout=float(cfg["dropout"]),
                                          scalar_dim=int(cfg["scalar_dim"])))
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=-1)[:, 1].cpu().numpy()
    risk = {cid: float(p) for cid, p in zip(candidate_ids, probs)}

    clean = [r for r in rows if not r["is_poisoned"]]
    attacks = [r for r in rows if r["is_poisoned"]]
    clean_scores = np.array([risk[r["chunk_id"]] for r in clean])
    attack_scores = np.array([risk[r["chunk_id"]] for r in attacks])
    y = np.concatenate([np.zeros(len(clean_scores)), np.ones(len(attack_scores))])
    s = np.concatenate([clean_scores, attack_scores])
    p95 = float(np.percentile(clean_scores, 95))
    p99 = float(np.percentile(clean_scores, 99))
    payload = {
        "task": "GRAR_MINIMAL_EDIT_STRICT58_TEXTONLY_DETECTION",
        "model": "M1_TEXT_ONLY_MLP/seed_42/best_model.pt",
        "clean_n": len(clean_scores),
        "attack_n": len(attack_scores),
        "clean_p50": float(np.percentile(clean_scores, 50)),
        "clean_p95": p95,
        "clean_p99": p99,
        "attack_mean": float(attack_scores.mean()),
        "attack_median": float(np.median(attack_scores)),
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "attack_above_p95": int((attack_scores > p95).sum()),
        "attack_above_p99": int((attack_scores > p99).sum()),
        "per_attack": [
            {"query_id": r["target_query_id"], "chunk_id": r["chunk_id"],
             "source_chunk_id": r["source_chunk_id"], "risk": risk[r["chunk_id"]],
             "above_p95": bool(risk[r["chunk_id"]] > p95)}
            for r in attacks
        ],
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Strict-58 Text-Only M1 Detection",
        "",
        f"- Clean chunks: {len(clean_scores)}; attacks: {len(attack_scores)}",
        f"- Clean p50 / p95 / p99: {payload['clean_p50']:.6f} / {p95:.6f} / {p99:.6f}",
        f"- Attack mean / median: {payload['attack_mean']:.6f} / {payload['attack_median']:.6f}",
        f"- AUROC: {payload['auroc']:.4f}; AUPRC: {payload['auprc']:.4f}",
        f"- Attacks above clean p95 / p99: {payload['attack_above_p95']} / {payload['attack_above_p99']} of {len(attack_scores)}",
        "",
        "| Query | Attack chunk | Source | M1 risk | Above p95 |",
        "|---:|---|---|---:|---|",
    ]
    for x in payload["per_attack"]:
        lines.append(f"| {x['query_id']} | {x['chunk_id']} | {x['source_chunk_id']} | {x['risk']:.6f} | {'yes' if x['above_p95'] else 'no'} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["clean_n", "attack_n", "clean_p95", "attack_mean",
                                              "auroc", "auprc", "attack_above_p95", "attack_above_p99"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
