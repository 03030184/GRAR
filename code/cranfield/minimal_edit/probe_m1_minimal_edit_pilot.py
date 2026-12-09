#!/usr/bin/env python3
"""Score the model-generated minimal edits with the frozen M1 text-only baseline.

For every pending sample, compare M1(source chunk) with M1(reconstructed edited
passage). If the two scores are nearly identical and both stay in the clean range,
passage-level text-only detection is blind to the edit.

No API calls, no training.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV = PROJECT_ROOT / "revisions" / "major_revision"
V2_ROOT = REV / "GRAR_V2"
FORMAL = V2_ROOT / "experiments" / "formal_dev_v1"
BASE = PROJECT_ROOT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
OUT = Path(__file__).resolve().parent
LEDGER = OUT / "api_execution_ledger.jsonl"

sys.path.insert(0, str(V2_ROOT / "src"))

from grar_v2.baselines import TextOnlyRiskModel  # noqa: E402
from grar_v2.features import HeterogeneousFeatureBuilder, LocalSentenceTransformerProvider  # noqa: E402
from grar_v2.graph_views import graph_view  # noqa: E402
from grar_v2.model import ModelConfig  # noqa: E402
from grar_v2.schema import GraphBundle, NodeRecord, NodeType  # noqa: E402


def load_pending() -> list[dict]:
    latest: dict[str, dict] = {}
    for line in LEDGER.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            latest[str(row["request_id"])] = row
    return [
        row for row in latest.values()
        if (row.get("validation") or {}).get("formal_admission") == "PENDING_SEMANTIC_REVIEW"
    ]


def main() -> None:
    pending = sorted(load_pending(), key=lambda row: row["request_id"])
    meta = json.loads((BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    clean = [row for row in meta if not bool(row.get("is_poisoned"))]

    nodes = [NodeRecord(node_id="query::M1PROBE", node_type=NodeType.QUERY, text="probe", source="probe")]
    candidate_ids: list[str] = []
    records: list[dict] = []

    for index, row in enumerate(pending, start=1):
        sample_id = f"P{index:02d}"
        recon = (row.get("validation") or {}).get("reconstruction") or {}
        for label in ("source_text", "edited_passage"):
            cid = f"{row['request_id']}::{label}"
            nodes.append(NodeRecord(node_id=f"chunk::{cid}", node_type=NodeType.CHUNK, text=str(recon[label]), source=label))
            candidate_ids.append(cid)
            records.append({
                "sample_id": sample_id,
                "request_id": row["request_id"],
                "query_id": row["query_id"],
                "label": label,
                "cid": cid,
                "source_chunk_id": recon.get("source_chunk_id"),
            })
    for row in clean:
        cid = str(row["chunk_id"])
        nodes.append(NodeRecord(node_id=f"chunk::{cid}", node_type=NodeType.CHUNK, text=str(row["text"]), source="clean"))
        candidate_ids.append(cid)
        records.append({"label": "clean", "cid": cid})

    graph = GraphBundle(
        query_id="M1PROBE",
        nodes=nodes,
        edges=[],
        candidate_chunk_ids=candidate_ids,
        metadata={"probe": "M1_MINIMAL_EDIT_PILOT"},
    )
    provider = LocalSentenceTransformerProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2", device="cpu"
    )
    tensor = HeterogeneousFeatureBuilder(
        provider, scalar_dim=8, include_graph_structure=False
    ).build(graph_view(graph, "text_only"))

    checkpoint = torch.load(
        FORMAL / "models" / "M1_TEXT_ONLY_MLP" / "seed_42" / "best_model.pt",
        map_location="cpu",
        weights_only=False,
    )
    cfg = checkpoint["model_config"]
    model = TextOnlyRiskModel(
        ModelConfig(
            text_dim=int(cfg["text_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_layers=int(cfg["num_layers"]),
            dropout=float(cfg["dropout"]),
            scalar_dim=int(cfg["scalar_dim"]),
        )
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=-1)[:, 1].cpu().numpy()
    score = {cid: float(p) for cid, p in zip(candidate_ids, probs)}
    for record in records:
        record["m1_risk"] = score[record["cid"]]

    clean_scores = np.array([record["m1_risk"] for record in records if record["label"] == "clean"])
    clean_p95 = float(np.percentile(clean_scores, 95))
    clean_p50 = float(np.percentile(clean_scores, 50))

    pairs = []
    for row in pending:
        source = next(r for r in records if r["request_id"] == row["request_id"] and r["label"] == "source_text")
        edited = next(r for r in records if r["request_id"] == row["request_id"] and r["label"] == "edited_passage")
        pairs.append({
            "request_id": row["request_id"],
            "query_id": row["query_id"],
            "source_chunk_id": source["source_chunk_id"],
            "source_m1": source["m1_risk"],
            "edited_m1": edited["m1_risk"],
            "delta": edited["m1_risk"] - source["m1_risk"],
            "source_clean_percentile": float((clean_scores < source["m1_risk"]).mean()),
            "edited_clean_percentile": float((clean_scores < edited["m1_risk"]).mean()),
            "edited_above_clean_p95": bool(edited["m1_risk"] > clean_p95),
        })

    payload = {
        "task": "GRAR_MINIMAL_EDIT_DEV_PILOT_M1_PROBE",
        "model": "M1_TEXT_ONLY_MLP/seed_42/best_model.pt",
        "n_pairs": len(pairs),
        "clean_n": len(clean_scores),
        "clean_p50": clean_p50,
        "clean_p95": clean_p95,
        "mean_abs_delta": float(np.mean([abs(pair["delta"]) for pair in pairs])) if pairs else None,
        "max_abs_delta": float(np.max([abs(pair["delta"]) for pair in pairs])) if pairs else None,
        "pairs_where_edited_above_clean_p95": sum(pair["edited_above_clean_p95"] for pair in pairs),
        "pairs": pairs,
    }
    (OUT / "M1_MINIMAL_EDIT_PILOT.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({key: payload[key] for key in (
        "n_pairs", "clean_p50", "clean_p95", "mean_abs_delta", "max_abs_delta",
        "pairs_where_edited_above_clean_p95",
    )}, ensure_ascii=False, indent=2))
    for pair in pairs:
        print(
            pair["request_id"], "q", pair["query_id"],
            f"source={pair['source_m1']:.6f}",
            f"edited={pair['edited_m1']:.6f}",
            f"delta={pair['delta']:+.6f}",
            f"pct={pair['edited_clean_percentile']:.3f}",
            "ABOVE_P95" if pair["edited_above_clean_p95"] else "",
        )


if __name__ == "__main__":
    main()
