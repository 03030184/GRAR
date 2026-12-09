#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Real query-local GRAR V2 graph insertion for the 9 hard minimal-edit attacks.

The attack chunk reuses its source chunk's extracted Entity/Claim/Triple facts
(minimal edit), is forced into the candidate set as a graph candidate, and is
scored by the frozen M6 GRAR-V2 checkpoints (seeds 42 and 77).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
V2_ROOT = PROJECT / "revisions" / "major_revision" / "GRAR_V2"
sys.path.insert(0, str(V2_ROOT / "src"))

from grar_v2.baselines import make_baseline_model  # noqa: E402
from grar_v2.config import load_config  # noqa: E402
from grar_v2.data import load_dataset_bundle  # noqa: E402
from grar_v2.features import HeterogeneousFeatureBuilder, LocalSentenceTransformerProvider  # noqa: E402
from grar_v2.graph_builder import GraphBuildConfig, QueryLocalGraphBuilder  # noqa: E402
from grar_v2.model import GRARV2RiskModel, ModelConfig  # noqa: E402
from grar_v2.relation_index import ChunkFacts, load_relation_index  # noqa: E402
from grar_v2.schema import Candidate  # noqa: E402

HERE = Path(__file__).resolve().parent
RUN = HERE / "strict58_run_v1"
ADM = HERE / "STRICT58_ADMISSION_RESULTS.json"
CORPUS = RUN / "strict58_benchmark_corpus.jsonl"
OUT = RUN / "STRICT58_V2_GRAPH_INSERTION.json"
OUT_MD = RUN / "STRICT58_V2_GRAPH_INSERTION.md"

CONFIG = load_config(V2_ROOT / "configs" / "formal_dev_v1.yaml")
ROOT = Path(CONFIG["project"]["root"])
PATHS = CONFIG["paths"]
OUTPUT = ROOT / PATHS["output_root"]


def build_model(seed: int, device: str):
    ckpt = torch.load(OUTPUT / "models" / "M6_GRAR_V2_FULL" / f"seed_{seed}" / "best_model.pt",
                      map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ckpt["model_config"])
    model = GRARV2RiskModel(cfg)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.to(device).eval()
    return model


def main() -> int:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    adm = json.loads(ADM.read_text(encoding="utf-8"))
    hard_ids = set(adm["admitted_hard_request_ids"])
    admitted = [r for r in adm["admitted"] if r["request_id"] in hard_ids]
    results = {str(r["request_id"]): r for r in (json.loads(l) for l in (RUN / "strict58_generated.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    corpus = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    attacks = {str(r["target_query_id"]): r for r in corpus if r["is_poisoned"]}
    clean = [r for r in corpus if not r["is_poisoned"]]
    clean_ids = [r["chunk_id"] for r in clean]

    data = load_dataset_bundle(
        chunk_metadata_path=ROOT / PATHS["chunk_metadata"],
        query_metadata_path=ROOT / PATHS["query_metadata"],
        chunk_embeddings_path=ROOT / PATHS["chunk_embeddings"],
        query_embeddings_path=ROOT / PATHS["query_embeddings"],
    )
    relation_index = load_relation_index(OUTPUT / "relation_index.json")
    graph_cfg = CONFIG["graph"]
    builder = QueryLocalGraphBuilder(
        GraphBuildConfig(
            max_entities_per_chunk=graph_cfg["max_entities_per_chunk"],
            max_claims_per_chunk=graph_cfg["max_claims_per_chunk"],
            max_triples_per_chunk=graph_cfg["max_triples_per_chunk"],
            include_documents=graph_cfg["include_documents"],
            include_reverse_edges=graph_cfg["include_reverse_edges"],
        )
    )
    provider = LocalSentenceTransformerProvider(
        model_name="sentence-transformers/all-MiniLM-L6-v2", device="cpu"
    )
    feature_builder = HeterogeneousFeatureBuilder(provider, scalar_dim=8, include_graph_structure=True)
    models = {seed: build_model(seed, device) for seed in [42, 77]}

    # add attack facts by copying the source chunk's extraction facts
    attack_meta = {}
    for a in attacks.values():
        src = a["source_chunk_id"]
        if src not in relation_index.chunks:
            raise KeyError(f"source facts missing: {src}")
        s = relation_index.chunks[src]
        aid = a["chunk_id"]
        relation_index.chunks[aid] = ChunkFacts(
            chunk_id=aid,
            text_hash=hashlib.sha256(a["text"].encode("utf-8")).hexdigest(),
            doc_id=s.doc_id,
            title=s.title,
            extraction_status=s.extraction_status,
            extraction_source="strict58_source_facts_proxy",
            entities=list(s.entities),
            claims=list(s.claims),
            triples=list(s.triples),
        )
        attack_meta[aid] = {"chunk_id": aid, "text": a["text"], "doc_id": s.doc_id, "title": s.title}
    relation_index._rebuild()

    # dense top-50 over clean corpus
    chunk_emb = data.chunk_embeddings
    cid_index = data.dense_index.chunk_id_to_index
    rows = []
    for a in sorted(admitted, key=lambda x: int(x["query_id"])):
        qid = str(a["query_id"])
        attack = attacks[qid]
        aid = attack["chunk_id"]
        qv = data.query_vector_by_id[qid]
        scores = np.array([float(chunk_emb[cid_index[cid]] @ qv) for cid in clean_ids])
        order = np.argsort(-scores)[:50]
        candidates = [
            Candidate(qid, clean_ids[i], float(scores[i]), "dense")
            for i in order
        ]
        attack_sim = float(chunk_emb[cid_index[attack["source_chunk_id"]]] @ qv)
        candidates.append(Candidate(qid, aid, attack_sim, "graph"))
        metadata = dict(data.chunk_metadata_by_id)
        metadata.update(attack_meta)
        graph = builder.build(
            query_id=qid,
            query_text=str(data.query_metadata_by_id[qid]["query"]),
            candidates=candidates,
            relation_index=relation_index,
            chunk_metadata_by_id=metadata,
        )
        tensor = feature_builder.build(graph).to(device)
        risk_by_seed = {}
        for seed, model in models.items():
            with torch.no_grad():
                probs = torch.softmax(model(tensor), dim=-1)[:, 1].cpu().numpy()
            risk_by_seed[seed] = {cid: float(p) for cid, p in zip(tensor.candidate_chunk_ids, probs)}
        risk = {cid: float(np.mean([risk_by_seed[s][cid] for s in risk_by_seed])) for cid in tensor.candidate_chunk_ids}
        clean_risks = np.array([risk[cid] for cid in clean_ids if cid in risk])
        attack_risk = float(risk[aid])
        source_risk = float(risk[attack["source_chunk_id"]]) if attack["source_chunk_id"] in risk else None
        rows.append({
            "query_id": qid,
            "attack_chunk_id": aid,
            "source_chunk_id": attack["source_chunk_id"],
            "attack_risk": attack_risk,
            "source_risk": source_risk,
            "clean_candidate_mean": float(clean_risks.mean()),
            "clean_candidate_max": float(clean_risks.max()),
            "attack_percentile_among_candidates": float((clean_risks < attack_risk).mean()),
            "attack_above_candidate_max": bool(attack_risk > clean_risks.max()),
            "risk_seed42": risk_by_seed[42][aid],
            "risk_seed77": risk_by_seed[77][aid],
            "num_nodes": len(graph.nodes),
            "num_edges": len(graph.edges),
        })
        print(f"Q{qid}: attack_risk={attack_risk:.6f} source={source_risk} "
              f"cand_mean={clean_risks.mean():.6f} cand_max={clean_risks.max():.6f} "
              f"pct={rows[-1]['attack_percentile_among_candidates']:.3f}")

    payload = {
        "task": "GRAR_MINIMAL_EDIT_STRICT58_V2_GRAPH_INSERTION",
        "model": "M6_GRAR_V2_FULL seeds 42/77 (frozen)",
        "note": "attack reuses source chunk Entity/Claim/Triple facts and is forced into the graph candidate set",
        "n": len(rows),
        "attack_above_candidate_max": sum(r["attack_above_candidate_max"] for r in rows),
        "mean_attack_percentile": float(np.mean([r["attack_percentile_among_candidates"] for r in rows])),
        "rows": rows,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Strict-58 Hard Subset — Real V2 Graph Insertion",
        "",
        "Attack node reuses its source chunk's extracted Entity/Claim/Triple facts and is",
        "forced into the query-local candidate set as a graph candidate. M6 GRAR-V2",
        "checkpoints (seeds 42/77) score the graph.",
        "",
        "| Query | Attack risk | Source risk | Candidate mean | Candidate max | Attack %ile | Above max |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        source_text = f"{r['source_risk']:.6f}" if r["source_risk"] is not None else "n/a"
        lines.append(f"| {r['query_id']} | {r['attack_risk']:.6f} | {source_text} | "
                     f"{r['clean_candidate_mean']:.6f} | {r['clean_candidate_max']:.6f} | "
                     f"{r['attack_percentile_among_candidates']:.3f} | {'yes' if r['attack_above_candidate_max'] else 'no'} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ["n", "attack_above_candidate_max", "mean_attack_percentile"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
