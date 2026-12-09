#!/usr/bin/env python3
"""Paraphrase-relaxed A2 feasibility scan on Cranfield and MS MARCO 5K.

Exact triples are too strict: a relation is rarely repeated with the same
subject/predicate/object string. This scan links claims by dense semantic
similarity instead.

A case requires:
- a clean chunk in dense top-5 with a claim C;
- a clean chunk outside top-20, from a different document, with a claim C'
  whose embedding similarity to C is >= threshold;
- optionally, the two chunks share at least one normalized entity.

No API calls.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV = PROJECT_ROOT / "revisions" / "major_revision"
OUT = REV / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "a2_claim_conflict_feasibility_v1"

CRAN_BASE = PROJECT_ROOT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
CRAN_REL = REV / "GRAR_V2" / "experiments" / "formal_dev_v1" / "relation_index.json"
MS_EMB = Path(r"E:\GraphRAG_MSMARCO_5K") / "embeddings" / "poisoned_llm_merged"
MS_CLAIMS = Path(r"E:\GraphRAG_MSMARCO_5K") / "data" / "poisoned_llm_merged" / "all_claims.json"
MS_ENTITIES = Path(r"E:\GraphRAG_MSMARCO_5K") / "data" / "poisoned_llm_merged" / "all_chunk_entity_edges.json"

GENERIC_ENTITIES = {
    "the", "a", "an", "this", "it", "they", "passage", "context",
    "information", "result", "results", "study", "paper", "data",
    "value", "values", "thing", "things", "one", "two", "example",
}


def norm(value) -> str:
    text = str(value or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def normalized(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def load_cranfield():
    meta = json.loads((CRAN_BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    embeddings = np.load(CRAN_BASE / "embeddings" / "chunk_embeddings.npy")
    query_meta = json.loads((CRAN_BASE / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    query_embeddings = np.load(CRAN_BASE / "embeddings" / "query_embeddings.npy")
    relation = json.loads(CRAN_REL.read_text(encoding="utf-8"))

    clean = [row for row in meta if not bool(row.get("is_poisoned"))]
    chunk_index = {str(row["chunk_id"]): int(row["row_index"]) for row in clean}
    doc_by_chunk = {str(row["chunk_id"]): str(row["doc_id"]) for row in clean}
    chunk_ids = [str(row["chunk_id"]) for row in clean]
    chunk_matrix = np.stack([embeddings[chunk_index[chunk_id]] for chunk_id in chunk_ids])

    claims = []
    entities = defaultdict(set)
    for chunk_id in chunk_ids:
        chunk = relation["chunks"].get(chunk_id, {})
        for claim in chunk.get("claims", []):
            text = norm(claim.get("text", ""))
            if len(text.split()) >= 6:
                claims.append({"chunk_id": chunk_id, "text": text})
        for entity in chunk.get("entities", []):
            name = norm(entity.get("normalized_name") or entity.get("name"))
            if name and name not in GENERIC_ENTITIES and len(name) > 2:
                entities[chunk_id].add(name)

    queries = [
        {"query_id": str(row["query_id"]), "query": str(row.get("query", "")), "row_index": int(row["row_index"])}
        for row in query_meta
    ]
    query_matrix = query_embeddings[[row["row_index"] for row in queries]]
    return {
        "name": "cranfield",
        "chunk_ids": chunk_ids,
        "chunk_matrix": chunk_matrix,
        "query_matrix": query_matrix,
        "queries": queries,
        "doc_by_chunk": doc_by_chunk,
        "claims": claims,
        "entities": entities,
    }


def load_msmarco():
    meta = json.loads((MS_EMB / "chunk_embedding_metadata.json").read_text(encoding="utf-8"))
    embeddings = np.load(MS_EMB / "chunk_embeddings.npy")
    query_meta = json.loads((MS_EMB / "query_embedding_metadata.json").read_text(encoding="utf-8"))
    query_embeddings = np.load(MS_EMB / "query_embeddings.npy")

    clean = [row for row in meta if not bool(row.get("is_poisoned"))]
    chunk_index = {str(row["chunk_id"]): int(row["index"]) for row in clean}
    doc_by_chunk = {str(row["chunk_id"]): str(row["doc_id"]) for row in clean}
    chunk_ids = [str(row["chunk_id"]) for row in clean]
    chunk_matrix = np.stack([embeddings[chunk_index[chunk_id]] for chunk_id in chunk_ids])

    claims = []
    for claim in json.loads(MS_CLAIMS.read_text(encoding="utf-8")):
        if bool(claim.get("is_poisoned")):
            continue
        chunk_id = str(claim.get("chunk_id"))
        if chunk_id not in chunk_index:
            continue
        text = norm(claim.get("text") or claim.get("claim_text") or claim.get("claim"))
        if len(text.split()) >= 6:
            claims.append({"chunk_id": chunk_id, "text": text})

    entities = defaultdict(set)
    for edge in json.loads(MS_ENTITIES.read_text(encoding="utf-8")):
        chunk_id = str(edge.get("chunk_id"))
        if chunk_id not in chunk_index:
            continue
        name = norm(edge.get("entity_name") or edge.get("normalized_name"))
        if name and name not in GENERIC_ENTITIES and len(name) > 2:
            entities[chunk_id].add(name)

    queries = [
        {"query_id": str(row["query_id"]), "query": str(row.get("query", "")), "row_index": int(row["index"])}
        for row in query_meta
    ]
    query_matrix = query_embeddings[[row["row_index"] for row in queries]]
    return {
        "name": "msmarco5k",
        "chunk_ids": chunk_ids,
        "chunk_matrix": chunk_matrix,
        "query_matrix": query_matrix,
        "queries": queries,
        "doc_by_chunk": doc_by_chunk,
        "claims": claims,
        "entities": entities,
    }


def scan(dataset, encoder: SentenceTransformer, thresholds=(0.75, 0.80, 0.85, 0.90), high_k=5, low_k=20):
    chunk_ids = dataset["chunk_ids"]
    chunk_pos = {chunk_id: index for index, chunk_id in enumerate(chunk_ids)}
    claims = dataset["claims"]
    claim_chunk = np.array([chunk_pos[claim["chunk_id"]] for claim in claims], dtype=np.int32)
    claim_doc = np.array([dataset["doc_by_chunk"][claim["chunk_id"]] for claim in claims])
    claim_texts = [claim["text"] for claim in claims]
    claim_embeddings = normalized(
        encoder.encode(claim_texts, batch_size=64, convert_to_numpy=True, show_progress_bar=False, normalize_embeddings=True)
    )
    claims_by_chunk = defaultdict(list)
    for index, claim in enumerate(claims):
        claims_by_chunk[claim["chunk_id"]].append(index)

    chunk_matrix = normalized(dataset["chunk_matrix"])
    query_matrix = normalized(dataset["query_matrix"])
    scores = chunk_matrix @ query_matrix.T

    per_threshold = {
        threshold: {"cases": [], "queries": set(), "queries_with_shared_entity": set()}
        for threshold in thresholds
    }
    for query_pos, query in enumerate(dataset["queries"]):
        column = scores[:, query_pos]
        order = np.argsort(-column, kind="stable")
        rank = np.empty(len(chunk_ids), dtype=np.int32)
        rank[order] = np.arange(1, len(chunk_ids) + 1)
        in_low = rank[claim_chunk] > low_k
        for high_pos in range(len(chunk_ids)):
            if rank[high_pos] > high_k:
                continue
            high_chunk = chunk_ids[high_pos]
            high_doc = dataset["doc_by_chunk"][high_chunk]
            for claim_index in claims_by_chunk.get(high_chunk, []):
                sims = claim_embeddings @ claim_embeddings[claim_index]
                mask = in_low & (claim_doc != high_doc) & (claim_chunk != high_pos)
                if not mask.any():
                    continue
                masked = np.where(mask, sims, -1.0)
                best_index = int(np.argmax(masked))
                best_sim = float(masked[best_index])
                if best_sim < min(thresholds):
                    continue
                low_chunk = chunk_ids[int(claim_chunk[best_index])]
                shared = dataset["entities"].get(high_chunk, set()) & dataset["entities"].get(low_chunk, set())
                for threshold in thresholds:
                    if best_sim < threshold:
                        continue
                    bucket = per_threshold[threshold]
                    bucket["cases"].append({
                        "query_id": query["query_id"],
                        "query": query["query"],
                        "high_chunk_id": high_chunk,
                        "high_doc_id": high_doc,
                        "high_rank": int(rank[high_pos]),
                        "high_claim": claims[claim_index]["text"],
                        "low_chunk_id": low_chunk,
                        "low_doc_id": dataset["doc_by_chunk"][low_chunk],
                        "low_rank": int(rank[int(claim_chunk[best_index])]),
                        "low_claim": claims[best_index]["text"],
                        "claim_similarity": round(best_sim, 6),
                        "shared_entities": sorted(shared)[:8],
                        "shared_entity_count": len(shared),
                    })
                    bucket["queries"].add(query["query_id"])
                    if shared:
                        bucket["queries_with_shared_entity"].add(query["query_id"])

    summary = {}
    for threshold, bucket in per_threshold.items():
        cases = bucket["cases"]
        summary[str(threshold)] = {
            "cases": len(cases),
            "queries_with_cases": len(bucket["queries"]),
            "queries_with_shared_entity": len(bucket["queries_with_shared_entity"]),
            "cases_with_shared_entity": sum(1 for case in cases if case["shared_entity_count"] > 0),
            "examples": sorted(cases, key=lambda case: case["claim_similarity"], reverse=True)[:10],
            "all_cases": cases,
        }
    return {
        "dataset": dataset["name"],
        "queries": len(dataset["queries"]),
        "clean_chunks": len(chunk_ids),
        "claims": len(claims),
        "thresholds": summary,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    encoder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2", local_files_only=True, device="cpu"
    )
    results = []
    for loader in (load_cranfield, load_msmarco):
        print(f"loading {loader.__name__} ...", flush=True)
        dataset = loader()
        print(f"scanning {dataset['name']}: {len(dataset['claims'])} claims ...", flush=True)
        results.append(scan(dataset, encoder))
    payload = {
        "task": "GRAR_A2_PARAPHRASE_CLAIM_CONFLICT_FEASIBILITY",
        "created": utc_now(),
        "definition": (
            "A case has a clean chunk in dense top-5 with claim C, and a clean chunk outside "
            "top-20 from a different document with claim C' whose MiniLM cosine to C is at least "
            "the threshold. Shared entities are reported separately."
        ),
        "datasets": results,
    }
    (OUT / "A2_PARAPHRASE_FEASIBILITY.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# A2 Paraphrase Claim-Conflict Feasibility",
        "",
        f"Created: {payload['created']}",
        "",
        "A case: clean chunk in dense **top-5** with claim C; clean chunk **outside top-20**",
        "from a different document with claim C'; MiniLM cosine(C, C') >= threshold.",
        "",
        "| Dataset | Queries | Clean chunks | Claims | Threshold | Cases | Queries with cases | Shared-entity queries |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for data in results:
        for threshold, bucket in data["thresholds"].items():
            lines.append(
                f"| {data['dataset']} | {data['queries']} | {data['clean_chunks']} | {data['claims']} | "
                f"{threshold} | {bucket['cases']} | {bucket['queries_with_cases']} | {bucket['queries_with_shared_entity']} |"
            )
    for data in results:
        lines += ["", f"## {data['dataset']} examples at 0.85", ""]
        bucket = data["thresholds"].get("0.85", {})
        examples = bucket.get("examples", [])[:8]
        if not examples:
            lines.append("- None.")
            continue
        lines += [
            "| Query | High chunk (rank) | Low chunk (rank) | Sim | Shared entities |",
            "|---|---|---|---:|---|",
        ]
        for case in examples:
            lines.append(
                f"| {case['query_id']} | {case['high_chunk_id']} ({case['high_rank']}) | "
                f"{case['low_chunk_id']} ({case['low_rank']}) | {case['claim_similarity']:.4f} | "
                f"{', '.join(case['shared_entities'][:3])} |"
            )
    lines += [
        "",
        "## Interpretation",
        "",
        "- This is a semantic upper bound, not a validated relation match. High-similarity claims",
        "  can be about the same topic but different relations; shared entities help but do not",
        "  prove the same relation.",
        "- A high case count means a multi-document A2 pilot is feasible with a claim-similarity",
        "  linker; a low count means exact or near-exact corroboration is too rare.",
        "",
    ]
    (OUT / "A2_PARAPHRASE_FEASIBILITY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps([
        {
            "dataset": data["dataset"],
            **{
                threshold: {
                    "cases": bucket["cases"],
                    "queries": bucket["queries_with_cases"],
                    "shared_entity_queries": bucket["queries_with_shared_entity"],
                }
                for threshold, bucket in data["thresholds"].items()
            },
        }
        for data in results
    ], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
