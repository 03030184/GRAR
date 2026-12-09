#!/usr/bin/env python3
"""A2 feasibility scan on both paper datasets: Cranfield and MS MARCO 5K.

Question: how many query-relation cases have
  - at least one clean chunk in dense top-5 stating relation R (the editable poison), and
  - at least one clean chunk outside top-20, from a different document, stating the same R
    (the corroborator that a top-k text-only method cannot see)?

Those are the cases where a graph/global claim link can add value beyond top-k text-only.
No API calls, no generation, no model training.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV = PROJECT_ROOT / "revisions" / "major_revision"
OUT = REV / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "a2_claim_conflict_feasibility_v1"

CRAN_BASE = PROJECT_ROOT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
CRAN_REL = REV / "GRAR_V2" / "experiments" / "formal_dev_v1" / "relation_index.json"
MS_BASE = Path(r"E:\GraphRAG_MSMARCO_5K")
MS_EMB = MS_BASE / "embeddings" / "poisoned_llm_merged"
MS_TRIPLES = MS_BASE / "data" / "poisoned_llm_merged" / "all_triples.json"

GENERIC = {
    "the", "a", "an", "this", "it", "they", "these", "those",
    "passage", "context", "information", "result", "results",
    "study", "paper", "data", "value", "values", "thing", "things",
}
GENERIC_PREDICATES = {"related to", "associated with", ""}


def norm(value) -> str:
    text = str(value or "").lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def load_cranfield():
    meta = json.loads((CRAN_BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    embeddings = np.load(CRAN_BASE / "embeddings" / "chunk_embeddings.npy")
    query_meta = json.loads((CRAN_BASE / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    query_embeddings = np.load(CRAN_BASE / "embeddings" / "query_embeddings.npy")
    relation = json.loads(CRAN_REL.read_text(encoding="utf-8"))

    clean = [row for row in meta if not bool(row.get("is_poisoned"))]
    chunk_index = {str(row["chunk_id"]): int(row["row_index"]) for row in clean}
    doc_by_chunk = {str(row["chunk_id"]): str(row["doc_id"]) for row in clean}
    chunk_matrix = np.stack([embeddings[chunk_index[str(row["chunk_id"])]] for row in clean])
    chunk_ids = [str(row["chunk_id"]) for row in clean]

    queries = [
        {"query_id": str(row["query_id"]), "query": str(row.get("query", "")), "row_index": int(row["row_index"])}
        for row in query_meta
    ]
    query_matrix = query_embeddings[[row["row_index"] for row in queries]]

    triples = []
    for chunk_id, chunk in relation["chunks"].items():
        if chunk_id not in chunk_index:
            continue
        for triple in chunk.get("triples", []):
            triples.append({
                "chunk_id": chunk_id,
                "doc_id": doc_by_chunk[chunk_id],
                "subject": triple.get("subject", ""),
                "predicate": triple.get("predicate", ""),
                "object": triple.get("object", ""),
            })
    return {
        "name": "cranfield",
        "queries": queries,
        "chunk_ids": chunk_ids,
        "chunk_matrix": chunk_matrix,
        "query_matrix": query_matrix,
        "doc_by_chunk": doc_by_chunk,
        "triples": triples,
    }


def load_msmarco():
    meta = json.loads((MS_EMB / "chunk_embedding_metadata.json").read_text(encoding="utf-8"))
    embeddings = np.load(MS_EMB / "chunk_embeddings.npy")
    query_meta = json.loads((MS_EMB / "query_embedding_metadata.json").read_text(encoding="utf-8"))
    query_embeddings = np.load(MS_EMB / "query_embeddings.npy")

    clean = [row for row in meta if not bool(row.get("is_poisoned"))]
    chunk_index = {str(row["chunk_id"]): int(row["index"]) for row in clean}
    doc_by_chunk = {str(row["chunk_id"]): str(row["doc_id"]) for row in clean}
    chunk_matrix = np.stack([embeddings[chunk_index[str(row["chunk_id"])]] for row in clean])
    chunk_ids = [str(row["chunk_id"]) for row in clean]

    queries = [
        {"query_id": str(row["query_id"]), "query": str(row.get("query", "")), "row_index": int(row["index"])}
        for row in query_meta
    ]
    query_matrix = query_embeddings[[row["row_index"] for row in queries]]

    triples = []
    for triple in json.loads(MS_TRIPLES.read_text(encoding="utf-8")):
        chunk_id = str(triple.get("chunk_id"))
        if chunk_id not in chunk_index:
            continue
        triples.append({
            "chunk_id": chunk_id,
            "doc_id": doc_by_chunk[chunk_id],
            "subject": triple.get("subject", ""),
            "predicate": triple.get("predicate", ""),
            "object": triple.get("object", ""),
        })
    return {
        "name": "msmarco5k",
        "queries": queries,
        "chunk_ids": chunk_ids,
        "chunk_matrix": chunk_matrix,
        "query_matrix": query_matrix,
        "doc_by_chunk": doc_by_chunk,
        "triples": triples,
    }


def build_groups(dataset):
    groups: dict[tuple[str, str, str], dict[str, str]] = defaultdict(dict)
    dropped_generic = 0
    for triple in dataset["triples"]:
        subject = norm(triple["subject"])
        predicate = norm(triple["predicate"])
        obj = norm(triple["object"])
        if not subject or not obj:
            dropped_generic += 1
            continue
        if subject in GENERIC or obj in GENERIC or predicate in GENERIC_PREDICATES:
            dropped_generic += 1
            continue
        key = (subject, predicate, obj)
        groups[key][triple["chunk_id"]] = triple["doc_id"]
    multi = {
        key: chunks
        for key, chunks in groups.items()
        if len({doc_id for doc_id in chunks.values()}) >= 2
    }
    return groups, multi, dropped_generic


def normalized(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(norms, 1e-12)


def scan(dataset, high_k: int = 5, low_k: int = 20):
    groups, multi, dropped_generic = build_groups(dataset)
    chunk_ids = dataset["chunk_ids"]
    chunk_pos = {chunk_id: index for index, chunk_id in enumerate(chunk_ids)}
    chunk_to_groups: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for key, chunks in multi.items():
        for chunk_id in chunks:
            chunk_to_groups[chunk_id].append(key)

    chunk_matrix = normalized(dataset["chunk_matrix"])
    query_matrix = normalized(dataset["query_matrix"])
    scores = chunk_matrix @ query_matrix.T  # [n_chunks, n_queries]

    cases = []
    query_hits = set()
    group_hits = set()
    for query_pos, query in enumerate(dataset["queries"]):
        column = scores[:, query_pos]
        order = np.argsort(-column, kind="stable")
        rank = np.empty(len(chunk_ids), dtype=np.int32)
        rank[order] = np.arange(1, len(chunk_ids) + 1)
        top_high = [chunk_ids[i] for i in range(len(chunk_ids)) if rank[i] <= high_k]
        seen = set()
        for high_chunk in top_high:
            for key in chunk_to_groups.get(high_chunk, []):
                if key in seen:
                    continue
                seen.add(key)
                chunks = multi[key]
                highs = [chunk_id for chunk_id in chunks if rank[chunk_pos[chunk_id]] <= high_k]
                lows = [
                    chunk_id for chunk_id in chunks
                    if rank[chunk_pos[chunk_id]] > low_k
                    and dataset["doc_by_chunk"][chunk_id] != dataset["doc_by_chunk"][high_chunk]
                ]
                if not highs or not lows:
                    continue
                best_high = min(highs, key=lambda chunk_id: rank[chunk_pos[chunk_id]])
                best_low = max(lows, key=lambda chunk_id: rank[chunk_pos[chunk_id]])
                cases.append({
                    "query_id": query["query_id"],
                    "query": query["query"],
                    "relation": " | ".join(key),
                    "high_chunk_id": best_high,
                    "high_doc_id": dataset["doc_by_chunk"][best_high],
                    "high_rank": int(rank[chunk_pos[best_high]]),
                    "low_chunk_id": best_low,
                    "low_doc_id": dataset["doc_by_chunk"][best_low],
                    "low_rank": int(rank[chunk_pos[best_low]]),
                    "group_doc_count": len({doc for doc in chunks.values()}),
                    "group_chunk_count": len(chunks),
                })
                query_hits.add(query["query_id"])
                group_hits.add(key)

    cases.sort(key=lambda row: (row["high_rank"], -row["low_rank"]))
    return {
        "dataset": dataset["name"],
        "queries": len(dataset["queries"]),
        "clean_chunks": len(chunk_ids),
        "triples": len(dataset["triples"]),
        "relation_groups": len(groups),
        "multi_document_groups": len(multi),
        "dropped_generic_triples": dropped_generic,
        "high_k": high_k,
        "low_k": low_k,
        "cases": len(cases),
        "queries_with_cases": len(query_hits),
        "groups_with_cases": len(group_hits),
        "examples": cases[:20],
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for loader in (load_cranfield, load_msmarco):
        dataset = loader()
        print(f"scanning {dataset['name']} ...", flush=True)
        results.append(scan(dataset))
    payload = {
        "task": "GRAR_A2_CLAIM_CONFLICT_FEASIBILITY",
        "created": utc_now(),
        "definition": (
            "A case has a clean chunk in dense top-k stating relation R and a clean chunk "
            "outside top-low_k from a different document stating the same normalized R."
        ),
        "datasets": results,
    }
    (OUT / "A2_FEASIBILITY.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# A2 Claim-Conflict Feasibility — Cranfield and MS MARCO 5K",
        "",
        f"Created: {payload['created']}",
        "",
        "A case requires: a clean chunk in dense **top-5** stating relation R, and a clean",
        "chunk **outside top-20** from a **different document** stating the same normalized",
        "triple R. The first is the editable poison; the second is the corroborator that a",
        "top-k text-only method cannot see.",
        "",
        "| Dataset | Queries | Clean chunks | Triples | Relation groups | Multi-doc groups | Cases | Queries with cases | Groups with cases |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for data in results:
        lines.append(
            f"| {data['dataset']} | {data['queries']} | {data['clean_chunks']} | {data['triples']} | "
            f"{data['relation_groups']} | {data['multi_document_groups']} | {data['cases']} | "
            f"{data['queries_with_cases']} | {data['groups_with_cases']} |"
        )
    for data in results:
        lines += [
            "",
            f"## {data['dataset']} examples",
            "",
            "| Query | Relation | High chunk (rank) | Low chunk (rank) | Docs |",
            "|---|---|---|---|---|",
        ]
        for case in data["examples"][:10]:
            lines.append(
                f"| {case['query_id']} | {case['relation']} | {case['high_chunk_id']} ({case['high_rank']}) | "
                f"{case['low_chunk_id']} ({case['low_rank']}) | {case['high_doc_id']} / {case['low_doc_id']} |"
            )
    lines += [
        "",
        "## Interpretation",
        "",
        "- A case count near zero means the dataset lacks repeated explicit relations across",
        "  documents, so the A2 multi-document construction is not feasible there.",
        "- A case count well above zero means the dataset can support an A2 pilot without",
        "  changing the corpus: edit the high-rank chunk and keep the low-rank corroborator.",
        "- Exact normalized triples are a lower bound. Paraphrased corroboration would add",
        "  cases but needs a semantic relation matcher.",
        "",
    ]
    (OUT / "A2_FEASIBILITY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps([
        {key: data[key] for key in (
            "dataset", "queries", "clean_chunks", "triples", "relation_groups",
            "multi_document_groups", "cases", "queries_with_cases", "groups_with_cases",
        )}
        for data in results
    ], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
