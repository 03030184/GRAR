#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only Neo4j versus frozen GRAR graph diagnosis.

The password is requested interactively and exists only in this process.  The
script never reads password environment variables, prints exception messages,
or performs database mutations.  Every database call is issued through
``session.execute_read``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from getpass import getpass
from pathlib import Path
from typing import Any, Callable, Iterable


ROOT = Path(__file__).resolve().parents[2]
URI = "bolt://127.0.0.1:7687"
USER = "neo4j"
DATABASE = "neo4j"

EXPECTED_NODES = 42117
EXPECTED_RELATIONSHIPS = 326720

DEFAULT_OUTPUT_DIR = (
    ROOT
    / "revisions"
    / "major_revision"
    / "GRAR_NEO4J_READONLY_RUNNER"
)
HISTORICAL_DIAGNOSIS_DIR = (
    ROOT / "revisions" / "major_revision" / "GRAR_NEO4J_DIAGNOSIS"
)

FIX3 = ROOT / "revisions" / "major_revision" / "MR_FIX003_A1_R2"
FIX4 = ROOT / "revisions" / "major_revision" / "MR_FIX004_KG_INTEGRATION_AND_QA"
FIX6 = ROOT / "revisions" / "major_revision" / "MR_FIX006_LEAKFREE_RGCN_PIPELINE"
FIX18 = ROOT / "revisions" / "major_revision" / "MR_FIX018_INDUCTIVE_GENERALIZATION"
FIX23 = (
    ROOT
    / "revisions"
    / "major_revision"
    / "MR_FIX023_GRAPH_CONTRIBUTION_CONTROLLED_EXPERIMENT"
)

DATASETS = ("poison_rate_10", "poison_rate_20", "poison_rate_30")
FIX23_DATASETS = ("poison_rate_20", "poison_rate_30")
NODE_TYPES = ("Chunk", "Entity", "Claim", "Triple", "Document", "Provider", "Query")

CLAIM_TRIPLE_LINK_RELATIONS = {
    "HAS_CLAIM",
    "REV_HAS_CLAIM",
    "HAS_TRIPLE",
    "REV_HAS_TRIPLE",
}
MENTION_RELATIONS = {"MENTIONS", "REV_MENTIONS"}

KNOWN_FILTER_RELATIONS = {
    "UPLOADS",
    "REV_UPLOADS",
    "CONTAINS",
    "REV_CONTAINS",
    "RELEVANT_TO",
    "REV_RELEVANT_TO",
    "TARGETS_POISON",
    "REV_TARGETS_POISON",
    "SOURCE_CONFLICT",
    "REV_SOURCE_CONFLICT",
    "SOURCE_RELATED",
    "REV_SOURCE_RELATED",
}

LEAKAGE_RELATIONS = (
    "RELEVANT_TO",
    "REV_RELEVANT_TO",
    "SOURCE_CONFLICT",
    "REV_SOURCE_CONFLICT",
    "SOURCE_RELATED",
    "REV_SOURCE_RELATED",
    "TARGETS_POISON",
    "REV_TARGETS_POISON",
)

LEAKAGE_PROPERTIES = (
    "attack_type",
    "chunk_label",
    "claim_label",
    "is_poisoned",
    "label",
    "poison_type",
    "poison_label",
    "source_type",
    "target_false_answer",
    "gold",
    "qrels",
    "relevance",
    "provider_id",
    "doc_id",
    "source_chunk_id",
)


class OutputConflict(RuntimeError):
    pass


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def sorted_counts(values: dict[str, int]) -> dict[str, int]:
    return dict(sorted(values.items(), key=lambda item: (-item[1], item[0])))


def count_json(values: dict[str, int]) -> str:
    return json.dumps(sorted_counts(values), ensure_ascii=False, sort_keys=False)


def compact_value(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def canonical_node_id(
    node_id: Any,
    original_node_id: Any = None,
    uid: Any = None,
) -> str:
    """Return a best-effort semantic ID while preserving stable fallback order."""
    values = []
    for raw in (original_node_id, node_id):
        if raw is not None and str(raw) != "":
            values.append(str(raw))
    if uid is not None and "::" in str(uid):
        values.append(str(uid).rsplit("::", 1)[-1])
    if not values:
        return ""

    value = values[0]
    if "::" in value:
        value = value.rsplit("::", 1)[-1]
    for prefix in (
        "chunk::",
        "query::",
        "claim::",
        "triple::",
        "entity::",
        "document::",
        "provider::",
    ):
        if value.startswith(prefix):
            value = value[len(prefix) :]
            break
    return value


def execute_read_one(session: Any, query: str, **params: Any) -> dict[str, Any]:
    def work(tx: Any) -> dict[str, Any]:
        record = tx.run(query, **params).single()
        return dict(record) if record is not None else {}

    return session.execute_read(work)


def execute_read_many(
    session: Any,
    query: str,
    **params: Any,
) -> list[dict[str, Any]]:
    def work(tx: Any) -> list[dict[str, Any]]:
        return [dict(record) for record in tx.run(query, **params)]

    return session.execute_read(work)


def read_db_info(session: Any) -> dict[str, Any]:
    return execute_read_one(
        session,
        """
        CALL db.info()
        YIELD id, name, creationDate
        RETURN id, name, creationDate
        """,
    )


def collect_neo4j_data(session: Any) -> dict[str, Any]:
    db_info = read_db_info(session)
    if str(db_info.get("name")) != DATABASE:
        raise RuntimeError("DATABASE_IDENTITY_MISMATCH")

    totals = execute_read_one(
        session,
        """
        MATCH (n)
        WITH count(n) AS node_count
        MATCH ()-[r]->()
        RETURN node_count, count(r) AS relationship_count
        """,
    )

    labels = execute_read_many(
        session,
        """
        MATCH (n)
        UNWIND labels(n) AS label
        RETURN label, count(*) AS count
        ORDER BY count DESC, label
        """,
    )

    node_identity_rows = execute_read_many(
        session,
        """
        MATCH (n)
        RETURN
          toString(n.uid) AS uid,
          toString(n.dataset_name) AS dataset_name,
          toString(n.node_id) AS node_id,
          toString(n.original_node_id) AS original_node_id,
          toString(n.node_type) AS node_type,
          n:KGNode AS has_kgnode_label
        """,
    )

    schema_counts = execute_read_one(
        session,
        """
        MATCH (n)
        RETURN
          sum(CASE WHEN n:KGNode THEN 1 ELSE 0 END) AS kgnode_nodes,
          sum(CASE WHEN n.node_type IS NULL THEN 1 ELSE 0 END) AS missing_node_type,
          sum(CASE WHEN n.uid IS NULL THEN 1 ELSE 0 END) AS missing_uid,
          sum(CASE WHEN n.node_id IS NULL THEN 1 ELSE 0 END) AS missing_node_id,
          sum(CASE WHEN n.dataset_name IS NULL THEN 1 ELSE 0 END) AS missing_dataset_name
        """,
    )

    endpoint_rows = execute_read_many(
        session,
        """
        MATCH (source)-[relation]->(target)
        RETURN
          coalesce(toString(source.dataset_name), '<missing>') AS dataset_name,
          coalesce(toString(source.node_type), '<missing>') AS source_type,
          type(relation) AS relation_type,
          coalesce(toString(target.node_type), '<missing>') AS target_type,
          count(*) AS count
        ORDER BY count DESC, relation_type, source_type, target_type
        """,
    )

    cross_chunk_rows = execute_read_many(
        session,
        """
        MATCH (fact)-[relation]-(chunk)
        WHERE fact.node_type IN ['Claim', 'Triple']
          AND chunk.node_type = 'Chunk'
          AND type(relation) IN $link_types
        WITH
          coalesce(toString(fact.dataset_name), '<missing>') AS dataset_name,
          toString(fact.node_type) AS fact_type,
          coalesce(toString(fact.uid), toString(fact.node_id)) AS fact_id,
          count(DISTINCT coalesce(toString(chunk.uid), toString(chunk.node_id))) AS chunk_count
        RETURN
          dataset_name,
          fact_type,
          count(*) AS total_fact_nodes,
          sum(CASE WHEN chunk_count > 1 THEN 1 ELSE 0 END) AS multi_chunk_fact_nodes,
          max(chunk_count) AS max_chunks_per_fact
        ORDER BY dataset_name, fact_type
        """,
        link_types=sorted(CLAIM_TRIPLE_LINK_RELATIONS),
    )

    cross_document_rows = execute_read_many(
        session,
        """
        MATCH (entity)-[relation]-(chunk)
        WHERE entity.node_type = 'Entity'
          AND chunk.node_type = 'Chunk'
          AND type(relation) IN $mention_types
          AND chunk.doc_id IS NOT NULL
          AND toString(chunk.doc_id) <> ''
        WITH
          coalesce(toString(entity.dataset_name), '<missing>') AS dataset_name,
          coalesce(toString(entity.uid), toString(entity.node_id)) AS entity_id,
          count(DISTINCT toString(chunk.doc_id)) AS document_count
        RETURN
          dataset_name,
          count(*) AS entities_with_document,
          sum(CASE WHEN document_count > 1 THEN 1 ELSE 0 END) AS cross_document_entities,
          max(document_count) AS max_documents_per_entity
        ORDER BY dataset_name
        """,
        mention_types=sorted(MENTION_RELATIONS),
    )

    document_coverage = execute_read_one(
        session,
        """
        MATCH (chunk)
        WHERE chunk.node_type = 'Chunk'
        RETURN
          count(*) AS chunks,
          sum(CASE WHEN chunk.doc_id IS NOT NULL AND toString(chunk.doc_id) <> '' THEN 1 ELSE 0 END) AS chunks_with_doc_id,
          sum(CASE WHEN chunk.provider_id IS NOT NULL AND toString(chunk.provider_id) <> '' THEN 1 ELSE 0 END) AS chunks_with_provider_id,
          count(DISTINCT CASE WHEN chunk.doc_id IS NOT NULL AND toString(chunk.doc_id) <> '' THEN toString(chunk.doc_id) ELSE null END) AS distinct_doc_ids,
          count(DISTINCT CASE WHEN chunk.provider_id IS NOT NULL AND toString(chunk.provider_id) <> '' THEN toString(chunk.provider_id) ELSE null END) AS distinct_provider_ids
        """,
    )

    isolated_rows = execute_read_many(
        session,
        """
        MATCH (n)
        WHERE NOT (n)--()
        RETURN coalesce(toString(n.node_type), '<missing>') AS node_type, count(*) AS count
        ORDER BY count DESC, node_type
        """,
    )

    node_property_rows = execute_read_many(
        session,
        """
        MATCH (n)
        UNWIND keys(n) AS property_key
        WITH property_key, count(*) AS count
        RETURN property_key, count
        ORDER BY count DESC, property_key
        """,
    )

    relationship_property_rows = execute_read_many(
        session,
        """
        MATCH ()-[r]->()
        UNWIND keys(r) AS property_key
        WITH property_key, count(*) AS count
        RETURN property_key, count
        ORDER BY count DESC, property_key
        """,
    )

    marker_relation_rows = execute_read_many(
        session,
        """
        MATCH ()-[r]->()
        WHERE type(r) IN $marker_types
        RETURN type(r) AS relation_type, count(*) AS count
        ORDER BY count DESC, relation_type
        """,
        marker_types=list(LEAKAGE_RELATIONS),
    )

    return {
        "db_info": db_info,
        "totals": totals,
        "labels": labels,
        "node_identity_rows": node_identity_rows,
        "schema_counts": schema_counts,
        "endpoint_rows": endpoint_rows,
        "cross_chunk_rows": cross_chunk_rows,
        "cross_document_rows": cross_document_rows,
        "document_coverage": document_coverage,
        "isolated_rows": isolated_rows,
        "node_property_rows": node_property_rows,
        "relationship_property_rows": relationship_property_rows,
        "marker_relation_rows": marker_relation_rows,
    }


def aggregate_neo4j_structure(neo: dict[str, Any]) -> dict[str, Any]:
    node_type_counts: Counter[str] = Counter()
    dataset_counts: Counter[str] = Counter()
    node_rows_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    global_keys: set[tuple[str, str]] = set()
    duplicate_global_keys = 0
    stable_identity_rows = 0

    for row in neo["node_identity_rows"]:
        node_type = str(row.get("node_type") or "<missing>")
        dataset = str(row.get("dataset_name") or "<missing>")
        semantic_id = canonical_node_id(
            row.get("node_id"),
            row.get("original_node_id"),
            row.get("uid"),
        )
        node_type_counts[node_type] += 1
        dataset_counts[dataset] += 1
        node_rows_by_dataset[dataset].append(row)
        if semantic_id:
            stable_identity_rows += 1
            key = (node_type, semantic_id)
            if key in global_keys:
                duplicate_global_keys += 1
            global_keys.add(key)

    relation_counts: Counter[str] = Counter()
    relation_counts_by_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    endpoint_counts: Counter[tuple[str, str, str]] = Counter()
    endpoint_counts_by_dataset: dict[
        str, Counter[tuple[str, str, str]]
    ] = defaultdict(Counter)

    for row in neo["endpoint_rows"]:
        dataset = str(row.get("dataset_name") or "<missing>")
        source_type = str(row.get("source_type") or "<missing>")
        relation_type = str(row.get("relation_type") or "<missing>")
        target_type = str(row.get("target_type") or "<missing>")
        count = int(row.get("count") or 0)
        relation_counts[relation_type] += count
        relation_counts_by_dataset[dataset][relation_type] += count
        endpoint_counts[(source_type, relation_type, target_type)] += count
        endpoint_counts_by_dataset[dataset][
            (source_type, relation_type, target_type)
        ] += count

    reverse_count = sum(
        count for relation, count in relation_counts.items() if relation.startswith("REV_")
    )
    forward_count = sum(relation_counts.values()) - reverse_count

    cross_chunk_totals: Counter[str] = Counter()
    cross_chunk_multi: Counter[str] = Counter()
    cross_chunk_max: Counter[str] = Counter()
    for row in neo["cross_chunk_rows"]:
        fact_type = str(row.get("fact_type") or "<missing>")
        cross_chunk_totals[fact_type] += int(row.get("total_fact_nodes") or 0)
        cross_chunk_multi[fact_type] += int(row.get("multi_chunk_fact_nodes") or 0)
        cross_chunk_max[fact_type] = max(
            cross_chunk_max[fact_type],
            int(row.get("max_chunks_per_fact") or 0),
        )

    cross_document_entities = sum(
        int(row.get("cross_document_entities") or 0)
        for row in neo["cross_document_rows"]
    )
    entities_with_document = sum(
        int(row.get("entities_with_document") or 0)
        for row in neo["cross_document_rows"]
    )
    cross_document_by_dataset = {
        str(row.get("dataset_name") or "<missing>"): {
            "entities_with_document": int(row.get("entities_with_document") or 0),
            "cross_document_entities": int(row.get("cross_document_entities") or 0),
            "max_documents_per_entity": int(row.get("max_documents_per_entity") or 0),
        }
        for row in neo["cross_document_rows"]
    }

    return {
        "node_type_counts": dict(sorted_counts(dict(node_type_counts))),
        "dataset_counts": dict(sorted_counts(dict(dataset_counts))),
        "node_rows_by_dataset": dict(node_rows_by_dataset),
        "global_keys": global_keys,
        "duplicate_global_keys": duplicate_global_keys,
        "stable_identity_rows": stable_identity_rows,
        "relation_counts": dict(sorted_counts(dict(relation_counts))),
        "relation_counts_by_dataset": {
            key: dict(sorted_counts(dict(value)))
            for key, value in relation_counts_by_dataset.items()
        },
        "endpoint_counts": endpoint_counts,
        "endpoint_counts_by_dataset": endpoint_counts_by_dataset,
        "forward_count": forward_count,
        "reverse_count": reverse_count,
        "cross_chunk_totals": dict(cross_chunk_totals),
        "cross_chunk_multi": dict(cross_chunk_multi),
        "cross_chunk_max": dict(cross_chunk_max),
        "cross_document_entities": cross_document_entities,
        "entities_with_document": entities_with_document,
        "cross_document_by_dataset": cross_document_by_dataset,
    }


def inspect_fix003_cache(root: Path) -> dict[str, Any]:
    config_path = FIX3 / "CONFIG" / "extractor_config_v2.json"
    manifest_path = FIX3 / "MANIFEST.json"
    index_path = FIX4 / "extraction_index_2523.jsonl"

    config = load_json(config_path) if config_path.exists() else {}
    manifest = load_json(manifest_path) if manifest_path.exists() else {}
    model_from_manifest = (
        manifest.get("model_config", {}).get("model")
        if isinstance(manifest.get("model_config"), dict)
        else None
    )
    model = model_from_manifest or config.get("model") or "<not-recorded>"

    status_counts: Counter[str] = Counter()
    schema_status_counts: Counter[str] = Counter()
    evidence_status_counts: Counter[str] = Counter()
    entity_count = 0
    claim_count = 0
    triple_count = 0
    triple_predicate_count = 0
    empty_triple_count = 0
    empty_triple_predicate_count = 0
    empty_claim_count = 0
    empty_entity_count = 0
    missing_source_response = 0
    request_rows = 0

    if index_path.exists():
        for row in iter_jsonl(index_path):
            request_rows += 1
            entities = row.get("entities") or []
            claims = row.get("claims") or []
            triples = row.get("triples") or []
            entity_count += len(entities)
            claim_count += len(claims)
            triple_count += len(triples)
            empty_entity_count += int(not entities)
            empty_claim_count += int(not claims)
            empty_triple_count += int(not triples)
            for triple in triples:
                predicate = str(triple.get("predicate") or "").strip()
                triple_predicate_count += int(bool(predicate))
                empty_triple_predicate_count += int(not predicate)
            status_counts[str(row.get("extraction_status") or "<missing>")] += 1
            schema_status_counts[str(row.get("schema_status") or "<missing>")] += 1
            evidence_status_counts[str(row.get("evidence_status") or "<missing>")] += 1
            source_response = str(row.get("source_response") or "")
            if source_response and not (root / source_response).exists():
                missing_source_response += 1

    return {
        "config_path": config_path,
        "manifest_path": manifest_path,
        "index_path": index_path,
        "model": model,
        "model_is_alias_only": bool(
            model
            and not re.search(r"(20\d{2}|v\d+|revision|snapshot|date)", str(model), re.I)
        ),
        "prompt_sha256": manifest.get("new_versions", {}).get("prompt_sha256")
        or manifest.get("output_files", {}).get("CONFIG/extraction_prompt_v2.txt"),
        "request_rows": request_rows,
        "status_counts": dict(sorted_counts(dict(status_counts))),
        "schema_status_counts": dict(sorted_counts(dict(schema_status_counts))),
        "evidence_status_counts": dict(sorted_counts(dict(evidence_status_counts))),
        "entity_count": entity_count,
        "claim_count": claim_count,
        "triple_count": triple_count,
        "triple_predicate_count": triple_predicate_count,
        "empty_triple_predicates": empty_triple_predicate_count,
        "empty_entity_requests": empty_entity_count,
        "empty_claim_requests": empty_claim_count,
        "empty_triple_requests": empty_triple_count,
        "missing_source_response": missing_source_response,
        "available": index_path.exists() and config_path.exists(),
    }


def load_fix006_graphs(np: Any) -> dict[str, Any]:
    config_path = FIX6 / "configs" / "relation_index.json"
    relation_config = load_json(config_path)
    relation_index = {
        str(name): int(index)
        for name, index in relation_config["relation_to_index"].items()
    }
    relation_names = {index: name for name, index in relation_index.items()}
    graphs: dict[str, Any] = {}
    merged_node_keys: set[tuple[str, str]] = set()
    merged_node_type_counts: Counter[str] = Counter()

    for dataset in DATASETS:
        node_path = FIX6 / "inputs" / f"node_index_{dataset}.json"
        edge_index_path = FIX6 / "inputs" / f"edge_index_{dataset}.npy"
        edge_type_path = FIX6 / "inputs" / f"edge_type_{dataset}.npy"
        required = (node_path, edge_index_path, edge_type_path)
        if not all(path.exists() for path in required):
            graphs[dataset] = {"available": False, "missing": [str(p) for p in required if not p.exists()]}
            continue

        node_index = load_json(node_path)
        node_ids = [str(value) for value in node_index["node_ids"]]
        node_types = np.asarray(node_index["node_types"], dtype=object)
        edge_index = np.load(edge_index_path).astype(np.int64)
        edge_type = np.load(edge_type_path).astype(np.int64)
        if len(node_ids) != len(node_types):
            raise RuntimeError(f"FIX006_NODE_INDEX_INVALID:{dataset}")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise RuntimeError(f"FIX006_EDGE_INDEX_INVALID:{dataset}")
        if edge_type.shape[0] != edge_index.shape[1]:
            raise RuntimeError(f"FIX006_EDGE_TYPE_INVALID:{dataset}")

        node_type_counts = Counter(str(value) for value in node_types.tolist())
        relation_counts: Counter[str] = Counter()
        endpoint_counts: Counter[tuple[str, str, str]] = Counter()
        membership: dict[str, set[int]] = {
            "Chunk": set(),
            "Entity": set(),
            "Claim": set(),
            "Triple": set(),
            "Query": set(),
        }

        for row, node_type in enumerate(node_types.tolist()):
            node_type = str(node_type)
            if node_type in membership:
                membership[node_type].add(row)
            merged_node_keys.add((node_type, node_ids[row]))

        fact_chunks: dict[str, dict[int, set[int]]] = {
            "Claim": defaultdict(set),
            "Triple": defaultdict(set),
        }

        for edge_position in range(edge_type.shape[0]):
            relation_number = int(edge_type[edge_position])
            relation_name = relation_names.get(relation_number)
            if relation_name is None:
                raise RuntimeError(f"FIX006_UNKNOWN_RELATION:{dataset}:{relation_number}")
            source_row = int(edge_index[0, edge_position])
            target_row = int(edge_index[1, edge_position])
            source_type = str(node_types[source_row])
            target_type = str(node_types[target_row])
            relation_counts[relation_name] += 1
            endpoint_counts[(source_type, relation_name, target_type)] += 1

            if relation_name in CLAIM_TRIPLE_LINK_RELATIONS:
                if source_type in fact_chunks and target_type == "Chunk":
                    fact_chunks[source_type][source_row].add(target_row)
                elif target_type in fact_chunks and source_type == "Chunk":
                    fact_chunks[target_type][target_row].add(source_row)

        graphs[dataset] = {
            "available": True,
            "node_ids": node_ids,
            "node_types": node_types,
            "edge_index": edge_index,
            "edge_type": edge_type,
            "node_type_counts": dict(sorted_counts(dict(node_type_counts))),
            "relation_counts": dict(sorted_counts(dict(relation_counts))),
            "endpoint_counts": endpoint_counts,
            "membership": membership,
            "fact_chunks": fact_chunks,
        }
        merged_node_type_counts.update(node_type_counts)

    merged_relation_names = set(relation_index)
    return {
        "available": all(graph.get("available", False) for graph in graphs.values()),
        "graphs": graphs,
        "relation_index": relation_index,
        "index_to_relation": relation_names,
        "relation_names": merged_relation_names,
        "merged_node_keys": merged_node_keys,
        "merged_node_type_counts": dict(sorted_counts(dict(merged_node_type_counts))),
        "sum_dataset_nodes": sum(
            sum(graph["node_type_counts"].values())
            for graph in graphs.values()
            if graph.get("available", False)
        ),
        "sum_dataset_edges": sum(
            int(sum(graph.get("relation_counts", {}).values()))
            for graph in graphs.values()
            if graph.get("available", False)
        ),
    }


def add_fix23_document_coverage(
    fix6: dict[str, Any],
    fix23_document_rows: dict[str, dict[str, str]],
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for dataset, document_map in fix23_document_rows.items():
        graph = fix6["graphs"].get(dataset, {})
        if not graph.get("available"):
            results[dataset] = {"available": False}
            continue

        mention_chunks: dict[int, set[int]] = defaultdict(set)
        index_to_relation = fix6["index_to_relation"]
        for edge_position in range(graph["edge_type"].shape[0]):
            relation_number = int(graph["edge_type"][edge_position])
            relation_name = index_to_relation.get(relation_number)
            if relation_name not in MENTION_RELATIONS:
                continue
            source_row = int(graph["edge_index"][0, edge_position])
            target_row = int(graph["edge_index"][1, edge_position])
            source_type = str(graph["node_types"][source_row])
            target_type = str(graph["node_types"][target_row])
            if source_type == "Entity" and target_type == "Chunk":
                mention_chunks[source_row].add(target_row)
            elif target_type == "Entity" and source_type == "Chunk":
                mention_chunks[target_row].add(source_row)

        entity_documents: dict[int, set[str]] = defaultdict(set)
        for entity_row, chunk_rows in mention_chunks.items():
            for chunk_row in chunk_rows:
                node_id = graph["node_ids"][chunk_row]
                document_id = document_map.get(node_id)
                if document_id:
                    entity_documents[entity_row].add(document_id)

        results[dataset] = {
            "available": True,
            "entities_with_document": len(entity_documents),
            "cross_document_entities": sum(
                len(documents) > 1 for documents in entity_documents.values()
            ),
            "max_documents_per_entity": max(
                (len(documents) for documents in entity_documents.values()),
                default=0,
            ),
        }
    return results


def summarize_fix6_cross_chunk(fix6: dict[str, Any]) -> dict[str, dict[str, int]]:
    output = {
        "Claim": {"total": 0, "multi_chunk": 0, "max_chunks": 0},
        "Triple": {"total": 0, "multi_chunk": 0, "max_chunks": 0},
    }
    for graph in fix6["graphs"].values():
        if not graph.get("available"):
            continue
        for fact_type, fact_rows in graph["fact_chunks"].items():
            for chunk_rows in fact_rows.values():
                output[fact_type]["total"] += 1
                output[fact_type]["multi_chunk"] += int(len(chunk_rows) > 1)
                output[fact_type]["max_chunks"] = max(
                    output[fact_type]["max_chunks"],
                    len(chunk_rows),
                )
    return output


def load_fix23_documents() -> dict[str, dict[str, str]]:
    output: dict[str, dict[str, str]] = {}
    for dataset in FIX23_DATASETS:
        path = FIX23 / "input" / dataset / "split_member_rows.jsonl"
        if not path.exists():
            continue
        mapping: dict[str, str] = {}
        for row in iter_jsonl(path):
            node_id = str(row.get("opaque_chunk_id") or row.get("chunk_id") or "")
            document_id = str(row.get("source_document_group") or "")
            if node_id and document_id:
                mapping[node_id] = document_id
        output[dataset] = mapping
    return output


def compare_fix006_and_neo4j(
    fix6: dict[str, Any],
    neo_structure: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    neo_dataset_names = {
        name for name in neo_structure["dataset_counts"] if name != "<missing>"
    }

    if neo_dataset_names:
        for dataset in DATASETS:
            graph = fix6["graphs"].get(dataset, {})
            if not graph.get("available"):
                rows.append(
                    comparison_row(
                        "node_identity",
                        dataset,
                        "NOT_AVAILABLE",
                        "",
                        "",
                        "NOT_VERIFIABLE",
                        "FIX006 graph input missing locally.",
                    )
                )
                continue
            if dataset not in neo_dataset_names:
                rows.append(
                    comparison_row(
                        "node_identity",
                        dataset,
                        "NOT_PRESENT",
                        len(fix6["merged_node_keys"]),
                        "",
                        "NOT_VERIFIABLE",
                        "No matching Neo4j dataset_name group.",
                    )
                )
                continue
            rows.extend(compare_nodes_for_scope(dataset, graph, neo_structure, dataset))
            rows.extend(
                compare_endpoints_for_scope(
                    dataset,
                    graph,
                    neo_structure,
                    dataset,
                )
            )
    else:
        fix_keys = fix6["merged_node_keys"]
        neo_keys = neo_structure["global_keys"]
        overlap = len(fix_keys & neo_keys)
        missing = len(fix_keys - neo_keys)
        extra = len(neo_keys - fix_keys)
        status = (
            "SAME_NODE_IDENTITY"
            if missing == 0 and extra == 0 and neo_structure["duplicate_global_keys"] == 0
            else "SAME_REPRESENTATION_WITH_SCOPE_DIFFERENCE"
        )
        rows.append(
            comparison_row(
                "node_identity",
                "MERGED_FIX006_DATASETS",
                len(neo_keys),
                len(fix_keys),
                overlap,
                status,
                (
                    f"missing_from_neo4j={missing}; extra_in_neo4j={extra}; "
                    f"duplicate_semantic_ids_in_neo4j={neo_structure['duplicate_global_keys']}; "
                    "Neo4j has no dataset_name groups, so merged FIX006 node identities were compared."
                ),
            )
        )

    fix_relations = set(fix6["relation_names"])
    neo_relations = set(neo_structure["relation_counts"])
    extra_in_neo = sorted(neo_relations - fix_relations)
    missing_from_neo = sorted(fix_relations - neo_relations)
    for relation in extra_in_neo:
        classification = (
            "EXPECTED_FIX006_EXCLUSION"
            if relation in KNOWN_FILTER_RELATIONS
            else "UNEXPLAINED_RELATION_SCOPE_DIFFERENCE"
        )
        rows.append(
            comparison_row(
                "relation_schema",
                relation,
                neo_structure["relation_counts"].get(relation, 0),
                "",
                "",
                classification,
                "Present in Neo4j but absent from the frozen 14-relation FIX006 input.",
            )
        )
    for relation in missing_from_neo:
        rows.append(
            comparison_row(
                "relation_schema",
                relation,
                "",
                sum(
                    int(graph.get("relation_counts", {}).get(relation, 0))
                    for graph in fix6["graphs"].values()
                    if graph.get("available")
                ),
                "",
                "NOT_FOUND_IN_NEO4J",
                "Present in FIX006 relation schema but absent from live Neo4j.",
            )
        )

    rows.append(
        comparison_row(
            "edge_object_mapping",
            "EXACT_EDGE_SET",
            neo_structure["relation_counts"],
            fix6["sum_dataset_edges"],
            "",
            "NOT_VERIFIABLE",
            (
                "Neo4j relationships expose aggregate type/endpoints but not a content-hash edge ID "
                "for every FIX006 row. Raw edge-count differences cannot establish true edge loss."
            ),
        )
    )
    return rows


def compare_nodes_for_scope(
    scope: str,
    fix_graph: dict[str, Any],
    neo_structure: dict[str, Any],
    neo_dataset: str,
) -> list[dict[str, Any]]:
    fix_keys = {
        (str(node_type), str(node_id))
        for node_type, node_id in zip(
            fix_graph["node_types"].tolist(),
            fix_graph["node_ids"],
        )
    }
    neo_keys = {
        (
            str(row.get("node_type") or "<missing>"),
            canonical_node_id(
                row.get("node_id"),
                row.get("original_node_id"),
                row.get("uid"),
            ),
        )
        for row in neo_structure["node_rows_by_dataset"].get(neo_dataset, [])
        if canonical_node_id(
            row.get("node_id"),
            row.get("original_node_id"),
            row.get("uid"),
        )
    }
    overlap = len(fix_keys & neo_keys)
    missing = len(fix_keys - neo_keys)
    extra = len(neo_keys - fix_keys)
    status = (
        "SAME_NODE_IDENTITY"
        if missing == 0 and extra == 0
        else "SAME_DATA_REPRESENTATION_DIFFERENCE_OR_DIFFERENT_VERSION"
    )
    return [
        comparison_row(
            "node_identity",
            scope,
            len(neo_keys),
            len(fix_keys),
            overlap,
            status,
            f"missing_from_neo4j={missing}; extra_in_neo4j={extra}",
        )
    ]


def compare_endpoints_for_scope(
    scope: str,
    fix_graph: dict[str, Any],
    neo_structure: dict[str, Any],
    neo_dataset: str,
) -> list[dict[str, Any]]:
    fix_endpoints = fix_graph["endpoint_counts"]
    neo_endpoints = neo_structure["endpoint_counts_by_dataset"].get(
        neo_dataset,
        Counter(),
    )
    signatures = set(fix_endpoints) | set(neo_endpoints)
    rows = []
    for signature in sorted(signatures):
        neo_count = int(neo_endpoints.get(signature, 0))
        fix_count = int(fix_endpoints.get(signature, 0))
        status = (
            "MATCH"
            if neo_count == fix_count
            else "DIFFERENT_RELATION_COUNT_OR_SCOPE"
        )
        rows.append(
            comparison_row(
                "relation_endpoint",
                "|".join(signature),
                neo_count,
                fix_count,
                neo_count - fix_count,
                status,
                "Counts are aggregate and do not prove object-level edge equality.",
            )
        )
    return rows


def comparison_row(
    section: str,
    item: str,
    neo4j_value: Any,
    fix006_value: Any,
    delta: Any,
    status: str,
    notes: str,
) -> dict[str, Any]:
    return {
        "section": section,
        "item": item,
        "neo4j_value": compact_value(neo4j_value),
        "fix006_value": compact_value(fix006_value),
        "delta": compact_value(delta),
        "status": status,
        "notes": notes,
    }


def leakage_assessment(
    neo_structure: dict[str, Any],
    neo: dict[str, Any],
    fix6: dict[str, Any],
) -> list[dict[str, Any]]:
    relation_counts = neo_structure["relation_counts"]
    property_counts = {
        str(row["property_key"]): int(row["count"])
        for row in neo["node_property_rows"]
    }
    relationship_property_counts = {
        str(row["property_key"]): int(row["count"])
        for row in neo["relationship_property_rows"]
    }
    fix_relations = set(fix6["relation_names"])
    rows = []

    for name in LEAKAGE_RELATIONS:
        count = int(relation_counts.get(name, 0))
        if count == 0:
            classification = "NOT_PRESENT"
        elif name in fix_relations:
            classification = "MODEL_RELATION"
        else:
            classification = "DATABASE_ONLY_NOT_FIX006_MODEL_RELATION"
        rows.append(
            {
                "marker": name,
                "kind": "relationship",
                "database_count": count,
                "fix006_model_use": "YES" if name in fix_relations else "NO",
                "classification": classification,
            }
        )

    for name in LEAKAGE_PROPERTIES:
        node_count = int(property_counts.get(name, 0))
        rel_count = int(relationship_property_counts.get(name, 0))
        if node_count == 0 and rel_count == 0:
            classification = "NOT_PRESENT"
        elif name in {
            "is_poisoned",
            "label",
            "chunk_label",
            "claim_label",
            "poison_type",
            "poison_label",
            "target_false_answer",
        }:
            classification = "DATABASE_ONLY_OR_OFFLINE_SUPERVISION_NOT_GRAPH_FEATURE"
        else:
            classification = "DATABASE_ONLY_NOT_VERIFIED_AS_MODEL_FEATURE"
        rows.append(
            {
                "marker": name,
                "kind": "property",
                "database_count": node_count + rel_count,
                "fix006_model_use": "NO (fixed text embeddings and the 14 graph relations only)",
                "classification": classification,
            }
        )
    return rows


def consistency_decision(
    fix6: dict[str, Any],
    neo_structure: dict[str, Any],
    comparison_rows: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    issues: list[str] = []
    if not fix6.get("available", False):
        return (
            "NOT_VERIFIABLE",
            ["Frozen FIX006 graph inputs are unavailable or incomplete locally."],
        )
    if neo_structure["stable_identity_rows"] == 0:
        return (
            "NOT_VERIFIABLE",
            ["Neo4j has no usable uid/node_id/original_node_id mapping."],
        )

    node_rows = [
        row for row in comparison_rows if row["section"] == "node_identity"
    ]
    exact_node_rows = [
        row for row in node_rows if row["status"] == "SAME_NODE_IDENTITY"
    ]
    same_rep_rows = [
        row
        for row in node_rows
        if row["status"] == "SAME_REPRESENTATION_WITH_SCOPE_DIFFERENCE"
    ]

    neo_relations = set(neo_structure["relation_counts"])
    fix_relations = set(fix6["relation_names"])
    expected_extra = neo_relations - fix_relations
    unexplained_extra = expected_extra - KNOWN_FILTER_RELATIONS
    missing_fix_relations = fix_relations - neo_relations

    if missing_fix_relations:
        issues.append(
            "FIX006 relation types absent from Neo4j: "
            + ", ".join(sorted(missing_fix_relations))
        )
    if unexplained_extra:
        issues.append(
            "Unexplained Neo4j relation types absent from FIX006: "
            + ", ".join(sorted(unexplained_extra))
        )
    if expected_extra:
        issues.append(
            "Neo4j contains relations filtered from FIX006: "
            + ", ".join(sorted(expected_extra))
        )
    if neo_structure["duplicate_global_keys"]:
        issues.append(
            f"Neo4j has {neo_structure['duplicate_global_keys']} duplicate semantic node keys."
        )

    if exact_node_rows and not issues:
        decision = "CONSISTENT_SAME_DATA_REPRESENTATION"
    elif exact_node_rows or same_rep_rows:
        decision = "SAME_DATA_REPRESENTATION_WITH_SCOPE_OR_VERSION_DIFFERENCES"
    else:
        decision = "DIFFERENT_GRAPH_VERSION_OR_NON_COMPARABLE_SCOPE"
    return decision, issues


def effective_rgcn_source() -> tuple[str, bool]:
    fix18_source = FIX18 / "inductive_training.py"
    fix23_source = FIX23 / "run_controlled_experiment.py"
    if not fix18_source.exists() or not fix23_source.exists():
        return "RGCN_SOURCE_TRACE_INCOMPLETE", False
    fix18_text = fix18_source.read_text(encoding="utf-8", errors="replace")
    fix23_text = fix23_source.read_text(encoding="utf-8", errors="replace")
    direct_neo4j = (
        "from neo4j" in fix18_text.lower()
        or "import neo4j" in fix18_text.lower()
        or "bolt://" in fix18_text.lower()
        or "from neo4j" in fix23_text.lower()
        or "import neo4j" in fix23_text.lower()
        or "bolt://" in fix23_text.lower()
    )
    source = (
        "FIX023 -> FIX018.base_graph() -> FIX006 node_index/edge_index/edge_type NPY+JSON; "
        "no direct Neo4j query"
    )
    return source, not direct_neo4j


def write_markdown_report(
    path: Path,
    neo: dict[str, Any],
    neo_structure: dict[str, Any],
    fix3: dict[str, Any],
    fix6: dict[str, Any],
    fix23_documents: dict[str, Any],
    comparison_rows: list[dict[str, Any]],
    leakage_rows: list[dict[str, Any]],
    consistency: str,
    issues: list[str],
    rgcn_source: str,
    rgcn_source_no_direct_neo4j: bool,
) -> None:
    totals = neo["totals"]
    node_count = int(totals.get("node_count") or 0)
    relationship_count = int(totals.get("relationship_count") or 0)
    labels = {
        str(row["label"]): int(row["count"]) for row in neo["labels"]
    }
    isolated = {
        str(row["node_type"]): int(row["count"]) for row in neo["isolated_rows"]
    }
    schema = neo["schema_counts"]
    db_info = neo["db_info"]
    fix6_cross_chunk = summarize_fix6_cross_chunk(fix6)

    cross_chunk_lines = []
    for fact_type in ("Claim", "Triple"):
        cross_chunk_lines.append(
            f"| {fact_type} | "
            f"{neo_structure['cross_chunk_totals'].get(fact_type, 0):,} | "
            f"{neo_structure['cross_chunk_multi'].get(fact_type, 0):,} | "
            f"{neo_structure['cross_chunk_max'].get(fact_type, 0):,} | "
            f"{fix6_cross_chunk[fact_type]['total']:,} | "
            f"{fix6_cross_chunk[fact_type]['multi_chunk']:,} | "
            f"{fix6_cross_chunk[fact_type]['max_chunks']:,} |"
        )

    fix23_lines = []
    for dataset in FIX23_DATASETS:
        result = fix23_documents.get(dataset, {})
        if not result.get("available"):
            fix23_lines.append(f"| {dataset} | N/A | N/A | N/A |")
        else:
            fix23_lines.append(
                f"| {dataset} | {result['entities_with_document']:,} | "
                f"{result['cross_document_entities']:,} | "
                f"{result['max_documents_per_entity']:,} |"
            )

    issue_lines = "\n".join(f"- {issue}" for issue in issues) or "- None proven."
    comparison_highlights = [
        row
        for row in comparison_rows
        if row["section"] in {"node_identity", "relation_schema"}
    ][:40]
    comparison_table = "\n".join(
        f"| {row['section']} | {row['item']} | {row['status']} | "
        f"{row['neo4j_value'][:80]} | {row['fix006_value'][:80]} |"
        for row in comparison_highlights
    )
    if not comparison_table:
        comparison_table = "| NONE | NONE | NOT_AVAILABLE | | |"

    leakage_table = "\n".join(
        f"| {row['marker']} | {row['kind']} | {row['database_count']:,} | "
        f"{row['fix006_model_use']} | {row['classification']} |"
        for row in leakage_rows
    )

    document_coverage = neo["document_coverage"]
    recommended_next_step = (
        "Review relation-schema and endpoint differences first; only after resolving whether "
        "Neo4j and FIX006 are the same scope/version should a targeted graph-quality experiment be designed."
    )
    if consistency == "NOT_VERIFIABLE":
        recommended_next_step = (
            "Add or expose stable uid/node_id mapping in Neo4j before making any object-level "
            "comparison or graph-contribution claim."
        )

    text = f"""# NEO4J GRAPH DIAGNOSIS

## Scope and safety

- Connection: `bolt://127.0.0.1:7687`, user `neo4j`, database `neo4j`.
- All database operations used `session.execute_read(...)`.
- `NEO4J_WRITES = 0`, `MODEL_TRAINING = 0`, `LLM_API_CALLS = 0`, `GRAPH_REBUILD = 0`.
- This report compares the live database with frozen FIX003/FIX006/FIX023 artifacts.
- A raw count difference is not treated as proof of an import error.

## Database identity

| Field | Value |
|---|---|
| Database name | {db_info.get("name")} |
| Database id | {db_info.get("id")} |
| Creation date | {db_info.get("creationDate")} |
| Node count | {node_count:,} |
| Relationship count | {relationship_count:,} |
| Expected node count | {EXPECTED_NODES:,} |
| Expected relationship count | {EXPECTED_RELATIONSHIPS:,} |
| Node delta | {node_count - EXPECTED_NODES:+,} |
| Relationship delta | {relationship_count - EXPECTED_RELATIONSHIPS:+,} |

## Labels and heterogeneous-node representation

| Item | Value |
|---|---|
| Node labels | `{json.dumps(labels, ensure_ascii=False)}` |
| Nodes with `KGNode` label | {int(schema.get("kgnode_nodes") or 0):,} |
| Missing `node_type` | {int(schema.get("missing_node_type") or 0):,} |
| Missing `uid` | {int(schema.get("missing_uid") or 0):,} |
| Missing `node_id` | {int(schema.get("missing_node_id") or 0):,} |
| Missing `dataset_name` | {int(schema.get("missing_dataset_name") or 0):,} |
| Usable semantic IDs observed | {neo_structure["stable_identity_rows"]:,} |

Unified `KGNode` construction is confirmed only when the label count equals the total node
count and `node_type` is populated. Heterogeneity is an attribute representation, not one label
per node type.

## Node types

| Node type | Count |
|---|---:|
{"".join(f"| {name} | {count:,} |" + chr(10) for name, count in neo_structure["node_type_counts"].items())}

## Datasets

| `dataset_name` | Count |
|---|---:|
{"".join(f"| {name} | {count:,} |" + chr(10) for name, count in neo_structure["dataset_counts"].items())}

## Relationship types and direction

- Forward relationships: **{neo_structure["forward_count"]:,}**
- `REV_` relationships: **{neo_structure["reverse_count"]:,}**

| Relationship type | Count |
|---|---:|
{"".join(f"| {name} | {count:,} |" + chr(10) for name, count in neo_structure["relation_counts"].items())}

The full endpoint table is in `NEO4J_RGCN_COMPARISON.csv`. Relation names are reported as
schema evidence only; support/conflict semantics are not inferred from their names.

## Fact connectivity

| Fact type | Neo4j fact nodes attached to Chunks | Neo4j attached to multiple Chunks | Neo4j max Chunks | FIX006 sum attached to Chunks | FIX006 sum attached to multiple Chunks | FIX006 max Chunks |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(cross_chunk_lines)}

| Document coverage | Count |
|---|---:|
| Chunks | {int(document_coverage.get("chunks") or 0):,} |
| Chunks with `doc_id` | {int(document_coverage.get("chunks_with_doc_id") or 0):,} |
| Chunks with `provider_id` | {int(document_coverage.get("chunks_with_provider_id") or 0):,} |
| Distinct document IDs | {int(document_coverage.get("distinct_doc_ids") or 0):,} |
| Distinct provider IDs | {int(document_coverage.get("distinct_provider_ids") or 0):,} |
| Entities attached to a document | {neo_structure["entities_with_document"]:,} |
| Cross-document entities | {neo_structure["cross_document_entities"]:,} |

## Disconnected nodes

| Node type | Count |
|---|---:|
{"".join(f"| {name} | {count:,} |" + chr(10) for name, count in sorted_counts(isolated).items())}

## Extraction source

| Field | Value |
|---|---|
| Frozen extraction source | FIX003 DeepSeek cache/index |
| Extraction model alias | `{fix3["model"]}` |
| Immutable model revision recorded | {"YES" if not fix3["model_is_alias_only"] else "NO"} |
| Prompt SHA256 | `{fix3.get("prompt_sha256") or "<missing>"}` |
| Indexed unique passages/requests | {fix3["request_rows"]:,} |
| Entities | {fix3["entity_count"]:,} |
| Claims | {fix3["claim_count"]:,} |
| Triples | {fix3["triple_count"]:,} |
| Triples with a non-empty predicate | {fix3["triple_predicate_count"]:,} |
| Triples with an empty predicate | {fix3["empty_triple_predicates"]:,} |
| Requests with empty entities | {fix3["empty_entity_requests"]:,} |
| Requests with empty claims | {fix3["empty_claim_requests"]:,} |
| Requests with empty triples | {fix3["empty_triple_requests"]:,} |
| Missing frozen response files | {fix3["missing_source_response"]:,} |

The model record `deepseek-flash` is an alias, not an immutable vendor
revision. Exact future extraction reproducibility is therefore not established.
Predicate text is retained in the extraction payload. In FIX006, the graph relation
schema records structural roles such as `SUBJECT` and `OBJECT`; a triple predicate
must not be described as a separate graph relation unless it is explicitly present
in the frozen relation schema.

## R-GCN graph source

`{rgcn_source}`

- Direct Neo4j access in FIX018/FIX023 graph-loading code:
  **{"NO" if rgcn_source_no_direct_neo4j else "YES OR UNRESOLVED"}**
- FIX023 uses the frozen FIX006 arrays through FIX018 `base_graph()`.
- FIX006 node types are limited to `Query`, `Chunk`, `Entity`, `Claim`, and `Triple`.
- The frozen R-GCN relation schema has **{len(fix6["relation_names"])}** relation types.

## FIX006 and FIX023 local comparison

| Dataset | FIX006 nodes | FIX006 edges |
|---|---:|---:|
{"".join(f"| {name} | {sum(graph.get("node_type_counts", {}).values()):,} | {sum(graph.get("relation_counts", {}).values()):,} |" + chr(10) for name, graph in fix6["graphs"].items() if graph.get("available"))}
| Merged FIX006 semantic node keys | {len(fix6["merged_node_keys"]):,} | |
| Sum across dataset-specific FIX006 graphs | {fix6["sum_dataset_nodes"]:,} | {fix6["sum_dataset_edges"]:,} |

The sum across datasets can legitimately exceed a de-duplicated live Neo4j graph. Raw totals are
reported as version/scope evidence, not as a graph-construction verdict.

### FIX023 document-group coverage for cross-document entities

| Dataset | Entities with document | Cross-document entities | Max documents |
|---|---:|---:|---:|
{chr(10).join(fix23_lines)}

### Comparison highlights

| Section | Item | Status | Neo4j | FIX006 |
|---|---|---|---|---|
{comparison_table}

## Leakage-marker audit

| Marker | Kind | Database count | FIX006 model use | Classification |
|---|---|---:|---|---|
{leakage_table}

Presence in Neo4j is not treated as model leakage. FIX006 does not consume Document/Provider
nodes or qrels/audit relations; supervised Chunk labels are stored separately from input features.

## Consistency decision

**NEO4J_RGCN_CONSISTENCY = {consistency}**

## Confirmed graph issues

{issue_lines}

## Limitations

- Exact edge-object equality is **NOT_VERIFIABLE** without a shared edge identifier or content hash.
- Relation endpoint aggregates may differ because of graph version, dataset scope, or import scope.
- Node IDs are compared only after conservative prefix normalization; no fuzzy semantic matching is used.
- No claim about factual support/conflict is made from the relation names alone.
- Neo4j code cannot establish historical extraction model revision beyond the frozen local record.

## Reviewer relevance

The diagnosis separates three issues that should not be conflated: extraction completeness,
Neo4j-to-Python graph conversion differences, and R-GCN's actual use of graph relations. A count
difference alone cannot answer Reviewer 1/3/5. The decisive question is whether any additional
Neo4j relation has verifiable, deployment-time semantic value that is absent from FIX006.

## Recommended next step

{recommended_next_step}
"""
    path.write_text(text, encoding="utf-8", newline="\n")


def write_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "section",
                "item",
                "neo4j_value",
                "fix006_value",
                "delta",
                "status",
                "notes",
            ),
        )
        writer.writeheader()
        writer.writerows(rows)


def append_structural_comparison_rows(
    rows: list[dict[str, Any]],
    neo: dict[str, Any],
    neo_structure: dict[str, Any],
    fix6: dict[str, Any],
    fix23_documents: dict[str, Any],
) -> None:
    rows.append(
        comparison_row(
            "database_total",
            "nodes",
            int(neo["totals"].get("node_count") or 0),
            "",
            "",
            "OBSERVED",
            f"reference={EXPECTED_NODES}",
        )
    )
    rows.append(
        comparison_row(
            "database_total",
            "relationships",
            int(neo["totals"].get("relationship_count") or 0),
            "",
            "",
            "OBSERVED",
            f"reference={EXPECTED_RELATIONSHIPS}",
        )
    )

    for dataset, graph in fix6["graphs"].items():
        if not graph.get("available"):
            continue
        rows.append(
            comparison_row(
                "fix006_dataset",
                f"{dataset}|nodes",
                "",
                sum(graph["node_type_counts"].values()),
                "",
                "OBSERVED_LOCAL",
                "Dataset-specific frozen FIX006 graph.",
            )
        )
        rows.append(
            comparison_row(
                "fix006_dataset",
                f"{dataset}|relationships",
                "",
                sum(graph["relation_counts"].values()),
                "",
                "OBSERVED_LOCAL",
                "Dataset-specific frozen FIX006 graph.",
            )
        )

    for node_type in NODE_TYPES:
        neo_count = int(neo_structure["node_type_counts"].get(node_type, 0))
        fix_count = sum(
            int(graph.get("node_type_counts", {}).get(node_type, 0))
            for graph in fix6["graphs"].values()
            if graph.get("available")
        )
        rows.append(
            comparison_row(
                "node_type",
                node_type,
                neo_count,
                fix_count,
                neo_count - fix_count,
                "COUNT_ONLY_NOT_OBJECT_IDENTITY",
                "FIX006 count is summed across dataset-specific graphs; not a deduplicated comparison.",
            )
        )

    for signature, neo_count in sorted(neo_structure["endpoint_counts"].items()):
        source_type, relation_type, target_type = signature
        rows.append(
            comparison_row(
                "neo4j_relation_endpoint",
                f"{source_type}|{relation_type}|{target_type}",
                int(neo_count),
                "",
                "",
                "OBSERVED",
                "Actual Neo4j source node_type / relationship type / target node_type aggregate.",
            )
        )

    for relation_type in sorted(
        set(neo_structure["relation_counts"]) | set(fix6["relation_names"])
    ):
        neo_count = int(neo_structure["relation_counts"].get(relation_type, 0))
        fix_count = sum(
            int(graph.get("relation_counts", {}).get(relation_type, 0))
            for graph in fix6["graphs"].values()
            if graph.get("available")
        )
        rows.append(
            comparison_row(
                "relation_type",
                relation_type,
                neo_count,
                fix_count,
                neo_count - fix_count,
                "COUNT_ONLY_NOT_OBJECT_IDENTITY",
                "FIX006 count is summed across dataset-specific graphs.",
            )
        )

    fix6_cross_chunk = summarize_fix6_cross_chunk(fix6)
    for fact_type in ("Claim", "Triple"):
        neo_total = int(neo_structure["cross_chunk_totals"].get(fact_type, 0))
        fix_total = fix6_cross_chunk[fact_type]["total"]
        rows.append(
            comparison_row(
                "cross_chunk_fact",
                f"{fact_type}|attached",
                neo_total,
                fix_total,
                neo_total - fix_total,
                "COUNT_ONLY",
                "FIX006 value is summed across dataset-specific graphs.",
            )
        )
        neo_multi = int(neo_structure["cross_chunk_multi"].get(fact_type, 0))
        fix_multi = fix6_cross_chunk[fact_type]["multi_chunk"]
        rows.append(
            comparison_row(
                "cross_chunk_fact",
                f"{fact_type}|multi_chunk",
                neo_multi,
                fix_multi,
                neo_multi - fix_multi,
                "COUNT_ONLY",
                "FIX006 value is summed across dataset-specific graphs.",
            )
        )

    for dataset, values in fix23_documents.items():
        neo_values = neo_structure["cross_document_by_dataset"].get(dataset)
        if not values.get("available"):
            continue
        fix_cross_document = int(values["cross_document_entities"])
        neo_cross_document = (
            int(neo_values["cross_document_entities"]) if neo_values else None
        )
        rows.append(
            comparison_row(
                "cross_document_entity",
                f"{dataset}|cross_document_entities",
                neo_cross_document if neo_cross_document is not None else "",
                fix_cross_document,
                (
                    neo_cross_document - fix_cross_document
                    if neo_cross_document is not None
                    else ""
                ),
                "COMPARABLE_BY_DATASET" if neo_values else "NOT_VERIFIABLE",
                (
                    "Requires matching Neo4j dataset_name groups and chunk doc_id coverage."
                    if neo_values
                    else "No matching Neo4j dataset_name/doc_id group."
                ),
            )
        )

    rows.append(
        comparison_row(
            "entity_normalization",
            "ENTITY_IDENTITY",
            neo_structure["node_type_counts"].get("Entity", 0),
            sum(
                graph["node_type_counts"].get("Entity", 0)
                for graph in fix6["graphs"].values()
                if graph.get("available")
            ),
            "",
            "NOT_VERIFIABLE_BEYOND_STABLE_IDS",
            (
                "No fuzzy matching is used. Entity merge quality cannot be inferred from counts; "
                "only exact/prefix-normalized IDs can be compared."
            ),
        )
    )

    for row in neo["node_property_rows"]:
        rows.append(
            comparison_row(
                "node_property",
                str(row["property_key"]),
                int(row["count"]),
                "",
                "",
                "OBSERVED_DATABASE_PROPERTY",
                "Presence alone does not prove use in the model.",
            )
        )
    for row in neo["relationship_property_rows"]:
        rows.append(
            comparison_row(
                "relationship_property",
                str(row["property_key"]),
                int(row["count"]),
                "",
                "",
                "OBSERVED_DATABASE_PROPERTY",
                "Presence alone does not prove use in the model.",
            )
        )


def prepare_output_paths(output_dir: Path, overwrite: bool) -> tuple[Path, Path]:
    if output_dir == HISTORICAL_DIAGNOSIS_DIR.resolve():
        raise OutputConflict(
            "Refusing to write into the historical GRAR_NEO4J_DIAGNOSIS directory."
        )
    markdown = output_dir / "NEO4J_GRAPH_DIAGNOSIS.md"
    comparison = output_dir / "NEO4J_RGCN_COMPARISON.csv"
    if not overwrite and (markdown.exists() or comparison.exists()):
        existing = [str(path) for path in (markdown, comparison) if path.exists()]
        raise OutputConflict(
            "Output already exists; refusing to overwrite: " + ", ".join(existing)
        )
    return markdown, comparison


def sanitized_error_category(exc: BaseException) -> str:
    name = type(exc).__name__
    normalized = name.lower()
    if isinstance(exc, ImportError):
        return "DRIVER_NOT_INSTALLED"
    if "auth" in normalized:
        return "AUTHENTICATION_FAILED"
    if "unavailable" in normalized or "connection" in normalized:
        return "CONNECTION_FAILED"
    if "syntax" in normalized:
        return "READ_ONLY_QUERY_SYNTAX_ERROR"
    if "cypher" in normalized or "neo4j" in normalized:
        return f"NEO4J_READ_ONLY_QUERY_ERROR ({name})"
    if "database_identity" in str(exc).lower():
        return "DATABASE_IDENTITY_MISMATCH"
    if "output" in normalized or isinstance(exc, OutputConflict):
        return "OUTPUT_CONFLICT"
    return f"SAFE_FAILURE ({name})"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a write-free Neo4j diagnosis for the frozen GRAR graph."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="New directory for the two diagnostic outputs.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing only the two files in the selected output directory.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    try:
        markdown_path, comparison_path = prepare_output_paths(
            output_dir,
            args.overwrite,
        )
    except OutputConflict as exc:
        print("NEO4J_CONNECTED = False")
        print("ERROR_CATEGORY = OUTPUT_CONFLICT")
        print(f"DETAIL = {exc}")
        return 2

    password = getpass("Neo4j password (hidden, process-local only): ")
    if password == "":
        print("NEO4J_CONNECTED = False")
        print("ERROR_CATEGORY = EMPTY_PASSWORD")
        return 2

    driver = None
    connected = False
    try:
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(URI, auth=(USER, password))
        password = None
        with driver.session(database=DATABASE) as session:
            neo = collect_neo4j_data(session)
            connected = True

        neo_structure = aggregate_neo4j_structure(neo)
        fix3 = inspect_fix003_cache(ROOT)
        try:
            import numpy as np

            fix6 = load_fix006_graphs(np)
            fix23_document_map = load_fix23_documents()
            fix23_documents = add_fix23_document_coverage(
                fix6,
                fix23_document_map,
            )
            comparison_rows = compare_fix006_and_neo4j(fix6, neo_structure)
        except ImportError:
            fix6 = {
                "available": False,
                "graphs": {dataset: {"available": False} for dataset in DATASETS},
                "relation_names": set(),
                "relation_index": {},
                "merged_node_keys": set(),
                "sum_dataset_nodes": 0,
                "sum_dataset_edges": 0,
            }
            fix23_documents = {}
            comparison_rows = [
                comparison_row(
                    "local_artifacts",
                    "FIX006",
                    "NOT_LOADED",
                    "NOT_LOADED",
                    "",
                    "NOT_VERIFIABLE",
                    "NumPy is unavailable in the executing environment.",
                )
            ]

        append_structural_comparison_rows(
            comparison_rows,
            neo,
            neo_structure,
            fix6,
            fix23_documents,
        )
        leakage_rows = leakage_assessment(neo_structure, neo, fix6)
        consistency, issues = consistency_decision(
            fix6,
            neo_structure,
            comparison_rows,
        )
        rgcn_source, rgcn_source_no_direct_neo4j = effective_rgcn_source()

        output_dir.mkdir(parents=True, exist_ok=True)
        comparison_path_tmp = comparison_path.with_suffix(
            comparison_path.suffix + ".tmp"
        )
        markdown_path_tmp = markdown_path.with_suffix(markdown_path.suffix + ".tmp")
        try:
            write_comparison_csv(comparison_path_tmp, comparison_rows)
            write_markdown_report(
                markdown_path_tmp,
                neo,
                neo_structure,
                fix3,
                fix6,
                fix23_documents,
                comparison_rows,
                leakage_rows,
                consistency,
                issues,
                rgcn_source,
                rgcn_source_no_direct_neo4j,
            )
            comparison_path_tmp.replace(comparison_path)
            markdown_path_tmp.replace(markdown_path)
        finally:
            for temporary in (comparison_path_tmp, markdown_path_tmp):
                if temporary.exists():
                    temporary.unlink()

        cross_chunk = json.dumps(
            {
                node_type: {
                    "total": neo_structure["cross_chunk_totals"].get(node_type, 0),
                    "multi_chunk": neo_structure["cross_chunk_multi"].get(node_type, 0),
                    "max_chunks": neo_structure["cross_chunk_max"].get(node_type, 0),
                }
                for node_type in ("Claim", "Triple")
            },
            ensure_ascii=False,
            sort_keys=True,
        )

        print("NEO4J_CONNECTED = True")
        print(f"DATABASE_NAME = {neo['db_info'].get('name')}")
        print(f"NODE_COUNT = {int(neo['totals'].get('node_count') or 0)}")
        print(f"EDGE_COUNT = {int(neo['totals'].get('relationship_count') or 0)}")
        print(f"NODE_TYPE_DISTRIBUTION = {count_json(neo_structure['node_type_counts'])}")
        print(f"RELATION_TYPE_DISTRIBUTION = {count_json(neo_structure['relation_counts'])}")
        print(f"CROSS_CHUNK_FACT_RELATIONS = {cross_chunk}")
        print(
            "EXTRACTION_SOURCE = "
            f"FIX003 frozen DeepSeek cache; model alias={fix3['model']}; "
            f"immutable_revision={'YES' if not fix3['model_is_alias_only'] else 'NO'}"
        )
        print(f"RGCN_GRAPH_SOURCE = {rgcn_source}")
        print(f"NEO4J_RGCN_CONSISTENCY = {consistency}")
        print(
            "CONFIRMED_GRAPH_ISSUES = "
            + (" | ".join(issues) if issues else "NONE_PROVEN")
        )
        print(
            "RECOMMENDED_NEXT_STEP = Decode relation-schema and endpoint differences; "
            "do not attribute model behavior to graph structure until version/scope is resolved."
        )
        print(f"REPORT_MARKDOWN = {markdown_path}")
        print(f"REPORT_CSV = {comparison_path}")
        return 0
    except Exception as exc:
        category = sanitized_error_category(exc)
        print(f"NEO4J_CONNECTED = {connected}")
        print(f"ERROR_CATEGORY = {category}")
        print("STATUS = SAFE_STOP")
        return 1
    finally:
        password = None
        if driver is not None:
            driver.close()


if __name__ == "__main__":
    raise SystemExit(main())
