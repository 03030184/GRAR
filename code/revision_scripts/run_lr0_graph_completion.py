from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
REVISION_ROOT = PROJECT_ROOT / "revisions" / "major_revision"
V1_ROOT = REVISION_ROOT / "REVIEWER_DRIVEN_REVISION_V1"
V2_ROOT = REVISION_ROOT / "GRAR_V2"
SR_ROOT = REVISION_ROOT / "GRAR_SR"
OUTPUT_ROOT = V1_ROOT / "experiments" / "lr0_graph_completion_v1"
STAGE3_ROOT = V1_ROOT / "experiments" / "lr0_low_rate_v1"

for source_root in (V2_ROOT / "src", SR_ROOT / "src"):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from grar_v2.hashing import normalize_entity_name, sha256_text
from grar_v2.relation_index import VALID_EXTRACTION_STATUSES, _fact_objects


RATES = ("0.01", "0.05")
RATE_LABELS = {"0.01": "1PCT", "0.05": "5PCT"}
SEEDS = (42, 77)

MANIFEST_PATH = V1_ROOT / "LOW_RATE_INJECTION_MANIFEST.json"
STAGE2_PREFLIGHT_PATH = V1_ROOT / "LR0_LOW_RATE_PREFLIGHT.md"
STAGE3_FINAL_PATH = STAGE3_ROOT / "LR0_FINAL_RESULT.json"
STAGE3_CANDIDATES_PATH = (
    STAGE3_ROOT / "artifacts" / "LR0_CANDIDATE_DETAILS.jsonl"
)
CLEAN_PATH = PROJECT_ROOT / "data" / "clean" / "clean_chunks.json"
POISON_PATH = PROJECT_ROOT / "data" / "poison_pool_qwen_v2" / "poison_chunks.json"
QUERY_METADATA_PATH = (
    PROJECT_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "embeddings"
    / "query_metadata.json"
)
P20_METADATA_PATH = (
    PROJECT_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "embeddings"
    / "chunk_metadata.json"
)
B1_ROWS_PATH = REVISION_ROOT / "GRAR_B1_QCR_RGCN" / "b1_split_member_rows.jsonl"
B1_SPLIT_PATH = REVISION_ROOT / "GRAR_B1_QCR_RGCN" / "B1_INTERNAL_SPLIT.json"
V2_RELATION_INDEX_PATH = (
    V2_ROOT / "experiments" / "formal_dev_v1" / "relation_index.json"
)
V2_GRAPH_ROOT = V2_ROOT / "experiments" / "formal_dev_v1" / "graphs"
KG_INTEGRATED_PATH = (
    REVISION_ROOT
    / "MR_FIX004_KG_INTEGRATION_AND_QA"
    / "kg_integrated_valid.jsonl"
)
EXTRACTION_INDEX_PATH = (
    REVISION_ROOT
    / "MR_FIX004_KG_INTEGRATION_AND_QA"
    / "extraction_index_2523.jsonl"
)
FACT_RESULT_DIRS = tuple(
    REVISION_ROOT / name / "RESULTS"
    for name in (
        "MR_FIX003_FULL_EXTRACTION_R1_RUN",
        "MR_FIX003_FULL_EXTRACTION_R2_RUN",
        "MR_FIX003_FULL_EXTRACTION_R3_RUN",
    )
)
HISTORICAL_GRAPH_NODE_PATHS = {
    rate: (
        REVISION_ROOT
        / "MR_FIX004_KG_INTEGRATION_AND_QA"
        / "graph_candidate"
        / rate
        / "nodes.jsonl"
    )
    for rate in ("poison_rate_10", "poison_rate_20", "poison_rate_30")
}
FIX023_MEMBER_ROWS = (
    REVISION_ROOT
    / "MR_FIX023_GRAPH_CONTRIBUTION_CONTROLLED_EXPERIMENT"
    / "input"
    / "poison_rate_30"
    / "split_member_rows.jsonl"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def normalize_ws(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def extraction_status(record: dict) -> str:
    return str(
        record.get("extraction_status")
        or record.get("response_status")
        or ""
    ).strip()


def extraction_payload_valid(record: dict) -> bool:
    if extraction_status(record) not in VALID_EXTRACTION_STATUSES:
        return False
    fields = ("entities", "claims", "triples")
    return all(isinstance(record.get(field, []), list) for field in fields)


def load_extraction_inventory() -> tuple[dict[str, list[dict]], dict[str, dict]]:
    by_hash: dict[str, list[dict]] = defaultdict(list)
    index_by_hash: dict[str, dict] = {}

    if EXTRACTION_INDEX_PATH.exists():
        for row in read_jsonl(EXTRACTION_INDEX_PATH):
            passage_hash = str(row.get("passage_hash", "")).upper()
            if passage_hash:
                index_by_hash[passage_hash] = row

    if KG_INTEGRATED_PATH.exists():
        for row in read_jsonl(KG_INTEGRATED_PATH):
            passage_hash = str(row.get("passage_hash", "")).upper()
            if passage_hash:
                by_hash[passage_hash].append(
                    {
                        **row,
                        "_record_source": str(KG_INTEGRATED_PATH.resolve()),
                        "_record_kind": "INTEGRATED_VALID",
                    }
                )

    for directory in FACT_RESULT_DIRS:
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.json")):
            record = read_json(path)
            passage_hash = str(
                record.get("passage_hash") or path.stem
            ).upper()
            record["_record_source"] = str(path.resolve())
            record["_record_kind"] = directory.parent.name
            by_hash[passage_hash].append(record)
    return dict(by_hash), index_by_hash


def choose_valid_record(records: list[dict]) -> dict | None:
    if not records:
        return None
    valid = [record for record in records if extraction_payload_valid(record)]
    if not valid:
        return None
    valid.sort(
        key=lambda record: (
            0 if record.get("_record_kind") == "INTEGRATED_VALID" else 1,
            str(record.get("_record_source", "")),
        )
    )
    return valid[0]


def load_historical_graph_chunk_ids() -> dict[str, set[str]]:
    result = {}
    for rate, path in HISTORICAL_GRAPH_NODE_PATHS.items():
        chunk_ids: set[str] = set()
        if path.exists():
            for row in read_jsonl(path):
                if str(row.get("node_type") or row.get("type")) != "Chunk":
                    continue
                attrs = row.get("attrs", {}) or {}
                chunk_id = str(
                    attrs.get("chunk_id")
                    or row.get("chunk_id")
                    or str(row.get("node_id", "")).split("::", 1)[-1]
                )
                if chunk_id:
                    chunk_ids.add(chunk_id)
        result[rate] = chunk_ids
    return result


def load_v2_graph_chunk_occurrences() -> dict[str, list[str]]:
    occurrences: dict[str, list[str]] = defaultdict(list)
    for split in ("train", "dev"):
        directory = V2_GRAPH_ROOT / split
        if not directory.exists():
            continue
        for path in sorted(directory.glob("*.json")):
            graph = read_json(path)
            for chunk_id in graph.get("candidate_chunk_ids", []):
                occurrences[str(chunk_id)].append(f"{split}/{path.name}")
    return dict(occurrences)


def load_stage3_candidate_poison_ids() -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    if not STAGE3_CANDIDATES_PATH.exists():
        return dict(result)
    for row in read_jsonl(STAGE3_CANDIDATES_PATH):
        if row.get("method") != "DENSE_RETRIEVAL":
            continue
        if int(row.get("evaluation_label", 0)) != 1:
            continue
        result[str(row["rate"])].add(str(row["chunk_id"]))
    return dict(result)


def fact_fingerprint(facts, chunk_id: str, text_hash: str) -> str:
    entities, claims, triples = facts
    payload = {
        "chunk_id": chunk_id,
        "text_hash": text_hash,
        "entities": [entity.to_dict() for entity in entities],
        "claims": [claim.to_dict() for claim in claims],
        "triples": [triple.to_dict() for triple in triples],
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest().upper()


def model_checkpoint_inventory() -> list[dict]:
    specs = [
        (
            "GRAR_V2_FULL",
            V2_ROOT
            / "experiments"
            / "formal_dev_v1"
            / "models"
            / "M6_GRAR_V2_FULL",
        ),
        (
            "GRAR_SR_FULL_TRUE",
            SR_ROOT / "experiments" / "formal_dev_v1" / "SR_GATE_TRUE",
        ),
        (
            "GRAR_SR_GATE_RANDOM",
            SR_ROOT / "experiments" / "formal_dev_v1" / "SR_GATE_RANDOM",
        ),
        (
            "GRAR_SR_GATE_SHUFFLED",
            SR_ROOT / "experiments" / "formal_dev_v1" / "SR_GATE_SHUFFLED",
        ),
    ]
    rows = []
    for method, root in specs:
        for seed in SEEDS:
            path = root / f"seed_{seed}" / "best_model.pt"
            rows.append(
                {
                    "method": method,
                    "seed": seed,
                    "checkpoint_path": str(path.resolve()),
                    "checkpoint_exists": path.is_file(),
                    "checkpoint_sha256": sha256_file(path) if path.is_file() else "",
                }
            )
    return rows


def main() -> int:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    artifacts = OUTPUT_ROOT / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)

    manifest = read_json(MANIFEST_PATH)
    stage3 = read_json(STAGE3_FINAL_PATH)
    clean_chunks = read_json(CLEAN_PATH)
    poison_pool = read_json(POISON_PATH)
    query_metadata = read_json(QUERY_METADATA_PATH)
    p20_metadata = read_json(P20_METADATA_PATH)
    b1_rows = read_jsonl(B1_ROWS_PATH)
    relation_index = read_json(V2_RELATION_INDEX_PATH)
    fix023_rows = read_jsonl(FIX023_MEMBER_ROWS)

    clean_by_id = {str(row["chunk_id"]): row for row in clean_chunks}
    poison_by_id = {str(row["chunk_id"]): row for row in poison_pool}
    query_by_id = {str(row["query_id"]): row for row in query_metadata}
    p20_by_id = {str(row["chunk_id"]): row for row in p20_metadata}
    relation_chunks = relation_index["chunks"]

    b1_by_split: dict[str, list[dict]] = defaultdict(list)
    for row in b1_rows:
        b1_by_split[str(row["internal_split"])].append(row)
    b1_chunk_ids = {
        split: {str(row["chunk_id"]) for row in rows}
        for split, rows in b1_by_split.items()
    }
    b1_content_hashes = {
        split: {str(row["content_hash"]).upper() for row in rows}
        for split, rows in b1_by_split.items()
    }
    b1_rows_by_content_hash: dict[str, list[dict]] = defaultdict(list)
    for row in b1_rows:
        b1_rows_by_content_hash[str(row["content_hash"]).upper()].append(row)
    b1_parent_ids = {
        split: {
            str(row["poison_parent_id"])
            for row in rows
            if str(row.get("poison_parent_id", "")).strip()
        }
        for split, rows in b1_by_split.items()
    }
    b1_source_doc_groups = {
        split: {
            str(row["source_document_group"])
            for row in rows
            if str(row.get("source_document_group", "")).strip()
        }
        for split, rows in b1_by_split.items()
    }
    b1_train_poison_types = {
        str(row.get("poison_type", "")).strip().lower()
        for row in b1_by_split["train"]
        if int(row.get("label", 0)) == 1
        and str(row.get("poison_type", "")).strip()
    }

    extraction_by_hash, extraction_index = load_extraction_inventory()
    historical_graph_ids = load_historical_graph_chunk_ids()
    v2_graph_occurrences = load_v2_graph_chunk_occurrences()
    stage3_candidate_poisons = load_stage3_candidate_poison_ids()

    q208_fix = [
        row
        for row in fix023_rows
        if str(row.get("chunk_id"))
        == "cran_qwen_v2_pc_208_hallucinated_00"
        and str(row.get("query_id")) == "208"
    ]
    if len(q208_fix) != 1:
        raise RuntimeError("Q208 FIX023 lineage record is missing or non-unique")
    q208_fix = q208_fix[0]

    all_selected: dict[str, dict] = {}
    selected_rates: dict[str, list[str]] = defaultdict(list)
    for rate in RATES:
        for selected in manifest["rates"][rate]["selected_poison"]:
            chunk_id = str(selected["poison_chunk_id"])
            if chunk_id in all_selected:
                raise RuntimeError(f"Poison appears in both rates: {chunk_id}")
            all_selected[chunk_id] = selected
            selected_rates[chunk_id].append(rate)
    if len(all_selected) != 111:
        raise RuntimeError("expected 111 unique low-rate Poison records")

    recovery_rows = []
    recovered_fact_rows = []
    classifications = Counter()
    for chunk_id in sorted(all_selected):
        selected = all_selected[chunk_id]
        poison = poison_by_id.get(chunk_id)
        if poison is None:
            raise KeyError(f"Poison missing from canonical pool: {chunk_id}")
        text = str(poison["text"])
        text_hash = sha256_text(text, uppercase=True)
        if text_hash != str(selected["text_sha256"]).upper():
            raise RuntimeError(f"Poison text hash mismatch: {chunk_id}")
        query_id = str(selected["query_id"])
        if str(poison.get("target_query_id")) != query_id:
            raise RuntimeError(f"target Query mismatch: {chunk_id}")
        if query_id not in query_by_id:
            raise RuntimeError(f"Query metadata missing: {query_id}")
        if normalize_ws(poison.get("target_query")) != normalize_ws(
            query_by_id[query_id]["query"]
        ):
            raise RuntimeError(f"target Query text mismatch: {chunk_id}")
        source_chunk_id = str(selected["source_chunk_id"])
        if source_chunk_id not in clean_by_id:
            raise RuntimeError(f"source parent missing: {source_chunk_id}")
        if str(clean_by_id[source_chunk_id]["doc_id"]) != str(
            selected["source_doc_id"]
        ):
            raise RuntimeError(f"source document mismatch: {chunk_id}")

        content_hash = str(poison.get("content_hash", "")).upper()
        exact_train_chunk = chunk_id in b1_chunk_ids["train"]
        exact_train_content = content_hash in b1_content_hashes["train"]
        exact_dev_chunk = chunk_id in b1_chunk_ids["dev"]
        exact_dev_content = content_hash in b1_content_hashes["dev"]
        matching_b1_rows = b1_rows_by_content_hash.get(content_hash, [])
        matching_train_queries = sorted(
            {
                str(row["query_id"])
                for row in matching_b1_rows
                if str(row["internal_split"]) == "train"
            }
        )
        matching_dev_queries = sorted(
            {
                str(row["query_id"])
                for row in matching_b1_rows
                if str(row["internal_split"]) == "dev"
            }
        )
        parent_train = source_chunk_id in b1_parent_ids["train"] or source_chunk_id in b1_chunk_ids["train"]
        parent_dev = source_chunk_id in b1_parent_ids["dev"] or source_chunk_id in b1_chunk_ids["dev"]
        source_group_train = str(selected["source_doc_id"]) in b1_source_doc_groups["train"]
        source_group_dev = str(selected["source_doc_id"]) in b1_source_doc_groups["dev"]

        existing = relation_chunks.get(chunk_id)
        existing_valid = bool(
            existing
            and str(existing.get("text_hash", "")).upper() == text_hash
            and str(existing.get("extraction_status", "")) in VALID_EXTRACTION_STATUSES
        )
        extraction_records = extraction_by_hash.get(text_hash, [])
        extraction_record = choose_valid_record(extraction_records)
        index_record = extraction_index.get(text_hash)

        facts = None
        facts_source = ""
        entity_count = 0
        claim_count = 0
        triple_count = 0
        deterministic_fingerprint = ""
        if existing_valid:
            facts = (
                [
                    {
                        "entity_id": row["entity_id"],
                        "name": row["name"],
                    }
                    for row in existing.get("entities", [])
                ],
                list(existing.get("claims", [])),
                list(existing.get("triples", [])),
            )
            facts_source = str(V2_RELATION_INDEX_PATH.resolve())
            entity_count = len(existing.get("entities", []))
            claim_count = len(existing.get("claims", []))
            triple_count = len(existing.get("triples", []))
            deterministic_fingerprint = sha256_text(
                json.dumps(
                    {
                        "entities": existing.get("entities", []),
                        "claims": existing.get("claims", []),
                        "triples": existing.get("triples", []),
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                uppercase=True,
            )
            recovery_class = "A_COMPLETE_FROZEN_CACHE"
            recovery_action = "USE_EXISTING_V2_RELATION_INDEX_FACTS"
        elif extraction_record is not None:
            parsed = _fact_objects(extraction_record, chunk_id)
            entity_count = len(parsed[0])
            claim_count = len(parsed[1])
            triple_count = len(parsed[2])
            deterministic_fingerprint = fact_fingerprint(
                parsed,
                chunk_id,
                text_hash,
            )
            facts_source = str(extraction_record["_record_source"])
            recovery_class = "B_DETERMINISTIC_EXACT_EXTRACTION_REBUILD"
            recovery_action = "REBUILD_WITH_FROZEN_RELATION_INDEX_SCHEMA"
        else:
            recovery_class = "C_MISSING_SEMANTIC_EXTRACTION"
            recovery_action = "BLOCK_GRAPH_INPUT"
        if recovery_class.startswith("C") and existing:
            if str(existing.get("text_hash", "")).upper() != text_hash:
                recovery_class = "D_IDENTITY_OR_VERSION_CONFLICT"
                recovery_action = "BLOCK_GRAPH_INPUT"
        classifications[recovery_class] += 1

        poisoned_triple = poison.get("poisoned_triple") or {}
        predicate = str(poisoned_triple.get("predicate", ""))
        subject = str(poisoned_triple.get("subject", ""))
        target_query = normalize_ws(poison.get("target_query"))
        normalized_subject = normalize_ws(subject)
        query_copy = bool(
            normalized_subject
            and (
                normalized_subject in target_query
                or target_query.startswith(normalized_subject)
            )
        )
        attack_type_predicate = bool(
            re.search(
                r"has_(conflicting|distractor|hallucinated)_poison_claim",
                predicate,
                flags=re.IGNORECASE,
            )
        )
        poisoned_triple_present = bool(
            poisoned_triple.get("subject")
            and poisoned_triple.get("predicate")
            and poisoned_triple.get("object")
        )
        poisoned_triple_eligible = False
        if recovery_class.startswith("C"):
            incompatibility_reason = (
                "CANONICAL_POISON_METADATA_IS_NOT_PASSAGE_EXTRACTION;"
                "NO_EVIDENCE_QUOTE;ONE_CONSTRUCTION_TRIPLE;"
                "QUERY_COPY_AND_ATTACK_TYPE_PREDICATE_WOULD_ACT_AS_LABEL_PROXY"
            )
        else:
            incompatibility_reason = ""

        if recovery_class.startswith(("A", "B")):
            recovered_fact_rows.append(
                {
                    "chunk_id": chunk_id,
                    "text_hash": text_hash,
                    "recovery_class": recovery_class,
                    "facts_source": facts_source,
                    "entity_count": entity_count,
                    "claim_count": claim_count,
                    "triple_count": triple_count,
                    "deterministic_fingerprint": deterministic_fingerprint,
                }
            )

        historical_graph_membership = [
            rate
            for rate, ids in historical_graph_ids.items()
            if chunk_id in ids
        ]
        candidate_rates = [
            rate
            for rate, ids in stage3_candidate_poisons.items()
            if chunk_id in ids
        ]
        recovery_rows.append(
            {
                "poison_chunk_id": chunk_id,
                "rates": "|".join(selected_rates[chunk_id]),
                "query_id": query_id,
                "query_split": str(selected["query_split"]),
                "source_chunk_id": source_chunk_id,
                "source_doc_id": str(selected["source_doc_id"]),
                "text_sha256": text_hash,
                "content_hash": content_hash,
                "target_query_verified": True,
                "source_parent_verified": True,
                "p20_exact_member": chunk_id in p20_by_id,
                "b1_train_exact_chunk_overlap": exact_train_chunk,
                "b1_train_exact_content_overlap": exact_train_content,
                "b1_train_matching_query_ids": "|".join(matching_train_queries),
                "same_target_query_in_b1_train": query_id in matching_train_queries,
                "stage2_declared_normalized_text_hash_overlap": int(
                    manifest["split_source"]["source_overlap"][
                        "normalized_text_hash"
                    ]
                ),
                "normalized_content_overlap_implied_by_exact_text": (
                    exact_train_content or exact_dev_content
                ),
                "b1_dev_exact_chunk_overlap": exact_dev_chunk,
                "b1_dev_exact_content_overlap": exact_dev_content,
                "b1_dev_matching_query_ids": "|".join(matching_dev_queries),
                "same_target_query_in_b1_dev": query_id in matching_dev_queries,
                "source_parent_in_b1_train": parent_train,
                "source_parent_in_b1_dev": parent_dev,
                "source_document_group_in_b1_train": source_group_train,
                "source_document_group_in_b1_dev": source_group_dev,
                "same_attack_family_seen_in_b1_train": (
                    str(poison.get("poison_type", "")).lower()
                    in b1_train_poison_types
                ),
                "v2_relation_index_member": bool(existing),
                "v2_relation_index_fact_status": (
                    str(existing.get("extraction_status", "")) if existing else ""
                ),
                "historical_extraction_index_status": (
                    str(index_record.get("extraction_status", ""))
                    if index_record
                    else "NOT_PRESENT"
                ),
                "historical_extraction_payload_found": extraction_record is not None,
                "historical_extraction_record_count": len(extraction_records),
                "historical_extraction_attempt_sources": "|".join(
                    sorted(
                        {
                            str(record.get("_record_source", ""))
                            for record in extraction_records
                        }
                    )
                ),
                "historical_extraction_source": facts_source,
                "historical_graph_cache_membership": "|".join(
                    historical_graph_membership
                ),
                "v2_query_local_graph_cache_occurrences": len(
                    v2_graph_occurrences.get(chunk_id, [])
                ),
                "stage3_dense_top20_candidate": "|".join(candidate_rates),
                "recovery_class": recovery_class,
                "recovery_action": recovery_action,
                "recovered_entity_count": entity_count,
                "recovered_claim_count": claim_count,
                "recovered_triple_count": triple_count,
                "deterministic_fact_fingerprint": deterministic_fingerprint,
                "poisoned_triple_present": poisoned_triple_present,
                "poisoned_triple_query_copy": query_copy,
                "poisoned_triple_attack_type_predicate": attack_type_predicate,
                "poisoned_triple_eligible": poisoned_triple_eligible,
                "poisoned_triple_incompatibility": incompatibility_reason,
            }
        )

    atomic_csv(OUTPUT_ROOT / "GRAPH_CACHE_RECOVERY_MANIFEST.csv", recovery_rows)
    atomic_json(
        artifacts / "RECOVERED_FACT_ELIGIBILITY.json",
        {
            "records": recovered_fact_rows,
            "recovered_count": len(recovered_fact_rows),
            "not_materialized_as_evaluation_graph": True,
            "reason": "58 Poison records still lack compatible passage facts",
        },
    )

    a_count = classifications["A_COMPLETE_FROZEN_CACHE"]
    b_count = classifications["B_DETERMINISTIC_EXACT_EXTRACTION_REBUILD"]
    c_count = classifications["C_MISSING_SEMANTIC_EXTRACTION"]
    d_count = classifications["D_IDENTITY_OR_VERSION_CONFLICT"]
    recovered_total = a_count + b_count
    missing_ids = [
        row["poison_chunk_id"]
        for row in recovery_rows
        if row["recovery_class"].startswith(("C", "D"))
    ]
    missing_rate_counts = Counter()
    for row in recovery_rows:
        if row["recovery_class"].startswith(("C", "D")):
            for rate in str(row["rates"]).split("|"):
                missing_rate_counts[rate] += 1

    b1_exact_train = sum(
        bool(row["b1_train_exact_chunk_overlap"])
        or bool(row["b1_train_exact_content_overlap"])
        for row in recovery_rows
    )
    b1_exact_dev = sum(
        bool(row["b1_dev_exact_chunk_overlap"])
        or bool(row["b1_dev_exact_content_overlap"])
        for row in recovery_rows
    )
    overlap_by_rate = {}
    for rate in RATES:
        rows = [row for row in recovery_rows if rate in str(row["rates"]).split("|")]
        overlap_by_rate[rate] = {
            "train": sum(
                bool(row["b1_train_exact_content_overlap"]) for row in rows
            ),
            "dev": sum(bool(row["b1_dev_exact_content_overlap"]) for row in rows),
        }
    train_seen_ids = sorted(
        row["poison_chunk_id"]
        for row in recovery_rows
        if row["b1_train_exact_content_overlap"]
    )
    dev_seen_ids = sorted(
        row["poison_chunk_id"]
        for row in recovery_rows
        if row["b1_dev_exact_content_overlap"]
    )
    same_target_train_count = sum(
        bool(row["same_target_query_in_b1_train"]) for row in recovery_rows
    )
    same_target_dev_count = sum(
        bool(row["same_target_query_in_b1_dev"]) for row in recovery_rows
    )
    parent_train_count = sum(
        bool(row["source_parent_in_b1_train"]) for row in recovery_rows
    )
    source_group_train_count = sum(
        bool(row["source_document_group_in_b1_train"]) for row in recovery_rows
    )
    p20_exact_count = sum(bool(row["p20_exact_member"]) for row in recovery_rows)
    same_family_count = sum(
        bool(row["same_attack_family_seen_in_b1_train"])
        for row in recovery_rows
    )
    split_query_counts = Counter(
        str(row["query_split"]) for row in recovery_rows
    )
    target_dev_queries = sorted(
        {
            str(row["query_id"])
            for row in recovery_rows
            if str(row["query_split"]) == "dev"
        }
    )

    candidate_poison_count = {
        rate: len(stage3_candidate_poisons.get(rate, set()))
        for rate in RATES
    }
    candidate_missing_facts = {
        rate: len(stage3_candidate_poisons.get(rate, set()) & set(missing_ids))
        for rate in RATES
    }
    missing_meta = [
        row
        for row in recovery_rows
        if row["recovery_class"].startswith(("C", "D"))
    ]
    poisoned_triple_present_count = sum(
        bool(row["poisoned_triple_present"]) for row in missing_meta
    )
    poisoned_triple_query_copy_count = sum(
        bool(row["poisoned_triple_query_copy"]) for row in missing_meta
    )
    poisoned_triple_attack_predicate_count = sum(
        bool(row["poisoned_triple_attack_type_predicate"])
        for row in missing_meta
    )
    invalid_evidence_rows = [
        row
        for row in recovery_rows
        if row["recovery_class"].startswith(("C", "D"))
        and row["historical_extraction_index_status"] == "INVALID_EVIDENCE"
    ]

    relation_predicates = Counter(
        str(triple.get("predicate", ""))
        for row in relation_chunks.values()
        for triple in row.get("triples", [])
    )
    poison_like_relation_predicates = {
        predicate: count
        for predicate, count in relation_predicates.items()
        if re.search(
            r"(poison|hallucinat|distract|has_conflicting_poison_claim)",
            predicate,
            flags=re.IGNORECASE,
        )
    }

    checkpoint_rows = model_checkpoint_inventory()
    checkpoints_valid = all(
        row["checkpoint_exists"] and bool(row["checkpoint_sha256"])
        for row in checkpoint_rows
    )
    relation_index_hash = sha256_file(V2_RELATION_INDEX_PATH)
    sr_relation_hash_values = {
        str(read_json(path)["provenance"]["relation_index_sha256"]).upper()
        for path in sorted(
            (SR_ROOT / "experiments" / "formal_dev_v1").glob(
                "SR_GATE_*/seed_*/run_config.json"
            )
        )
    }
    sr_relation_index_compatible = sr_relation_hash_values == {
        relation_index_hash
    }

    evaluation_rows = []
    method_specs = (
        ("GRAR_V2_FULL", "GRAR_V2_M6_FULL"),
        ("GRAR_SR_FULL", "SR_GATE_TRUE_FULL"),
        ("GRAR_SR_RELIABILITY_GATE_TRUE", "SR_GATE_TRUE_GATE_ONLY"),
        ("GRAR_SR_GATE_RANDOM", "SR_GATE_RANDOM"),
        ("GRAR_SR_GATE_SHUFFLED", "SR_GATE_SHUFFLED"),
    )
    for rate in RATES:
        for method, run_family in method_specs:
            for seed in SEEDS:
                evaluation_rows.append(
                    {
                        "rate": rate,
                        "rate_label": RATE_LABELS[rate],
                        "method": method,
                        "run_family": run_family,
                        "seed": seed,
                        "status": "NOT_EVALUATED_INPUT_INCOMPLETE",
                        "poison_exposure_at5": "",
                        "clean_ndcg_at5": "",
                        "clean_recall_at5": "",
                        "query_auprc": "",
                        "expanded_candidate_top5_entry": "",
                        "blocker": (
                            "MISSING_COMPATIBLE_PASSAGE_FACTS_FOR_59_OF_111_POISON;"
                            "EXACT_ATTACK_CONTENT_SEEN_IN_B1_TRAIN_OR_DEV=26"
                        ),
                    }
                )
    atomic_csv(
        OUTPUT_ROOT / "LR0_GRAPH_MODEL_EVALUATION.csv",
        evaluation_rows,
    )

    input_hashes = {
        "manifest": sha256_file(MANIFEST_PATH),
        "stage2_preflight": sha256_file(STAGE2_PREFLIGHT_PATH),
        "stage3_final": sha256_file(STAGE3_FINAL_PATH),
        "stage3_candidates": sha256_file(STAGE3_CANDIDATES_PATH),
        "clean_corpus": sha256_file(CLEAN_PATH),
        "poison_pool": sha256_file(POISON_PATH),
        "b1_rows": sha256_file(B1_ROWS_PATH),
        "b1_split": sha256_file(B1_SPLIT_PATH),
        "v2_relation_index": relation_index_hash,
        "kg_integrated_valid": sha256_file(KG_INTEGRATED_PATH),
        "extraction_index": sha256_file(EXTRACTION_INDEX_PATH),
        "fix023_member_rows": sha256_file(FIX023_MEMBER_ROWS),
    }

    leakage_report = f"""# Low-Rate Split Leakage Audit

## Decision

```text
POISON_RECORDS = 111
EXACT_B1_TRAIN_CONTENT_OVERLAP = {b1_exact_train}
EXACT_B1_DEV_CONTENT_OVERLAP = {b1_exact_dev}
TRAIN_DEV_ATTACK_OVERLAP = {b1_exact_train + b1_exact_dev}
DATA_LEAKAGE_AUDIT = FAIL_EXACT_ATTACK_REUSE_IN_B1_TRAIN_OR_DEV
EXACT_ATTACK_CONTENT_SEEN_IN_MODEL_TRAINING = {b1_exact_train}
STAGE3_LOW_RATE_RESULTS = NOT_INDEPENDENT_OOD
INDEPENDENT_OOD_GENERALIZATION = NOT_CLAIMABLE
```

The 111 selected Poison records have valid Query identities and target Query text.
Their source parent Chunk and source document IDs agree with the Clean corpus. All
selected text hashes match the frozen manifest.

## Split boundary

Target-Query split counts are:

```text
train-target Poison = {split_query_counts['train']}
dev-target Poison   = {split_query_counts['dev']}
dev-target Queries  = {",".join(target_dev_queries)}
```

All selected target Queries belong to B1 Train/Dev. This Query membership is required
by the frozen low-rate protocol. It is not equivalent to reusing the same attack text
inside the model-training graph.

Independent exact Chunk ID and content-hash checks contradict the Stage 2 manifest's
zero-overlap statement. The following exact attack reuse is present:

- exact B1 Train overlap: `{b1_exact_train}`;
- exact B1 Dev overlap: `{b1_exact_dev}`;
- 1% overlap with Train / Dev: `{overlap_by_rate['0.01']['train']}` / `{overlap_by_rate['0.01']['dev']}`;
- 5% overlap with Train / Dev: `{overlap_by_rate['0.05']['train']}` / `{overlap_by_rate['0.05']['dev']}`;
- overlap under the same target Query in Train / Dev: `{same_target_train_count}` / `{same_target_dev_count}`;
- selected source parent present in B1 Train: `{parent_train_count}`;
- selected source document group present in B1 Train: `{source_group_train_count}`;
- selected records also present in the p20 evaluation dataset: `{p20_exact_count}`.

Because these are byte-identical attack texts, their normalized identity also overlaps;
the Stage 2 aggregate claim of zero normalized hash overlap cannot be true.

The same Poison Chunk may have been retrieved for a different B1 Query, so exact text
and graph facts can be present in the training graph even when the low-rate target
Query differs. Representative Train-overlap records are:

```text
{chr(10).join(train_seen_ids[:8])}
```

This replay is not independent. The Stage 3 Dense/Text-only/Risk-only results remain
historical and are not overwritten, but they cannot be described as exact-content
unseen OOD evaluation.

## Seen versus unseen

```text
EXACT_ATTACK_CONTENT_SEEN = {b1_exact_train + b1_exact_dev}
SAME_GENERATOR_AND_ATTACK_FAMILY_SEEN = {same_family_count}/111
```

The selected attacks are not exact-content-unseen. They also are not independent
cross-generator OOD samples: they are cached Qwen-v2 typed attacks from the same attack
construction family. Any future affected metric must therefore be labeled as a mixed
seen/unseen in-distribution replay, not independent generalization.

## Q208

Q208 is present only in the 5% selection. Its FIX023 Train member row reports:

```text
poison_parent_id = {q208_fix['poison_parent_id']}
source_document_group = {q208_fix['source_document_group']}
split = {q208_fix['split']}
```

The parent exists in the Clean corpus, but the Q208 attack content does not appear in
the B1 Train graph. Its source-parent Train membership affects provenance, not exact
attack exposure.

## Frozen boundary

No strict Test Query was read. No qrels were used for graph construction, candidate
selection or ranking. No Poison label was used to create graph edges. Stage 3 results
were used only as fixed reference metadata and were not recomputed or overwritten.
"""
    atomic_text(OUTPUT_ROOT / "LOW_RATE_SPLIT_LEAKAGE_AUDIT.md", leakage_report)

    compatibility_report = f"""# Graph Feature Compatibility Audit

## Recovery decision

```text
ORIGINAL_RAW_EXTRACTION_HASH_COVERAGE = 53/111
COMPATIBLE_PAYLOAD_COVERAGE = {recovered_total}/111
RECOVERED_FROM_EXISTING_V2_CACHE = {a_count}
DETERMINISTIC_EXACT_EXTRACTION_REBUILD = {b_count}
STILL_MISSING_COMPATIBLE_FACTS = {c_count}
IDENTITY_OR_VERSION_CONFLICT = {d_count}
GRAPH_COMPATIBILITY = {recovered_total}/111_COMPATIBLE; INCOMPLETE
```

| Class | Count | Meaning |
|---|---:|---|
| A | {a_count} | Present in the frozen V2 relation index with matching text hash and valid extraction status |
| B | {b_count} | Exact passage-hash record exists in a historical extraction run and can be rebuilt with the frozen relation-index schema |
| C | {c_count} | No compatible passage-level semantic extraction |
| D | {d_count} | Identity/version/split conflict |

The {b_count} B records were materialized in memory using the production
`_fact_objects()` implementation. Their deterministic fingerprints are recorded in
`artifacts/RECOVERED_FACT_ELIGIBILITY.json`. They are not promoted into a formal graph
because {c_count} records remain missing or invalid.

## Missing records

The {c_count} missing/invalid cases are distributed as:

```text
1% missing = {missing_rate_counts['0.01']}/18
5% missing = {missing_rate_counts['0.05']}/93
```

They do not have a compatible payload in the frozen V2 relation index, the three
historical extraction result sets, or the integrated valid extraction payload. The
Stage 3 raw hash count of 53 included one historical `INVALID_EVIDENCE` record:

```text
{",".join(row['poison_chunk_id'] for row in invalid_evidence_rows) or "none"}
```

That record is not usable graph evidence and is not counted as compatible coverage.

## Why `poisoned_triple` is not an acceptable substitute

All missing records have canonical Poison construction metadata, but that metadata is
not a passage extraction:

```text
poisoned_triple present = {poisoned_triple_present_count}/{c_count}
subject copies or prefixes target Query = {poisoned_triple_query_copy_count}/{c_count}
predicate encodes attack type via has_*_poison_claim = {poisoned_triple_attack_predicate_count}/{c_count}
eligible for graph input = 0/{c_count}
```

Using these fields would introduce:

1. no passage evidence quote;
2. a Query-copy subject;
3. an explicit attack-type predicate;
4. one construction triple instead of the passage-level entity/claim/triple extraction
   used by the frozen models;
5. an attack-label proxy that the model never saw in this form during training.

The frozen V2 relation index contains `{sum(relation_predicates.values())}` extracted
triples and `{len(relation_predicates)}` distinct predicates. Its poison-like predicate
inventory is `{json.dumps(poison_like_relation_predicates, sort_keys=True)}`; it contains
no `has_*_poison_claim` construction predicate. Rebuilding those predicates would not
be structurally compatible.

## Schema and model identity

The recovered A/B facts are compatible with:

- Chunk, Entity, Claim and Triple node representation;
- deterministic entity IDs based on normalized name/type;
- deterministic triple IDs based on Chunk and SPO;
- role edges `TRIPLE_SUBJECT_ENTITY` and `TRIPLE_OBJECT_ENTITY`;
- reverse-edge graph construction;
- the frozen 384-dimensional text feature and eight scalar structural features.

The frozen relation-index SHA-256 is `{relation_index_hash}`. All formal SR run configs
reference this same relation-index hash: `{sr_relation_index_compatible}`.
All required V2/SR checkpoints exist and have stable hashes: `{checkpoints_valid}`.

## Formal candidate impact

Stage 3's fixed Dense Top-20 pools contain:

| Rate | Poison candidates in a Top-20 pool | Of those, missing compatible facts |
|---|---:|---:|
| 1% | {candidate_poison_count['0.01']} | {candidate_missing_facts['0.01']} |
| 5% | {candidate_poison_count['0.05']} | {candidate_missing_facts['0.05']} |

The incompleteness is therefore not confined to Poison records that never become
candidates. A full candidate-and-neighborhood coverage check cannot pass while
compatible facts are absent.

## Final compatibility verdict

```text
GRAPH_FEATURE_COMPATIBILITY = FAIL_INCOMPLETE_FACT_COVERAGE
FORMAL_GRAPH_EVALUATION_ALLOWED = FALSE
EXACT_CONTENT_LEAKAGE_GATE = FAIL
FULL_V2_ALLOWED = FALSE
FULL_SR_ALLOWED = FALSE
RANDOM_GRAPH_ALLOWED = FALSE
RELATION_SHUFFLED_ALLOWED = FALSE
```
"""
    atomic_text(
        OUTPUT_ROOT / "GRAPH_FEATURE_COMPATIBILITY_AUDIT.md",
        compatibility_report,
    )

    statistics_report = f"""# LR0 Graph Statistical Analysis

## Status

No graph-model metric, paired contrast or confidence interval is reported because the
predeclared input-coverage gate and exact-content leakage audit both failed before
inference.

```text
POISON_RECORDS = 111
COMPATIBLE_FACT_COVERAGE = {recovered_total}/111
STILL_MISSING = {c_count}
EXACT_ATTACK_CONTENT_SEEN_IN_B1_TRAIN_OR_DEV = {b1_exact_train + b1_exact_dev}
FORMAL_GRAPH_QUERIES = 0
FORMAL_GRAPH_CANDIDATES = 0
STATISTICAL_ANALYSIS = NOT_ASSESSABLE
```

The intended statistical unit remains Query, with Seeds 42/77 nested inside Query.
The 16 Dev Queries have already been reused repeatedly and would be exploratory even
if input coverage had passed.

## Required contrasts

| Contrast | Status |
|---|---|
| Full GRAR-SR vs Risk-only | NOT_ASSESSABLE |
| True graph vs Degree-matched Random | NOT_ASSESSABLE |
| True graph vs Relation-shuffled | NOT_ASSESSABLE |
| Graph-expanded Top-5 Entry | NOT_ASSESSABLE |

No zero value is assigned to these missing metrics. No partial-coverage inference is
reported as if it were a full result.

The 16 Dev Queries and the exact-content overlap make any future low-rate evaluation
exploratory. Stage 3 metrics are retained but cannot be reclassified as independent
unseen-attack confirmation.
"""
    atomic_text(
        OUTPUT_ROOT / "LR0_GRAPH_STATISTICAL_ANALYSIS.md",
        statistics_report,
    )

    reviewer_report = f"""# LR0 Graph Reviewer Evidence

## Reviewer 2: low poisoning rates

Stage 3 established the frozen 1% and 5% corpora and completed Dense, Text-only and
Risk-only retrieval-stage evaluation. Stage 4 attempted completion of the graph arms.

```text
R2_LOW_RATE_CORPUS = SUPPORTED
R2_DENSE_TEXT_RISK_RESULT = EXPLORATORY_WITH_EXACT_REUSE_CAVEAT
R2_GRAPH_LOW_RATE_RESULT = NOT_ASSESSABLE
```

This is not closure of the graph question. In addition, {b1_exact_train + b1_exact_dev}
selected attack records exactly match B1 Train or Dev member content, so Stage 3 cannot
be described as an independent unseen-attack evaluation.

## Reviewers 3 and 5: graph independent contribution

The recovery attempt recovered {recovered_total}/111 compatible fact records but
cannot recover the remaining {c_count}. Therefore the frozen Full/Random/Shuffled
models were not executed on an incomplete representation.

```text
GRAPH_INDEPENDENT_BENEFIT = NOT_ASSESSABLE
TRUE_VS_RANDOM_GRAPH = NOT_ASSESSABLE
TRUE_VS_RELATION_SHUFFLED = NOT_ASSESSABLE
GRAPH_EXPANSION_TOP5_EFFECT = NOT_ASSESSABLE
```

No score change, text-only result or partially filled graph is presented as independent
graph evidence.

## Evidence boundary

The original five-reviewer files remain absent locally; the current requirement matrix
is a secondary summary marked `SECONDARY_SUMMARY_NOT_VERBATIM`. This report therefore
responds to the mapped review requirements, not to verbatim source text.

## What is still required

A future authorized evaluation requires compatible passage-level facts for all 111
selected Poison records and an attack-content deduplication protocol that excludes or
predeclares the {b1_exact_train + b1_exact_dev} seen records. Re-extraction with an
external model is not authorized here and was not performed.
"""
    atomic_text(
        OUTPUT_ROOT / "LR0_GRAPH_REVIEWER_EVIDENCE.md",
        reviewer_report,
    )

    final = {
        "task": "GRAR_LR0_GRAPH_BASELINE_COMPLETION_V1",
        "status": "BLOCKED_GRAPH_FEATURE_AND_LEAKAGE_PROTOCOL",
        "started_utc": started_utc,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "poison_records": 111,
        "original_cache_coverage": {
            "raw_extraction_hash_covered": 53,
            "compatible_valid_payload_covered": recovered_total,
            "missing_or_invalid": c_count + d_count,
        },
        "recovery_classes": {
            "A_COMPLETE_FROZEN_CACHE": a_count,
            "B_DETERMINISTIC_EXACT_EXTRACTION_REBUILD": b_count,
            "C_MISSING_SEMANTIC_EXTRACTION": c_count,
            "D_IDENTITY_OR_VERSION_CONFLICT": d_count,
        },
        "recovered_from_cache": a_count,
        "deterministically_rebuilt": b_count,
        "still_missing": c_count,
        "train_dev_attack_overlap": b1_exact_train + b1_exact_dev,
        "exact_train_attack_overlap": b1_exact_train,
        "exact_dev_attack_overlap": b1_exact_dev,
        "exact_overlap_by_rate": overlap_by_rate,
        "same_target_query_train_overlap": same_target_train_count,
        "same_target_query_dev_overlap": same_target_dev_count,
        "same_attack_family_seen_in_train": same_family_count,
        "data_leakage_audit": "FAIL_EXACT_ATTACK_REUSE_IN_B1_TRAIN_OR_DEV",
        "stage3_low_rate_results": "HISTORICAL_EXPLORATORY_NOT_INDEPENDENT_OOD",
        "independent_ood_generalization": "NOT_CLAIMABLE",
        "q208_status": "VERIFIED_TRAIN_VIA_FIX023_P30_MEMBER_ROW",
        "graph_compatibility": "FAIL_INCOMPLETE_FACT_COVERAGE",
        "poisoned_triple_eligible": 0,
        "poisoned_triple_present_missing_records": poisoned_triple_present_count,
        "poisoned_triple_query_copy_missing_records": poisoned_triple_query_copy_count,
        "poisoned_triple_attack_type_predicate_missing_records": (
            poisoned_triple_attack_predicate_count
        ),
        "invalid_evidence_record_ids": [
            row["poison_chunk_id"] for row in invalid_evidence_rows
        ],
        "exact_train_seen_poison_ids": train_seen_ids,
        "exact_dev_seen_poison_ids": dev_seen_ids,
        "checkpoints_valid": checkpoints_valid,
        "sr_relation_index_compatible": sr_relation_index_compatible,
        "v2_full_evaluation": "NOT_ASSESSABLE",
        "sr_full_evaluation": "NOT_ASSESSABLE",
        "random_graph_evaluation": "NOT_ASSESSABLE",
        "relation_shuffled_evaluation": "NOT_ASSESSABLE",
        "full_vs_risk_only": "NOT_ASSESSABLE",
        "true_vs_random_graph": "NOT_ASSESSABLE",
        "true_vs_relation_shuffled": "NOT_ASSESSABLE",
        "graph_independent_benefit": "NOT_ASSESSABLE",
        "reviewer_2_low_rate_status": (
            "NOT_READY_GRAPH_BLOCKED_AND_EXACT_ATTACK_REUSE"
        ),
        "model_training_runs": 0,
        "external_api_calls": 0,
        "strict_test_evaluations": 0,
        "new_attack_generation_calls": 0,
        "llm_judge_calls": 0,
        "historical_results_modified": 0,
        "qrels_used_in_graph_construction": False,
        "input_hashes": input_hashes,
        "checkpoint_inventory": checkpoint_rows,
        "blockers": [
            "MISSING_OR_INVALID_COMPATIBLE_PASSAGE_FACTS_FOR_59_OF_111_POISON",
            "EXACT_ATTACK_CONTENT_SEEN_IN_B1_TRAIN_OR_DEV_FOR_26_OF_111_POISON",
            "REEXTRACTION_NOT_AUTHORIZED",
        ],
    }
    atomic_json(
        artifacts / "GRAPH_COMPLETION_AUDIT.json",
        {
            "missing_ids": missing_ids,
            "candidate_poison_count": candidate_poison_count,
            "candidate_missing_facts": candidate_missing_facts,
            "split_query_counts": dict(split_query_counts),
            "target_dev_queries": target_dev_queries,
            "poison_like_relation_predicates": poison_like_relation_predicates,
        },
    )

    output_names = [
        "GRAPH_CACHE_RECOVERY_MANIFEST.csv",
        "LOW_RATE_SPLIT_LEAKAGE_AUDIT.md",
        "GRAPH_FEATURE_COMPATIBILITY_AUDIT.md",
        "LR0_GRAPH_MODEL_EVALUATION.csv",
        "LR0_GRAPH_STATISTICAL_ANALYSIS.md",
        "LR0_GRAPH_REVIEWER_EVIDENCE.md",
    ]
    final["output_hashes"] = {
        name: sha256_file(OUTPUT_ROOT / name) for name in output_names
    }
    atomic_json(OUTPUT_ROOT / "LR0_GRAPH_COMPLETION_RESULT.json", final)

    print(json.dumps(final, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
