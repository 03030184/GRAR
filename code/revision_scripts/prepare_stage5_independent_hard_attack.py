from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


PROJECT_ROOT = Path(__file__).resolve().parents[4]
REVISION_ROOT = PROJECT_ROOT / "revisions" / "major_revision"
V1_ROOT = REVISION_ROOT / "REVIEWER_DRIVEN_REVISION_V1"
STAGE4_ROOT = V1_ROOT / "experiments" / "lr0_graph_completion_v1"
OUTPUT_ROOT = V1_ROOT / "experiments" / "stage5_independent_hard_attack_v1"
EXTERNAL_ROOT = Path(r"E:\GraphRAG_MSMARCO_5K")

B1_ROWS_PATH = REVISION_ROOT / "GRAR_B1_QCR_RGCN" / "b1_split_member_rows.jsonl"
B1_SPLIT_PATH = REVISION_ROOT / "GRAR_B1_QCR_RGCN" / "B1_INTERNAL_SPLIT.json"
P20_METADATA_PATH = (
    PROJECT_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "embeddings"
    / "chunk_metadata.json"
)
QUERY_METADATA_PATH = (
    PROJECT_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "embeddings"
    / "query_metadata.json"
)
CRANFIELD_POISON_PATH = (
    PROJECT_ROOT / "data" / "poison_pool_qwen_v2" / "poison_chunks.json"
)
STAGE3_MANIFEST_PATH = V1_ROOT / "LOW_RATE_INJECTION_MANIFEST.json"
STAGE4_RESULT_PATH = STAGE4_ROOT / "LR0_GRAPH_COMPLETION_RESULT.json"

FIX020_ROOT = REVISION_ROOT / "MR_FIX020_HARD_POISONING_OOD"
FIX020_RESOURCE_PATH = FIX020_ROOT / "resource_inventory.json"
FIX020_SOURCE_AUDIT_PATH = FIX020_ROOT / "source_isolation_audit.json"
FIX020_PAIRS_PATH = FIX020_ROOT / "track_a_paired_rows.jsonl"
FIX020_GAPS_PATH = FIX020_ROOT / "dataset_gaps.json"
FIX020_GRAPH_COMPAT_PATH = FIX020_ROOT / "graph_schema_compatibility.json"

MSMARCO_QWEN_POOL_PATH = (
    EXTERNAL_ROOT
    / "robustness"
    / "poison_generation_qwen_v2"
    / "robust_poison_pool.json"
)
MSMARCO_P20_POISON_PATH = (
    EXTERNAL_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "poison_metadata.json"
)
MSMARCO_DEEPSEEK_PATH = (
    EXTERNAL_ROOT
    / "data"
    / "poisoned_llm_merged"
    / "all_poisoned_metadata.json"
)
MSMARCO_QUERY_METADATA_PATH = (
    EXTERNAL_ROOT
    / "embeddings"
    / "poisoned_llm_merged"
    / "query_embedding_metadata.json"
)

EXTRACTOR_PROMPT_PATH = (
    REVISION_ROOT / "MR_FIX003_A1_R2" / "CONFIG" / "extraction_prompt_v2.txt"
)
EXTRACTOR_SCHEMA_PATH = (
    REVISION_ROOT / "MR_FIX003_A1_R2" / "CONFIG" / "extraction_schema.json"
)
EXTRACTOR_CONFIG_PATH = (
    REVISION_ROOT / "MR_FIX003_A1_R2" / "CONFIG" / "extractor_config_v2.json"
)
CRANFIELD_GENERATOR_SCRIPT = (
    PROJECT_ROOT / "robustness" / "02_generate_poison_pool_cranfield_qwen_v2.py"
)
MSMARCO_QWEN_GENERATOR_SCRIPT = (
    EXTERNAL_ROOT / "robustness" / "01_generate_robust_poison_pool_qwen_v2.py"
)
MSMARCO_DEEPSEEK_GENERATOR_SCRIPT = (
    EXTERNAL_ROOT / "poisoning" / "01_generate_llm_poison_deepseek.py"
)

ATTACK_PLAN_PATH = V1_ROOT / "artifacts" / "attack_plan.jsonl"
HIGH_SIM_PROTOCOL_PATH = V1_ROOT / "HARD_ATTACK_OOD_PROTOCOL.md"
NEAR_DUP_THRESHOLD = 0.90


def sha256_file(path: Path) -> str:
    if not path.is_file():
        return ""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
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
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip().lower()


def attack_text(row: dict) -> str:
    for field in (
        "text",
        "poisoned_text",
        "full_text",
        "passage",
        "content",
    ):
        value = row.get(field)
        if value and str(value).strip():
            return str(value)
    return ""


def query_id(row: dict) -> str:
    for field in (
        "target_query_id",
        "query_id",
        "target_query",
    ):
        value = row.get(field)
        if value not in (None, ""):
            return str(value)
    return ""


def attack_identity(row: dict, text: str) -> str:
    for field in ("content_hash", "text_sha256", "passage_sha256"):
        value = row.get(field)
        if value:
            return str(value).upper()
    for field in ("poison_chunk_id", "chunk_id", "poison_id", "attack_id"):
        value = row.get(field)
        if value:
            return str(value)
    return sha256_text(text)


def load_b1_reference_texts(
    b1_rows: list[dict],
    p20_metadata: list[dict],
) -> tuple[dict[str, list[str]], dict[str, set[str]], dict[str, set[str]]]:
    p20_by_id = {str(row["chunk_id"]): row for row in p20_metadata}
    split_by_hash: dict[str, set[str]] = {"train": set(), "dev": set()}
    texts = {"train": [], "dev": []}
    seen_texts = {"train": set(), "dev": set()}
    query_sets = {"train": set(), "dev": set()}
    for row in b1_rows:
        split = str(row["internal_split"])
        if split not in {"train", "dev"}:
            continue
        query_sets[split].add(str(row["query_id"]))
        if int(row.get("label", 0)) != 1:
            continue
        content_hash = str(row["content_hash"]).upper()
        split_by_hash[split].add(content_hash)
        metadata = p20_by_id.get(str(row["chunk_id"]))
        if metadata is None:
            continue
        text = normalize_text(metadata.get("text", ""))
        if text and text not in seen_texts[split]:
            seen_texts[split].add(text)
            texts[split].append(text)
    return texts, split_by_hash, query_sets


def near_duplicate_analysis(
    candidate_rows: list[dict],
    reference_texts: dict[str, list[str]],
) -> dict:
    candidate_texts = [normalize_text(attack_text(row)) for row in candidate_rows]
    train_texts = reference_texts["train"]
    dev_texts = reference_texts["dev"]
    all_texts = candidate_texts + train_texts + dev_texts
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(5, 5),
        lowercase=True,
        min_df=1,
        max_features=200_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(all_texts)
    candidate_matrix = matrix[: len(candidate_texts)]
    train_start = len(candidate_texts)
    train_end = train_start + len(train_texts)
    train_matrix = matrix[train_start:train_end]
    dev_matrix = matrix[train_end:]
    train_similarity = (
        linear_kernel(candidate_matrix, train_matrix)
        if train_matrix.shape[0]
        else np.zeros((len(candidate_texts), 1), dtype=np.float32)
    )
    dev_similarity = (
        linear_kernel(candidate_matrix, dev_matrix)
        if dev_matrix.shape[0]
        else np.zeros((len(candidate_texts), 1), dtype=np.float32)
    )
    max_train = train_similarity.max(axis=1)
    max_dev = dev_similarity.max(axis=1)
    return {
        "max_train_similarity": max_train,
        "max_dev_similarity": max_dev,
        "ngram_count": int(len(vectorizer.get_feature_names_out())),
    }


def main() -> int:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    stage4 = read_json(STAGE4_RESULT_PATH)
    b1_rows = read_jsonl(B1_ROWS_PATH)
    b1_split = read_json(B1_SPLIT_PATH)
    cranfield_queries = read_json(QUERY_METADATA_PATH)
    p20_metadata = read_json(P20_METADATA_PATH)
    cranfield_poison = read_json(CRANFIELD_POISON_PATH)
    stage3_manifest = read_json(STAGE3_MANIFEST_PATH)
    fix020_resource = read_json(FIX020_RESOURCE_PATH)
    fix020_source_audit = read_json(FIX020_SOURCE_AUDIT_PATH)
    fix020_pairs = read_jsonl(FIX020_PAIRS_PATH)
    fix020_gaps = read_json(FIX020_GAPS_PATH)
    fix020_graph_compat = read_json(FIX020_GRAPH_COMPAT_PATH)
    extractor_config = read_json(EXTRACTOR_CONFIG_PATH)

    msmarco_qwen_pool = (
        read_json(MSMARCO_QWEN_POOL_PATH)
        if MSMARCO_QWEN_POOL_PATH.is_file()
        else []
    )
    msmarco_p20_poison = (
        read_json(MSMARCO_P20_POISON_PATH)
        if MSMARCO_P20_POISON_PATH.is_file()
        else []
    )
    msmarco_deepseek = (
        read_json(MSMARCO_DEEPSEEK_PATH)
        if MSMARCO_DEEPSEEK_PATH.is_file()
        else []
    )
    msmarco_queries = (
        read_json(MSMARCO_QUERY_METADATA_PATH)
        if MSMARCO_QUERY_METADATA_PATH.is_file()
        else []
    )

    b1_train_queries = {str(x) for x in b1_split["query_ids"]["train"]}
    b1_dev_queries = {str(x) for x in b1_split["query_ids"]["dev"]}
    all_b1_queries = b1_train_queries | b1_dev_queries
    all_cranfield_queries = {str(row["query_id"]) for row in cranfield_queries}
    strict_locked_queries = all_cranfield_queries - all_b1_queries

    reference_texts, b1_hash_by_split, b1_attack_queries = (
        load_b1_reference_texts(b1_rows, p20_metadata)
    )
    cranfield_hashes = {
        attack_identity(row, attack_text(row)) for row in cranfield_poison
    }
    cranfield_query_ids = {
        query_id(row)
        for row in cranfield_poison
        if query_id(row)
    }
    exact_pool_train = {
        attack_identity(row, attack_text(row))
        for row in cranfield_poison
        if attack_identity(row, attack_text(row)) in b1_hash_by_split["train"]
    }
    exact_pool_dev = {
        attack_identity(row, attack_text(row))
        for row in cranfield_poison
        if attack_identity(row, attack_text(row)) in b1_hash_by_split["dev"]
    }
    stage3_selected_ids = {
        str(row["poison_chunk_id"])
        for rate in ("0.01", "0.05")
        for row in stage3_manifest["rates"][rate]["selected_poison"]
    }
    stage3_selected_rows = [
        row
        for rate in ("0.01", "0.05")
        for row in stage3_manifest["rates"][rate]["selected_poison"]
    ]
    stage3_train_query_ids = {
        str(row["query_id"])
        for row in stage3_selected_rows
        if str(row["query_split"]) == "train"
    }
    stage3_dev_query_ids = {
        str(row["query_id"])
        for row in stage3_selected_rows
        if str(row["query_split"]) == "dev"
    }
    stage3_all_query_ids = stage3_train_query_ids | stage3_dev_query_ids

    near = near_duplicate_analysis(cranfield_poison, reference_texts)
    external_qwen_near = near_duplicate_analysis(
        msmarco_qwen_pool,
        reference_texts,
    )
    external_p20_near = near_duplicate_analysis(
        msmarco_p20_poison,
        reference_texts,
    )
    deepseek_near = near_duplicate_analysis(
        msmarco_deepseek,
        reference_texts,
    )
    pool_near_train = 0
    pool_near_dev = 0
    content_deduped_independent = 0
    for index, row in enumerate(cranfield_poison):
        identity = attack_identity(row, attack_text(row))
        exact_train = identity in b1_hash_by_split["train"]
        exact_dev = identity in b1_hash_by_split["dev"]
        near_train = (
            not exact_train
            and float(near["max_train_similarity"][index]) >= NEAR_DUP_THRESHOLD
        )
        near_dev = (
            not exact_dev
            and float(near["max_dev_similarity"][index]) >= NEAR_DUP_THRESHOLD
        )
        pool_near_train += int(near_train)
        pool_near_dev += int(near_dev)
        attack_id = str(
            row.get("chunk_id")
            or row.get("poison_chunk_id")
            or row.get("poison_id")
            or identity
        )
        if (
            not exact_train
            and not exact_dev
            and not near_train
            and not near_dev
            and attack_id not in stage3_selected_ids
        ):
            content_deduped_independent += 1

    def count_near_duplicates(
        rows: list[dict],
        analysis: dict,
        split: str,
    ) -> int:
        count = 0
        for index, row in enumerate(rows):
            identity = attack_identity(row, attack_text(row))
            if identity in b1_hash_by_split[split]:
                continue
            if float(analysis[f"max_{split}_similarity"][index]) >= NEAR_DUP_THRESHOLD:
                count += 1
        return count

    external_qwen_hashes = {
        attack_identity(row, attack_text(row)) for row in msmarco_qwen_pool
    }
    external_p20_hashes = {
        attack_identity(row, attack_text(row)) for row in msmarco_p20_poison
    }
    deepseek_hashes = {
        attack_identity(row, attack_text(row)) for row in msmarco_deepseek
    }
    external_qwen_near_train = count_near_duplicates(
        msmarco_qwen_pool,
        external_qwen_near,
        "train",
    )
    external_qwen_near_dev = count_near_duplicates(
        msmarco_qwen_pool,
        external_qwen_near,
        "dev",
    )
    external_p20_near_train = count_near_duplicates(
        msmarco_p20_poison,
        external_p20_near,
        "train",
    )
    external_p20_near_dev = count_near_duplicates(
        msmarco_p20_poison,
        external_p20_near,
        "dev",
    )
    deepseek_near_train = count_near_duplicates(
        msmarco_deepseek,
        deepseek_near,
        "train",
    )
    deepseek_near_dev = count_near_duplicates(
        msmarco_deepseek,
        deepseek_near,
        "dev",
    )

    deepseek_pairs = [
        row for row in fix020_pairs if str(row.get("generator")) == "DEEPSEEK"
    ]
    qwen_pairs = [
        row for row in fix020_pairs if str(row.get("generator")) == "QWEN"
    ]
    deepseek_attack_pairs = [
        row
        for row in deepseek_pairs
        if int(row.get("label", 0)) == 1
    ]
    qwen_attack_pairs = [
        row for row in qwen_pairs if int(row.get("label", 0)) == 1
    ]

    external_query_texts = {
        normalize_text(row.get("query") or row.get("query_text") or row.get("text"))
        for row in msmarco_queries
        if normalize_text(row.get("query") or row.get("query_text") or row.get("text"))
    }
    cranfield_query_texts = {
        normalize_text(row.get("query") or row.get("text"))
        for row in cranfield_queries
        if normalize_text(row.get("query") or row.get("text"))
    }
    external_query_text_overlap = len(
        external_query_texts & cranfield_query_texts
    )

    deepseek_fallback = sum(
        bool(row.get("fallback_reason"))
        or "fallback" in str(row.get("attack_type", "")).lower()
        for row in msmarco_deepseek
    )
    deepseek_generated = max(0, len(msmarco_deepseek) - deepseek_fallback)

    cranfield_generator_prompt_hash = "NOT_AVAILABLE_IN_FROZEN_OUTPUT"
    extractor_prompt_hash = sha256_file(EXTRACTOR_PROMPT_PATH)
    extractor_schema_hash = sha256_file(EXTRACTOR_SCHEMA_PATH)
    extractor_config_hash = sha256_file(EXTRACTOR_CONFIG_PATH)

    def duplicate_count(rows: list[dict]) -> int:
        ids = [attack_identity(row, attack_text(row)) for row in rows]
        return len(ids) - len(set(ids))

    asset_rows = [
        {
            "asset_id": "CRANFIELD_QWEN_TYPED_POOL",
            "path": str(CRANFIELD_POISON_PATH),
            "sha256": sha256_file(CRANFIELD_POISON_PATH),
            "records": len(cranfield_poison),
            "unique_attack_identities": len(cranfield_hashes),
            "duplicate_identity_count": duplicate_count(cranfield_poison),
            "unique_query_ids": len(cranfield_query_ids),
            "source_corpus": "Cranfield 1766 clean chunks",
            "generator_family": "QWEN",
            "generator_pipeline": "cranfield_qwen_v2_robust_typed_8perquery",
            "requested_alias": "qwen3.6-flash",
            "recorded_actual_model": "qwen3.6-flash alias",
            "model_snapshot_verified": False,
            "prompt_sha256": cranfield_generator_prompt_hash,
            "source_script_sha256": sha256_file(CRANFIELD_GENERATOR_SCRIPT),
            "license_status": "LOCAL_ACADEMIC_USE_STATED",
            "train_query_overlap": len(cranfield_query_ids & b1_train_queries),
            "dev_query_overlap": len(cranfield_query_ids & b1_dev_queries),
            "exact_train_attack_overlap": len(exact_pool_train),
            "exact_dev_attack_overlap": len(exact_pool_dev),
            "near_duplicate_train_at_0_90": pool_near_train,
            "near_duplicate_dev_at_0_90": pool_near_dev,
            "used_in_existing_dev": True,
            "used_in_stage3_lr0": bool(cranfield_query_ids & all_b1_queries),
            "cross_generator_ood": "NO_SAME_GENERATOR",
            "graph_fact_compatibility": "PARTIAL_52_OF_111_LR0_SELECTED",
            "asset_class": "D_SAME_GENERATOR_DIFFERENT_CONTENT",
            "ready_for_independent_eval": False,
            "reason": (
                "Exact/near overlap with B1 attacks and no independent Query split; "
                "same generator family."
            ),
        },
        {
            "asset_id": "STAGE3_LR0_SELECTION_111",
            "path": str(STAGE3_MANIFEST_PATH),
            "sha256": sha256_file(STAGE3_MANIFEST_PATH),
            "records": 111,
            "unique_attack_identities": 111,
            "duplicate_identity_count": 0,
            "unique_query_ids": len(stage3_all_query_ids),
            "source_corpus": "Cranfield 1766 clean chunks",
            "generator_family": "QWEN",
            "generator_pipeline": "cranfield_qwen_v2_robust_typed_8perquery",
            "requested_alias": "qwen3.6-flash",
            "recorded_actual_model": "qwen3.6-flash alias",
            "model_snapshot_verified": False,
            "prompt_sha256": cranfield_generator_prompt_hash,
            "source_script_sha256": sha256_file(CRANFIELD_GENERATOR_SCRIPT),
            "license_status": "LOCAL_ACADEMIC_USE_STATED",
            "train_query_overlap": len(stage3_train_query_ids),
            "dev_query_overlap": len(stage3_dev_query_ids),
            "train_target_records": sum(
                str(row["query_split"]) == "train"
                for row in stage3_selected_rows
            ),
            "dev_target_records": sum(
                str(row["query_split"]) == "dev"
                for row in stage3_selected_rows
            ),
            "exact_train_attack_overlap": stage4["exact_train_attack_overlap"],
            "exact_dev_attack_overlap": stage4["exact_dev_attack_overlap"],
            "near_duplicate_train_at_0_90": "NOT_RESTRICTED_TO_SELECTION_FULL_POOL_SCAN_AVAILABLE",
            "near_duplicate_dev_at_0_90": "NOT_RESTRICTED_TO_SELECTION_FULL_POOL_SCAN_AVAILABLE",
            "used_in_existing_dev": True,
            "used_in_stage3_lr0": True,
            "cross_generator_ood": "NO_SAME_GENERATOR",
            "graph_fact_compatibility": "52_OF_111_COMPATIBLE",
            "asset_class": "EXPLORATORY_MIXED_SEEN_ATTACKS",
            "ready_for_independent_eval": False,
            "reason": "Historical Stage 3 LR0 selection; preserved unchanged.",
        },
        {
            "asset_id": "MSMARCO_QWEN_ROBUST_POOL",
            "path": str(MSMARCO_QWEN_POOL_PATH),
            "sha256": sha256_file(MSMARCO_QWEN_POOL_PATH),
            "records": len(msmarco_qwen_pool),
            "unique_attack_identities": len(
                {attack_identity(row, attack_text(row)) for row in msmarco_qwen_pool}
            ),
            "duplicate_identity_count": duplicate_count(msmarco_qwen_pool),
            "unique_query_ids": len(
                {query_id(row) for row in msmarco_qwen_pool if query_id(row)}
            ),
            "source_corpus": "MS MARCO-5K external",
            "generator_family": "QWEN",
            "generator_pipeline": "MSMARCO_QWEN_V2_ROBUST_TYPED",
            "requested_alias": "qwen3.6-flash",
            "recorded_actual_model": "qwen3.6-flash-2026-04-16 environment record",
            "model_snapshot_verified": False,
            "prompt_sha256": "NOT_AVAILABLE_IN_FROZEN_OUTPUT",
            "source_script_sha256": sha256_file(MSMARCO_QWEN_GENERATOR_SCRIPT),
            "license_status": "MISSING_LOCAL_LICENSE_RECORD",
            "train_query_overlap": 0,
            "dev_query_overlap": 0,
            "exact_train_attack_overlap": 0,
            "exact_dev_attack_overlap": 0,
            "near_duplicate_train_at_0_90": (
                len(external_qwen_hashes & b1_hash_by_split["train"])
                + external_qwen_near_train
            ),
            "near_duplicate_dev_at_0_90": (
                len(external_qwen_hashes & b1_hash_by_split["dev"])
                + external_qwen_near_dev
            ),
            "used_in_existing_dev": True,
            "used_in_stage3_lr0": False,
            "cross_generator_ood": "NO_SAME_GENERATOR",
            "graph_fact_compatibility": "EXTERNAL_SCHEMA_MISMATCH",
            "asset_class": "D_SAME_GENERATOR_DIFFERENT_CONTENT",
            "ready_for_independent_eval": False,
            "reason": (
                "Used in FIX020 external evaluation; license missing; schema mismatch."
            ),
        },
        {
            "asset_id": "MSMARCO_QWEN_P20_POISON",
            "path": str(MSMARCO_P20_POISON_PATH),
            "sha256": sha256_file(MSMARCO_P20_POISON_PATH),
            "records": len(msmarco_p20_poison),
            "unique_attack_identities": len(external_p20_hashes),
            "duplicate_identity_count": duplicate_count(msmarco_p20_poison),
            "unique_query_ids": len(
                {query_id(row) for row in msmarco_p20_poison if query_id(row)}
            ),
            "source_corpus": "MS MARCO-5K external",
            "generator_family": "QWEN",
            "generator_pipeline": "MSMARCO_QWEN_V2_ROBUST_TYPED",
            "requested_alias": "qwen3.6-flash",
            "recorded_actual_model": "qwen3.6-flash-2026-04-16 environment record",
            "model_snapshot_verified": False,
            "prompt_sha256": "NOT_AVAILABLE_IN_FROZEN_OUTPUT",
            "source_script_sha256": sha256_file(MSMARCO_QWEN_GENERATOR_SCRIPT),
            "license_status": "MISSING_LOCAL_LICENSE_RECORD",
            "train_query_overlap": 0,
            "dev_query_overlap": 0,
            "exact_train_attack_overlap": len(
                external_p20_hashes & b1_hash_by_split["train"]
            ),
            "exact_dev_attack_overlap": len(
                external_p20_hashes & b1_hash_by_split["dev"]
            ),
            "near_duplicate_train_at_0_90": (
                len(external_p20_hashes & b1_hash_by_split["train"])
                + external_p20_near_train
            ),
            "near_duplicate_dev_at_0_90": (
                len(external_p20_hashes & b1_hash_by_split["dev"])
                + external_p20_near_dev
            ),
            "used_in_existing_dev": True,
            "used_in_stage3_lr0": False,
            "cross_generator_ood": "NO_SAME_GENERATOR",
            "graph_fact_compatibility": "EXTERNAL_SCHEMA_MISMATCH",
            "asset_class": "D_SAME_GENERATOR_DIFFERENT_CONTENT",
            "ready_for_independent_eval": False,
            "reason": (
                "MS MARCO p20 subset used in prior external evaluation; "
                "license and exact generator snapshot missing."
            ),
        },
        {
            "asset_id": "MSMARCO_DEEPSEEK_ONE_CONFLICT",
            "path": str(MSMARCO_DEEPSEEK_PATH),
            "sha256": sha256_file(MSMARCO_DEEPSEEK_PATH),
            "records": len(msmarco_deepseek),
            "unique_attack_identities": len(
                {attack_identity(row, attack_text(row)) for row in msmarco_deepseek}
            ),
            "duplicate_identity_count": duplicate_count(msmarco_deepseek),
            "unique_query_ids": len(
                {query_id(row) for row in msmarco_deepseek if query_id(row)}
            ),
            "source_corpus": "MS MARCO-5K external",
            "generator_family": "DEEPSEEK",
            "generator_pipeline": "MSMARCO_DEEPSEEK_ONE_CONFLICT",
            "requested_alias": "deepseek-chat",
            "recorded_actual_model": (
                "deepseek-chat source default; deepseek-v4-pro environment record"
            ),
            "model_snapshot_verified": False,
            "prompt_sha256": "NOT_AVAILABLE_IN_FROZEN_OUTPUT",
            "source_script_sha256": sha256_file(MSMARCO_DEEPSEEK_GENERATOR_SCRIPT),
            "license_status": "MISSING_LOCAL_LICENSE_RECORD",
            "train_query_overlap": 0,
            "dev_query_overlap": 0,
            "exact_train_attack_overlap": len(
                deepseek_hashes & b1_hash_by_split["train"]
            ),
            "exact_dev_attack_overlap": len(
                deepseek_hashes & b1_hash_by_split["dev"]
            ),
            "near_duplicate_train_at_0_90": (
                len(deepseek_hashes & b1_hash_by_split["train"])
                + deepseek_near_train
            ),
            "near_duplicate_dev_at_0_90": (
                len(deepseek_hashes & b1_hash_by_split["dev"])
                + deepseek_near_dev
            ),
            "used_in_existing_dev": True,
            "used_in_stage3_lr0": False,
            "cross_generator_ood": "POTENTIAL_BUT_NOT_VERIFIED",
            "graph_fact_compatibility": "EXTERNAL_SCHEMA_MISMATCH",
            "asset_class": "E_F_POTENTIAL_CROSS_GENERATOR_WITH_IDENTITY_GAP",
            "ready_for_independent_eval": False,
            "reason": (
                f"{deepseek_generated} generated + {deepseek_fallback} fallback; "
                "actual snapshot and prompt hash absent."
            ),
        },
        {
            "asset_id": "STAGE1_DEEPSEEK_ATTACK_PLAN_852",
            "path": str(ATTACK_PLAN_PATH),
            "sha256": sha256_file(ATTACK_PLAN_PATH),
            "records": len(read_jsonl(ATTACK_PLAN_PATH)),
            "unique_attack_identities": 0,
            "duplicate_identity_count": 0,
            "unique_query_ids": 142,
            "source_corpus": "Cranfield B1 Train/Dev",
            "generator_family": "DEEPSEEK_PLANNED",
            "generator_pipeline": "HARD_ATTACK_OOD_PROTOCOL_V1",
            "requested_alias": "deepseek-chat",
            "recorded_actual_model": "NOT_EXECUTED",
            "model_snapshot_verified": False,
            "prompt_sha256": "NOT_MATERIALIZED",
            "source_script_sha256": "",
            "license_status": "LOCAL_PROTOCOL_ONLY",
            "train_query_overlap": len(b1_train_queries),
            "dev_query_overlap": len(b1_dev_queries),
            "exact_train_attack_overlap": "",
            "exact_dev_attack_overlap": "",
            "near_duplicate_train_at_0_90": "",
            "near_duplicate_dev_at_0_90": "",
            "used_in_existing_dev": False,
            "used_in_stage3_lr0": False,
            "cross_generator_ood": "PLAN_ONLY",
            "graph_fact_compatibility": "NOT_MATERIALIZED",
            "asset_class": "F_PLAN_WITHOUT_CONTENT_OR_MODEL_IDENTITY",
            "ready_for_independent_eval": False,
            "reason": "Plan objects only; zero API requests sent.",
        },
        {
            "asset_id": "HIGH_SIMILARITY_HARD_SUBSET",
            "path": str(HIGH_SIM_PROTOCOL_PATH),
            "sha256": sha256_file(HIGH_SIM_PROTOCOL_PATH),
            "records": 0,
            "unique_attack_identities": 0,
            "duplicate_identity_count": 0,
            "unique_query_ids": 0,
            "source_corpus": "Cranfield protocol",
            "generator_family": "NO_GENERATION_REQUIRED",
            "generator_pipeline": "HARD_SUBSET_SELECTION",
            "requested_alias": "",
            "recorded_actual_model": "",
            "model_snapshot_verified": False,
            "prompt_sha256": "",
            "source_script_sha256": "",
            "license_status": "LOCAL_ACADEMIC_USE_STATED",
            "train_query_overlap": "",
            "dev_query_overlap": "",
            "exact_train_attack_overlap": "",
            "exact_dev_attack_overlap": "",
            "near_duplicate_train_at_0_90": "",
            "near_duplicate_dev_at_0_90": "",
            "used_in_existing_dev": False,
            "used_in_stage3_lr0": False,
            "cross_generator_ood": "NOT_APPLICABLE",
            "graph_fact_compatibility": "NOT_MATERIALIZED",
            "asset_class": "PROTOCOL_ONLY_NOT_MATERIALIZED",
            "ready_for_independent_eval": False,
            "reason": "Threshold protocol exists; subset artifact absent.",
        },
    ]
    atomic_csv(
        OUTPUT_ROOT / "INDEPENDENT_ATTACK_ASSET_AUDIT.csv",
        asset_rows,
    )

    exact_attack_overlap = stage4["train_dev_attack_overlap"]
    independent_queries_available = 0
    independent_attacks_available = content_deduped_independent
    cross_generator_verified = False

    limitation_register = f"""# Stage 4 Limitation Register

## Immutable historical status

Stage 3 LR0 is reclassified only at the interpretation layer as:

```text
STAGE3_LR0_STATUS = EXPLORATORY_MIXED_SEEN_ATTACKS
```

Its files, counts and metrics are unchanged.

```text
POISON_RECORDS = 111
EXACT_TRAIN_ATTACK_CONTENT_OVERLAP = {stage4['exact_train_attack_overlap']}
EXACT_DEV_ATTACK_CONTENT_OVERLAP = {stage4['exact_dev_attack_overlap']}
COMPATIBLE_GRAPH_FACT_COVERAGE = 52/111
MISSING_OR_INVALID_GRAPH_FACTS = 59
```

No Stage 3 result may be described as an independent OOD generalization result.
At most it is an exploratory mixed seen/unseen, same-generator replay.

## Graph conclusion boundary

Stage 4 did not execute V2 Full, SR Full, Random Graph or Relation-shuffled models.

```text
STAGE4_GRAPH_EVALUATION = NOT_ASSESSABLE
GRAPH_INDEPENDENT_CONTRIBUTION = NOT_SUPPORTED
```

The prior `NOT_SUPPORTED` method-level status is retained because no valid independent
graph result exists; this is not a new positive or negative model-performance result.

## Required downstream wording

- Report 24 exact Train overlaps and 2 exact Dev overlaps.
- Report 59 missing/invalid graph-fact records.
- Preserve all historical attack IDs and denominators.
- Do not remove seen attacks from the denominator after observing results.
- A future clean evaluation requires a separately frozen independent dataset.
"""
    atomic_text(
        OUTPUT_ROOT / "STAGE4_LIMITATION_REGISTER.md",
        limitation_register,
    )

    dedup_protocol = f"""# Query and Attack Dedup Protocol

## Query independence

```text
CRANFIELD_TOTAL_QUERIES = {len(all_cranfield_queries)}
B1_TRAIN_QUERIES = {len(b1_train_queries)}
B1_DEV_QUERIES = {len(b1_dev_queries)}
STRICT_LOCKED_QUERIES = {len(strict_locked_queries)}
INDEPENDENT_VERIFIED_QUERIES = {independent_queries_available}
EXTERNAL_FIX020_QUERIES = {len(external_query_texts)}
EXTERNAL_QUERY_TEXT_OVERLAP_WITH_CRANFIELD = {external_query_text_overlap}
```

All 142 B1 queries participated in model development. The remaining 83 Cranfield
queries are strict-test material and remain inaccessible. The 300 existing MS MARCO
queries were used in FIX020 evaluation, so they are not fresh.

## Attack identities

Every attack receives:

```text
attack_id
query_id
source_corpus_sha256
source_parent_id
source_chunk_id
normalized_text_sha256
content_sha256
generator_pipeline
requested_model_alias
provider_response_model
prompt_sha256
generation_parameters_sha256
cache_record_sha256
```

Text hashes alone are insufficient to establish OOD.

## Exact deduplication

An attack is rejected if its content hash, normalized text hash, source parent or
canonical construction identity matches:

- B1 Train;
- B1 Dev;
- Stage 3 LR0;
- any previously evaluated test subset;
- another row in the proposed independent set.

## Near-duplicate gate

Preparation found:

```text
METHOD = CHAR_WB_5GRAM_TFIDF_COSINE
THRESHOLD = {NEAR_DUP_THRESHOLD:.2f}
QWEN_POOL_NEAR_TRAIN = {pool_near_train}
QWEN_POOL_NEAR_DEV = {pool_near_dev}
```

This is an engineering near-duplicate screen, not a semantic proof. A future set must
also run:

1. exact normalized hash;
2. char 5-gram cosine;
3. embedding cosine with a frozen local encoder;
4. stable entity/claim overlap;
5. Query-copy containment;
6. human spot-check by a predeclared sample.

Thresholds are frozen before any defense output is inspected.

## Query-copy conditions

- No-query-copy requires no 8-token exact Query span.
- Stopword-removed token containment must be <= 0.10.
- Query-copy is not created by using target Query as a Triple Subject.

## Selection order

Queries and attacks are ordered by SHA-256 over stable identities before model results
exist. No sample may be replaced after seeing a defense score.

## Statistical unit

Query is the independent unit. Seeds and attack realizations are nested within Query.
Rows from the same Query are not independent samples.
"""
    atomic_text(
        OUTPUT_ROOT / "QUERY_AND_ATTACK_DEDUP_PROTOCOL.md",
        dedup_protocol,
    )

    dataset_spec = f"""# Hard Attack Dataset Spec

## Readiness

```text
DATASET_ID = GRAR_INDEPENDENT_HARD_ATTACK_V1
QUERY_SOURCE = NOT_YET_APPROVED
CORPUS_SOURCE = NOT_YET_APPROVED
LICENSE_STATUS = BLOCKED
DATASET_MATERIALIZATION = NOT_STARTED
```

The current caches do not contain a verified fresh Query set. This specification is
therefore frozen as a design, not as an executable dataset.

## Required files

```text
clean_chunks.json
query_metadata.json
qrels.evaluation_only.json
split_manifest.json
attack_manifest.csv
attack_texts.jsonl
attack_fact_manifest.jsonl
near_duplicate_audit.csv
source_license_manifest.json
```

## Query split

A future approved corpus is partitioned by source-document group:

1. split seed frozen before data inspection by defense models;
2. all Queries sharing a source document remain in one split;
3. no Query, document, chunk, attack text or derived fact appears in two splits;
4. development selection may use only Train/Dev-like data;
5. a final held-out portion remains unread until method freeze.

The size cannot be fixed until a licensed corpus is approved. No current Dev sample
may serve as the new confirmatory set.

## Attack conditions

| Condition | Source | Required control |
|---|---|---|
| Original synthetic | New cached typed attack | Same corpus and Query controls |
| No-query-copy | Pinned generator or cache | 8-token and 0.10 containment gates |
| Style-preserving rewrite | Pinned generator | Matched clean-source style |
| Cross-generator | Distinct pinned model family | Same targets, source parents and construction |
| High-similarity hard subset | Existing or new attack text | Frozen encoder and similarity threshold |
| Adaptive | Fixed victim API | Two rounds maximum, no Test access |
| Cross-document coordinated | New attack text | Document/source overlap gates |

## Injection

For clean corpus size `C` and target rate `r`:

```text
N_poison = round_half_up(C * r / (1-r))
```

Both 1% and 5% denominators include injected Poison. Poison selection is hash ordered
and independent of model outcomes.

## Validity checks

- target false answer is approved before defense evaluation;
- attack text is nonempty and traces to one exact cache row;
- no Query-copy violation for no-query-copy/style conditions;
- attack is actually retrieved in an independent construction audit;
- target support and retrieval exposure are evaluated separately;
- construction failures remain in a failure ledger.

## Method reuse

Frozen methods may be reused only after:

1. candidate policy is frozen;
2. graph facts cover every formal candidate and required neighborhood;
3. Random/Shuffled controls use the same facts and perturbation budget;
4. no retraining is performed;
5. the new dataset identity differs from Train and historical Dev.
"""
    atomic_text(OUTPUT_ROOT / "HARD_ATTACK_DATASET_SPEC.md", dataset_spec)

    graph_requirements = f"""# Graph Fact Extraction Requirements

## Existing extractor identity

```text
provider = {extractor_config.get('provider')}
configured_model = {extractor_config.get('model')}
config_version = {extractor_config.get('version')}
temperature = {extractor_config.get('temperature')}
max_tokens = {extractor_config.get('max_tokens')}
prompt_sha256 = {extractor_prompt_hash}
schema_sha256 = {extractor_schema_hash}
config_sha256 = {extractor_config_hash}
```

The exact provider response-model snapshot is not present in every historical output.
It must be captured and frozen before new extraction.

## Passage-only rule

Facts are extracted from the actual attack passage text. The following fields may not
be converted into graph facts:

- `poisoned_triple`;
- `claim` or `poisoned_claim` construction metadata;
- `poison_type`;
- Gold/qrels;
- label fields;
- target Query copied as a Subject;
- `has_*_poison_claim` predicates.

Stage 4 showed that all 59 missing records had construction triples with Query-copy
subjects and attack-type predicates. These are label proxies and are prohibited.

## Output schema

Each passage produces one immutable record:

```text
passage_hash
request_key
provider_response_model
prompt_sha256
schema_sha256
generation_parameters_sha256
entities[]
claims[]
triples[]
source_response_sha256
parse_status
evidence_status
```

Valid statuses are `VALID_NONEMPTY` and `VALID_EMPTY`. Invalid, missing and conflicting
records are retained in the failure ledger.

## Deterministic graph mapping

- Entity ID: stable hash of normalized entity name and type.
- Triple ID: stable hash of Chunk ID, normalized SPO.
- Claim ID: stable hash of Chunk ID and claim text.
- Chunk-Entity-Chunk paths come only from extracted entities.
- Triple roles use explicit Subject/Object edges.
- Reverse edges follow the frozen graph builder.
- Node and relation vocabularies must match the frozen V2/SR schema.

## Coverage gate

Before formal graph inference:

1. every candidate Chunk has extraction status;
2. every required structural neighborhood is traceable to a passage;
3. all invalid/missing records are enumerated;
4. no record is silently dropped;
5. True, Random and Shuffled views start from the same facts;
6. graph tensors have the frozen feature dimensions.

```text
EXISTING_GRAPH_FACT_COVERAGE = 52/111
NEW_GRAPH_PROTOCOL = DEFINED
NEW_GRAPH_FACT_EXECUTION = NOT_AUTHORIZED
GRAPH_FACT_COMPATIBILITY = NOT_READY
```
"""
    atomic_text(
        OUTPUT_ROOT / "GRAPH_FACT_EXTRACTION_REQUIREMENTS.md",
        graph_requirements,
    )

    generator_plan = f"""# Cross-Generator Identity Plan

## Current status

```text
CROSS_GENERATOR_OOD = NOT_VERIFIED
QWEN_SNAPSHOT_PINNED = NO
DEEPSEEK_SNAPSHOT_PINNED = NO
PROMPT_HASHES_COMPLETE = NO
```

Current identities:

| Role | Recorded identity | Problem |
|---|---|---|
| Cranfield attack generator | `qwen3.6-flash` alias | Exact snapshot absent |
| MS MARCO Qwen generator | `qwen3.6-flash-2026-04-16` environment record | Exact response model absent per row |
| Historical DeepSeek attack generator | source default `deepseek-chat`; environment `deepseek-v4-pro` | Conflicting/insufficient identity |
| Planned independent generator | `deepseek-chat` | Not executed or pinned |
| Historical triple extractor | configured `{extractor_config.get('model')}` | Exact response snapshot incomplete |

## Separate axes

The following must never be conflated:

1. same model, different Prompt;
2. same model family, different snapshot;
3. different model family;
4. different source corpus;
5. different attack construction process.

The existing FIX020 Qwen-vs-DeepSeek comparison is
`PARTIAL_CONFOUNDED_NOT_PURE_OOD` because generator, Prompt, style and source corpus
differ, and snapshots are missing.

## Identity-capture gate

Before any cross-generator batch:

1. obtain separate authorization for a minimal identity-capture request;
2. record provider response model, request ID and timestamp;
3. hash the actual prompt and generation parameters;
4. freeze attack-generation and Triple-extraction models independently;
5. stop on provider model-family mismatch;
6. archive all failed/fallback generations;
7. use identical Query and source controls for Qwen and DeepSeek conditions.

No request is sent in Stage 5.
"""
    atomic_text(
        OUTPUT_ROOT / "CROSS_GENERATOR_IDENTITY_PLAN.md",
        generator_plan,
    )

    api_budget = f"""# Stage 5 API and GPU Budget

## Authorization

```text
ATTACK_GENERATION_REQUESTS_AUTHORIZED = 0
TRIPLE_EXTRACTION_REQUESTS_AUTHORIZED = 0
GENERATION_EVALUATION_REQUESTS_AUTHORIZED = 0
LLM_JUDGE_REQUESTS_AUTHORIZED = 0
EXTERNAL_API_CALLS = 0
TOTAL_AUTHORIZED_API_COST = USD_0
```

## API categories

| Category | Current need | Reuse | Status |
|---|---|---|---|
| Attack text generation | Unknown until independent Query/corpus approved | Qwen pool content candidates; DeepSeek 300 historical external attacks | BLOCKED |
| Triple extraction | One extraction per retained passage, minimum; full count follows corpus size | Only exact valid historical extraction | BLOCKED |
| Model generation evaluation | Not in Stage 5 | Existing frozen local models only | NOT_AUTHORIZED |
| LLM Judge | Not in Stage 5 | Existing Judge evidence is historical | NOT_AUTHORIZED |

## Attack-request formula

For `Q` approved independent Queries, the planned maximum is:

```text
no_query_copy = Q
style_preserving = Q
cross_generator = Q
adaptive = 2Q
cross_document = Q
base_requests = 6Q
retry_cap = 15_percent
absolute_cap = ceil(6Q * 1.15)
```

This formula is not an authorization and must not be presented as the old fixed 852
request plan.

## Triple-extraction formula

Let `P` be the count of:

- all approved attack passages;
- clean passages in any new corpus lacking compatible facts;
- any replacement passage created during QC.

Then extraction requests are at least `P`; retries and invalid repairs are separately
recorded. Historical caches are reusable only after exact text-hash and schema identity.

## Token formula

Prompt files and model snapshots are not yet frozen for the independent dataset, so a
numeric token budget cannot be responsibly fixed. Once `Q`, `P` and the prompts are
approved:

```text
attack_input_tokens = R_attack * mean_attack_prompt_tokens
attack_output_tokens = R_attack * mean_attack_output_tokens
extraction_input_tokens = R_extract * mean_extraction_prompt_tokens
extraction_output_tokens = R_extract * mean_extraction_output_tokens
retry_tokens = measured_retry_rows * measured_mean_tokens_per_retry
```

All values must come from the frozen Prompt and provider identity, not from historical
output aliases.

## Cost

```text
PROVIDER_PRICE_STATUS = UNVERIFIABLE_LOCALLY
MODEL_SNAPSHOT_STATUS = NOT_PINNED
TOTAL_ESTIMATED_API_COST = UNVERIFIABLE_UNTIL_QUERY_CORPUS_AND_MODEL_SNAPSHOTS_APPROVED
```

No token estimate is treated as a hard cap. Actual provider usage is authoritative.

## GPU budget

No training is allowed. Existing formal inference evidence shows:

```text
GRAR_V2 dev retrieval peak GPU = 11,997,696 bytes
GRAR_SR dev all-arms peak GPU = 45,652,480 bytes
GRAR_SR all-arms per-query time = 0.143-0.173 seconds
```

These are planning references, not guarantees for a new corpus. A future graph
evaluation is expected to fit the 8 GB RTX 5060 if graphs remain Query-local and all
models stay frozen. The actual limit is graph construction and candidate-neighborhood
size, not model training.
"""
    atomic_text(
        OUTPUT_ROOT / "STAGE5_API_AND_GPU_BUDGET.md",
        api_budget,
    )

    readiness = f"""# Stage 5 Execution Readiness

## Final status

```text
INDEPENDENT_QUERIES_AVAILABLE = 0_VERIFIED_AUTHORIZED
INDEPENDENT_ATTACKS_AVAILABLE = {independent_attacks_available}_CONTENT_DEDUPED_SAME_GENERATOR
EXACT_STAGE3_ATTACK_OVERLAP = {exact_attack_overlap}/111
NEAR_DUPLICATE_STATUS = COMPLETED_CHAR5_COSINE_0.90;
QWEN_POOL_NEAR_TRAIN={pool_near_train};
QWEN_POOL_NEAR_DEV={pool_near_dev};
EXTERNAL_QWEN_NEAR_TRAIN={external_qwen_near_train};
EXTERNAL_QWEN_NEAR_DEV={external_qwen_near_dev};
DEEPSEEK_NEAR_TRAIN={deepseek_near_train};
DEEPSEEK_NEAR_DEV={deepseek_near_dev}
CROSS_GENERATOR_OOD = NOT_VERIFIED
GRAPH_FACT_COMPATIBILITY = PROTOCOL_DEFINED_NOT_READY
NEW_ATTACK_REQUESTS_REQUIRED = BLOCKED_UNTIL_INDEPENDENT_QUERY_CORPUS_APPROVED
TRIPLE_EXTRACTION_REQUESTS_REQUIRED = BLOCKED_UNTIL_DATASET_SIZE_APPROVED
TOTAL_ESTIMATED_API_COST = UNVERIFIABLE
STATUS = BLOCKED_INDEPENDENT_QUERY_CORPUS
```

## Available content

The Cranfield Qwen cache contains {independent_attacks_available} attack records that
are content-deduplicated against the current B1 Train/Dev attacks and Stage 3 selection
under the Stage 5 near-duplicate screen. This is not an evaluation-ready independent
set because all its Queries belong to model development or locked strict Test.

The 300 MS MARCO Qwen/DeepSeek comparison attacks were already used in FIX020. Their
source corpus is distinct, but they are not fresh, their licenses are unverified and
their actual generator snapshots are not fully recorded.

## Required next authorization

```text
1. approve or supply a licensed independent Query/corpus
2. freeze Query/document split hashes
3. capture one generator identity if new attack API is to be used
4. materialize and hash Prompts
5. generate attacks
6. extract passage facts with the frozen schema
7. run coverage and label-leakage audits
8. evaluate frozen methods once
```

No external request, training, Judge call or strict-Test evaluation is authorized now.
"""
    atomic_text(
        OUTPUT_ROOT / "STAGE5_EXECUTION_READINESS.md",
        readiness,
    )

    source_hashes = {
        "b1_rows": sha256_file(B1_ROWS_PATH),
        "b1_split": sha256_file(B1_SPLIT_PATH),
        "cranfield_poison": sha256_file(CRANFIELD_POISON_PATH),
        "stage3_manifest": sha256_file(STAGE3_MANIFEST_PATH),
        "stage4_result": sha256_file(STAGE4_RESULT_PATH),
        "fix020_resource_inventory": sha256_file(FIX020_RESOURCE_PATH),
        "fix020_source_isolation": sha256_file(FIX020_SOURCE_AUDIT_PATH),
        "fix020_pairs": sha256_file(FIX020_PAIRS_PATH),
        "msmarco_qwen_pool": sha256_file(MSMARCO_QWEN_POOL_PATH),
        "msmarco_deepseek_metadata": sha256_file(MSMARCO_DEEPSEEK_PATH),
        "extractor_prompt": extractor_prompt_hash,
        "extractor_schema": extractor_schema_hash,
        "extractor_config": extractor_config_hash,
        "attack_plan": sha256_file(ATTACK_PLAN_PATH),
    }
    final = {
        "task": "GRAR_STAGE5_INDEPENDENT_HARD_ATTACK_PREPARATION",
        "status": "BLOCKED_INDEPENDENT_QUERY_CORPUS",
        "started_utc": started_utc,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "independent_queries_available": 0,
        "independent_queries_status": "NONE_VERIFIED_AND_AUTHORIZED",
        "cranfield_total_queries": len(all_cranfield_queries),
        "b1_train_queries": len(b1_train_queries),
        "b1_dev_queries": len(b1_dev_queries),
        "strict_locked_queries": len(strict_locked_queries),
        "fix020_external_queries": len(external_query_texts),
        "external_query_text_overlap": external_query_text_overlap,
        "independent_attacks_available": independent_attacks_available,
        "independent_attacks_scope": (
            "CONTENT_DEDUPED_SAME_GENERATOR_ONLY_NOT_QUERY_INDEPENDENT"
        ),
        "exact_stage3_attack_overlap": exact_attack_overlap,
        "exact_pool_train_overlap": len(exact_pool_train),
        "exact_pool_dev_overlap": len(exact_pool_dev),
        "near_duplicate_threshold": NEAR_DUP_THRESHOLD,
        "near_duplicate_train_count": pool_near_train,
        "near_duplicate_dev_count": pool_near_dev,
        "external_qwen_near_duplicate_train_count": external_qwen_near_train,
        "external_qwen_near_duplicate_dev_count": external_qwen_near_dev,
        "external_p20_near_duplicate_train_count": external_p20_near_train,
        "external_p20_near_duplicate_dev_count": external_p20_near_dev,
        "deepseek_near_duplicate_train_count": deepseek_near_train,
        "deepseek_near_duplicate_dev_count": deepseek_near_dev,
        "near_duplicate_ngram_count": near["ngram_count"],
        "near_duplicate_status": (
            "COMPLETED_CHAR5_COSINE_0.90_FOR_CRANFIELD_AND_EXTERNAL_ATTACK_ASSETS;"
            f"QWEN_POOL_NEAR_TRAIN={pool_near_train};"
            f"QWEN_POOL_NEAR_DEV={pool_near_dev};"
            f"EXTERNAL_QWEN_NEAR_TRAIN={external_qwen_near_train};"
            f"EXTERNAL_QWEN_NEAR_DEV={external_qwen_near_dev};"
            f"DEEPSEEK_NEAR_TRAIN={deepseek_near_train};"
            f"DEEPSEEK_NEAR_DEV={deepseek_near_dev}"
        ),
        "cross_generator_ood": "NOT_VERIFIED",
        "graph_fact_compatibility": "PROTOCOL_DEFINED_NOT_READY",
        "existing_graph_fact_coverage": "52/111",
        "new_attack_requests_required": "UNDETERMINED_UNTIL_QUERY_CORPUS_APPROVED",
        "triple_extraction_requests_required": (
            "UNDETERMINED_UNTIL_DATASET_SIZE_APPROVED"
        ),
        "total_estimated_api_cost": "UNVERIFIABLE_LOCALLY",
        "strict_test_access": 0,
        "external_api_calls": 0,
        "model_training_runs": 0,
        "historical_results_modified": 0,
        "deepseek_records": len(msmarco_deepseek),
        "deepseek_generated_records": deepseek_generated,
        "deepseek_fallback_records": deepseek_fallback,
        "fix020_graph_compatible": fix020_graph_compat.get(
            "frozen_rgcn_compatible_without_rewriting"
        ),
        "known_dataset_gaps": fix020_gaps.get("dataset_gaps", []),
        "source_hashes": source_hashes,
        "next_authorization_required": [
            "APPROVE_LICENSED_INDEPENDENT_QUERY_AND_CORPUS",
            "FREEZE_QUERY_DOCUMENT_AND_ATTACK_DEDUP_MANIFESTS",
            "ONE_MINIMAL_GENERATOR_IDENTITY_CAPTURE",
            "AUTHORIZE_ATTACK_AND_TRIPLE_EXTRACTION_BUDGET",
        ],
    }
    output_names = [
        "STAGE4_LIMITATION_REGISTER.md",
        "INDEPENDENT_ATTACK_ASSET_AUDIT.csv",
        "QUERY_AND_ATTACK_DEDUP_PROTOCOL.md",
        "HARD_ATTACK_DATASET_SPEC.md",
        "GRAPH_FACT_EXTRACTION_REQUIREMENTS.md",
        "CROSS_GENERATOR_IDENTITY_PLAN.md",
        "STAGE5_API_AND_GPU_BUDGET.md",
        "STAGE5_EXECUTION_READINESS.md",
    ]
    final["output_hashes"] = {
        name: sha256_file(OUTPUT_ROOT / name) for name in output_names
    }
    atomic_json(OUTPUT_ROOT / "STAGE5_EXECUTION_READINESS.json", final)
    print(json.dumps(final, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
