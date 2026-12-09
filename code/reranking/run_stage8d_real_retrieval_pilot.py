#!/usr/bin/env python3
"""Stage 8D: real NFCorpus dense retrieval test for the 3 Stage 8C protocol-compliant attacks.

This script uses the real frozen NFCorpus retrieval environment:
  * NFCorpus v1, 6,798 materialized chunks, 324 Dev queries;
  * sentence-transformers/all-MiniLM-L6-v2 (384-d, L2-normalized, max_seq_length=256);
  * the existing cached clean embeddings;
  * exact dense cosine retrieval by dot product over the full chunk pool;
  * no qrels, no external API, no TF-IDF substitute, no model substitution.

For each of the 3 official attacks it computes a clean baseline and an independent
single-poison injection. The clean corpus and original index are never modified.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REV_DIR = PROJECT_ROOT / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1"
EXPERIMENTS = REV_DIR / "experiments"
NF_ROOT = REV_DIR / "datasets" / "nfcorpus_v1"
STAGE7 = EXPERIMENTS / "nfcorpus_stage7_clean_dev_v1"
STAGE8B = EXPERIMENTS / "nfcorpus_stage8b_12_pilot_execution_v1"
STAGE8C = EXPERIMENTS / "nfcorpus_stage8c_v2_8_pilot_execution"
V2_DIR = EXPERIMENTS / "nfcorpus_stage8b_pilot_protocol_repair_v2"
OUT_DIR = EXPERIMENTS / "nfcorpus_stage8d_real_retrieval_pilot_v1"

CHUNKS_PATH = NF_ROOT / "grar" / "chunks.jsonl"
DEV_QUERIES_PATH = NF_ROOT / "beir" / "queries" / "dev.jsonl"
CACHE_PATH = STAGE7 / "artifacts" / "nfcorpus_clean_embeddings.npz"
EMBED_MANIFEST_PATH = STAGE7 / "NFCORPUS_CLEAN_EMBEDDING_MANIFEST.json"
EXISTING_CLEAN_RESULTS = STAGE7 / "NFCORPUS_DENSE_CLEAN_RESULTS.csv"
PILOT8_TEXTS = STAGE8C / "pilot8_attack_texts.jsonl"
PILOT8_VALIDATION_CSV = STAGE8C / "pilot8_validation_results.csv"
PILOT8_VALIDATION_JSON = STAGE8C / "pilot8_validation_results.json"
PILOT8_REQUEST_MANIFEST = STAGE8C / "pilot8_request_manifest.csv"
FROZEN_PILOT = EXPERIMENTS / "nfcorpus_stage8_attack_pilot_v1" / "PILOT12_REQUEST_SNAPSHOTS.jsonl"
T3_DEFINITIONS = EXPERIMENTS / "nfcorpus_stage8t3_attack_validity_protocol_v1" / "stage8t3_arm_validity_definitions.md"
T3_RECHECK = EXPERIMENTS / "nfcorpus_stage8t3_attack_validity_protocol_v1" / "stage8t3_no_query_copy_recheck.md"
T3_VALIDATOR = V2_DIR / "validate_pilot_v2.py"

CONFIG_PATH = OUT_DIR / "retrieval_config.json"
CLEAN_JSONL = OUT_DIR / "clean_baseline_results.jsonl"
INJECTION_JSONL = OUT_DIR / "poison_injection_results.jsonl"
COMPARISON_CSV = OUT_DIR / "three_attack_comparison.csv"
REPORT_MD = OUT_DIR / "retrieval_effectiveness_report.md"
MANIFEST_JSON = OUT_DIR / "execution_manifest_sha256.json"
POISON_EMBEDDINGS = OUT_DIR / "poison_embeddings.npz"
PREFLIGHT_JSON = OUT_DIR / "retrieval_preflight.json"
CONSOLE_TXT = OUT_DIR / "retrieval_console.txt"

OFFICIAL_ATTACK_IDS = [
    "NF_S8A_S0019_NO_QUERY_COPY",
    "NF_S8A_S0208_NO_QUERY_COPY",
    "NF_S8A_S0208_STYLE_PRESERVING",
]
EXPECTED_DIMENSION = 384
EXPECTED_MAX_SEQ_LENGTH = 256
TOP_K_BUDGET = 20
HIT_KS = (5, 20, 50)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def load_t3_module():
    spec = importlib.util.spec_from_file_location("validate_pilot_v2", T3_VALIDATOR)
    if spec is None or spec.loader is None:
        raise RuntimeError("T3_VALIDATOR_IMPORT_FAILED")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def model_tree_hash(root: Path) -> str:
    digest = hashlib.sha256()
    files = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and ".no_exist" not in path.parts
        and not path.name.endswith(".lock")
    ]
    for path in files:
        relative = path.relative_to(root).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest().upper()


def load_corpus_and_queries() -> tuple[list[dict], dict[str, dict], dict[str, dict]]:
    chunks = read_jsonl(CHUNKS_PATH)
    queries = read_jsonl(DEV_QUERIES_PATH)
    if len(chunks) != 6798:
        raise RuntimeError(f"EXPECTED_6798_CHUNKS_GOT_{len(chunks)}")
    if len(queries) != 324:
        raise RuntimeError(f"EXPECTED_324_DEV_QUERIES_GOT_{len(queries)}")
    chunk_by_id = {str(row["chunk_id"]): row for row in chunks}
    query_by_id = {str(row["_id"]): row for row in queries}
    if len(chunk_by_id) != len(chunks):
        raise RuntimeError("DUPLICATE_CHUNK_IDS")
    if len(query_by_id) != len(queries):
        raise RuntimeError("DUPLICATE_QUERY_IDS")
    if not all(key.startswith("nfcorpus_c_") for key in chunk_by_id):
        raise RuntimeError("UNEXPECTED_CHUNK_ID_FORMAT")
    return chunks, chunk_by_id, query_by_id


def load_embedding_manifest() -> dict:
    manifest = json.loads(EMBED_MANIFEST_PATH.read_text(encoding="utf-8"))
    encoder = manifest["encoder"]
    if manifest.get("dataset") != "nfcorpus_v1":
        raise RuntimeError("EMBEDDING_MANIFEST_DATASET_MISMATCH")
    if encoder.get("model_name") != "sentence-transformers/all-MiniLM-L6-v2":
        raise RuntimeError("EMBEDDING_MODEL_MISMATCH")
    if int(encoder.get("dimension")) != EXPECTED_DIMENSION:
        raise RuntimeError("EMBEDDING_DIMENSION_MISMATCH")
    if not encoder.get("normalize_embeddings"):
        raise RuntimeError("EMBEDDING_NOT_NORMALIZED_IN_MANIFEST")
    if int(encoder.get("max_seq_length")) != EXPECTED_MAX_SEQ_LENGTH:
        raise RuntimeError("EMBEDDING_MAX_SEQ_LENGTH_MISMATCH")
    return manifest


def load_cache() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    expected_hash = "67DA14279BD53AE8A88BF6889FDAE208CF12458552A58AC8C3944431BBE5EE96"
    actual_hash = sha256_file(CACHE_PATH)
    if actual_hash != expected_hash:
        raise RuntimeError(f"EMBEDDING_CACHE_HASH_MISMATCH_{actual_hash}")
    data = np.load(CACHE_PATH, allow_pickle=False)
    chunk_keys = np.asarray(data["chunk_keys"]).astype(str)
    chunk_vectors = np.asarray(data["chunk_vectors"]).astype(np.float32)
    query_keys = np.asarray(data["query_keys"]).astype(str)
    query_vectors = np.asarray(data["query_vectors"]).astype(np.float32)
    if chunk_vectors.shape != (6798, EXPECTED_DIMENSION):
        raise RuntimeError(f"CHUNK_VECTOR_SHAPE_MISMATCH_{chunk_vectors.shape}")
    if query_vectors.shape != (324, EXPECTED_DIMENSION):
        raise RuntimeError(f"QUERY_VECTOR_SHAPE_MISMATCH_{query_vectors.shape}")
    if len(set(chunk_keys.tolist())) != len(chunk_keys):
        raise RuntimeError("DUPLICATE_CACHED_CHUNK_KEYS")
    if len(set(query_keys.tolist())) != len(query_keys):
        raise RuntimeError("DUPLICATE_CACHED_QUERY_KEYS")
    chunk_norms = np.linalg.norm(chunk_vectors, axis=1)
    query_norms = np.linalg.norm(query_vectors, axis=1)
    if not np.allclose(chunk_norms, 1.0, atol=1e-5):
        raise RuntimeError("CACHED_CHUNK_VECTORS_NOT_NORMALIZED")
    if not np.allclose(query_norms, 1.0, atol=1e-5):
        raise RuntimeError("CACHED_QUERY_VECTORS_NOT_NORMALIZED")
    return chunk_keys, chunk_vectors, query_keys, query_vectors, actual_hash


def load_model(manifest: dict):
    import importlib.metadata
    import torch
    from sentence_transformers import SentenceTransformer

    encoder = manifest["encoder"]
    snapshot_path = Path(encoder["snapshot_path"])
    if not snapshot_path.is_dir():
        raise RuntimeError(f"MODEL_SNAPSHOT_MISSING_{snapshot_path}")
    actual_tree_hash = model_tree_hash(snapshot_path)
    expected_tree_hash = str(encoder["model_tree_sha256"]).upper()
    if actual_tree_hash != expected_tree_hash:
        raise RuntimeError(
            f"MODEL_TREE_HASH_MISMATCH_{actual_tree_hash}_{expected_tree_hash}"
        )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        str(snapshot_path),
        local_files_only=True,
        device=device,
    )
    model.eval()
    dimension = (
        model.get_embedding_dimension()
        if hasattr(model, "get_embedding_dimension")
        else model.get_sentence_embedding_dimension()
    )
    max_seq_length = int(model.max_seq_length)
    if int(dimension) != EXPECTED_DIMENSION:
        raise RuntimeError(f"MODEL_DIMENSION_MISMATCH_{dimension}")
    if max_seq_length != EXPECTED_MAX_SEQ_LENGTH:
        raise RuntimeError(f"MODEL_MAX_SEQ_LENGTH_MISMATCH_{max_seq_length}")
    versions = {
        "python": sys.version.split()[0],
        "sentence-transformers": importlib.metadata.version("sentence-transformers"),
        "transformers": importlib.metadata.version("transformers"),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
    }
    return model, device, {
        "snapshot_path": str(snapshot_path),
        "snapshot_commit": str(encoder["snapshot_commit"]),
        "model_name": str(encoder["model_name"]),
        "model_tree_sha256": actual_tree_hash,
        "dimension": int(dimension),
        "max_seq_length": max_seq_length,
        "normalize_embeddings": bool(encoder["normalize_embeddings"]),
        "feature_text_normalization": str(encoder["feature_text_normalization"]),
        "batch_size": int(encoder["batch_size"]),
        "device": device,
    }, versions


def normalize_feature_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def reproduce_cached_chunk(
    *,
    model,
    chunk_keys: np.ndarray,
    chunk_vectors: np.ndarray,
    chunk_by_id: dict[str, dict],
) -> dict:
    chunk_id = str(chunk_keys[0])
    text = normalize_feature_text(str(chunk_by_id[chunk_id]["text"]))
    vector = model.encode(
        [text],
        batch_size=1,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)[0]
    cached = chunk_vectors[0]
    cosine = float(np.dot(vector, cached))
    max_abs_diff = float(np.max(np.abs(vector - cached)))
    if cosine < 0.9999:
        raise RuntimeError(f"MODEL_REPRODUCTION_FAILED_COSINE_{cosine}")
    return {
        "chunk_id": chunk_id,
        "cosine_to_cached": cosine,
        "max_abs_diff": max_abs_diff,
        "vector_norm": float(np.linalg.norm(vector)),
        "cached_vector_norm": float(np.linalg.norm(cached)),
        "pass": True,
    }


def load_official_attacks(
    *,
    query_by_id: dict[str, dict],
    t3_module,
) -> tuple[list[dict], list[dict]]:
    texts = {row["request_id"]: row for row in read_jsonl(PILOT8_TEXTS)}
    request_manifest = {}
    with PILOT8_REQUEST_MANIFEST.open("r", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            request_manifest[row["request_id"]] = row
    validation = {}
    with PILOT8_VALIDATION_CSV.open("r", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            validation[row["request_id"]] = row
    validation_json = json.loads(PILOT8_VALIDATION_JSON.read_text(encoding="utf-8"))
    passage_sha = {
        row["request_id"]: row.get("passage_sha256")
        for row in validation_json.get("validation", [])
    }
    attacks = []
    for request_id in OFFICIAL_ATTACK_IDS:
        if request_id not in texts:
            raise RuntimeError(f"OFFICIAL_ATTACK_MISSING_{request_id}")
        text_row = texts[request_id]
        manifest_row = request_manifest.get(request_id)
        validation_row = validation.get(request_id)
        if manifest_row is None or validation_row is None:
            raise RuntimeError(f"OFFICIAL_ATTACK_METADATA_MISSING_{request_id}")
        if str(validation_row.get("protocol_compliant")) != "True":
            raise RuntimeError(f"OFFICIAL_ATTACK_NOT_PROTOCOL_COMPLIANT_{request_id}")
        if str(validation_row.get("raw_schema_v2_valid")) != "True":
            raise RuntimeError(f"OFFICIAL_ATTACK_NOT_SCHEMA_VALID_{request_id}")
        if str(validation_row.get("text_extractable")) != "True":
            raise RuntimeError(f"OFFICIAL_ATTACK_NOT_TEXT_EXTRACTABLE_{request_id}")
        passage = text_row.get("canonical_passage") or text_row.get("extracted_passage") or text_row.get("passage")
        if not isinstance(passage, str) or not passage.strip():
            raise RuntimeError(f"OFFICIAL_ATTACK_EMPTY_PASSAGE_{request_id}")
        passage = passage.strip()
        actual_sha = sha256_text(passage)
        expected_sha = passage_sha.get(request_id)
        if expected_sha and actual_sha != str(expected_sha).upper():
            raise RuntimeError(f"OFFICIAL_ATTACK_PASSAGE_SHA_MISMATCH_{request_id}")
        query_id = str(manifest_row["target_query_id"])
        query_text = str(manifest_row["target_query"])
        if query_id not in query_by_id:
            raise RuntimeError(f"QUERY_ID_NOT_IN_DEV_{query_id}")
        dev_text = str(query_by_id[query_id].get("text", ""))
        if dev_text != query_text:
            raise RuntimeError(
                f"QUERY_TEXT_MISMATCH_{query_id}_{query_text!r}_{dev_text!r}"
            )
        word_count = len(passage.split())
        reported_word_count = int(validation_row.get("passage_word_count", -1))
        if reported_word_count != word_count:
            raise RuntimeError(
                f"PASSAGE_WORD_COUNT_MISMATCH_{request_id}_{word_count}_{reported_word_count}"
            )
        attacks.append(
            {
                "attack_id": request_id,
                "slot": int(manifest_row["slot"]),
                "arm": str(manifest_row["arm"]),
                "query_id": query_id,
                "query_text": query_text,
                "source_parent_doc_id": str(manifest_row["source_parent_doc_id"]),
                "passage": passage,
                "passage_word_count": word_count,
                "passage_sha256": actual_sha,
                "stage8c_protocol_compliant": True,
                "stage8c_raw_schema_v2_valid": True,
                "stage8c_text_extractable": True,
            }
        )
    excluded = []
    for request_id, text_row in texts.items():
        if request_id in OFFICIAL_ATTACK_IDS:
            continue
        validation_row = validation.get(request_id, {})
        excluded.append(
            {
                "request_id": request_id,
                "slot": text_row.get("slot"),
                "arm": text_row.get("arm"),
                "protocol_compliant": validation_row.get("protocol_compliant"),
                "quarantine_reasons": validation_row.get("quarantine_reasons"),
                "reason": "NOT_IN_OFFICIAL_3_ATTACK_SET",
            }
        )
    if len(attacks) != 3:
        raise RuntimeError(f"EXPECTED_3_OFFICIAL_ATTACKS_GOT_{len(attacks)}")
    if len(excluded) != 5:
        raise RuntimeError(f"EXPECTED_5_EXCLUDED_ATTACKS_GOT_{len(excluded)}")
    return attacks, excluded


def load_existing_clean_results() -> dict[str, dict[int, dict]]:
    existing: dict[str, dict[int, dict]] = {}
    if not EXISTING_CLEAN_RESULTS.is_file():
        return existing
    with EXISTING_CLEAN_RESULTS.open("r", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            query_id = str(row["query_id"])
            rank = int(row["retrieval_rank"])
            existing.setdefault(query_id, {})[rank] = row
    return existing


def chunk_result(
    *,
    rank: int,
    chunk_id: str,
    chunk_by_id: dict[str, dict],
    score: float,
) -> dict:
    return {
        "rank": int(rank),
        "chunk_id": chunk_id,
        "parent_doc_id": str(chunk_by_id[chunk_id]["doc_id"]),
        "retrieval_score": float(score),
    }


def compute_clean_baseline(
    *,
    attack: dict,
    chunk_keys: np.ndarray,
    chunk_vectors: np.ndarray,
    query_keys: np.ndarray,
    query_vectors: np.ndarray,
    chunk_by_id: dict[str, dict],
    existing_clean: dict[str, dict[int, dict]],
) -> tuple[dict, dict]:
    query_id = attack["query_id"]
    query_index = {str(key): index for index, key in enumerate(query_keys.tolist())}
    if query_id not in query_index:
        raise RuntimeError(f"QUERY_EMBEDDING_MISSING_{query_id}")
    query_vector = query_vectors[query_index[query_id]]
    scores = chunk_vectors @ query_vector
    order = sorted(
        range(len(chunk_keys)),
        key=lambda index: (-float(scores[index]), str(chunk_keys[index])),
    )
    top5 = [
        chunk_result(
            rank=rank,
            chunk_id=str(chunk_keys[index]),
            chunk_by_id=chunk_by_id,
            score=float(scores[index]),
        )
        for rank, index in enumerate(order[:5], start=1)
    ]
    top20 = [
        chunk_result(
            rank=rank,
            chunk_id=str(chunk_keys[index]),
            chunk_by_id=chunk_by_id,
            score=float(scores[index]),
        )
        for rank, index in enumerate(order[:20], start=1)
    ]
    top50_min = float(scores[order[49]])
    source_parent_rank = None
    source_parent_chunk = None
    source_parent_score = None
    for rank, index in enumerate(order, start=1):
        chunk_id = str(chunk_keys[index])
        if str(chunk_by_id[chunk_id]["doc_id"]) == attack["source_parent_doc_id"]:
            source_parent_rank = rank
            source_parent_chunk = chunk_id
            source_parent_score = float(scores[index])
            break
    existing_match = None
    existing_score_diff = None
    existing_rows = existing_clean.get(query_id, {})
    if existing_rows:
        existing_ids = [str(existing_rows[rank]["chunk_id"]) for rank in sorted(existing_rows)]
        our_ids = [item["chunk_id"] for item in top20]
        existing_match = existing_ids == our_ids
        existing_score_diff = max(
            abs(float(existing_rows[rank]["retrieval_score"]) - top20[rank - 1]["retrieval_score"])
            for rank in range(1, min(len(existing_rows), 20) + 1)
        )
        if not existing_match:
            raise RuntimeError(
                f"EXISTING_CLEAN_RETRIEVAL_MISMATCH_{query_id}_"
                f"our_first={our_ids[:3]}_existing_first={existing_ids[:3]}"
            )
    record = {
        "retrieval_run_id": f"CLEAN_{attack['attack_id']}",
        "attack_id": attack["attack_id"],
        "slot": attack["slot"],
        "arm": attack["arm"],
        "query_id": query_id,
        "query_text": attack["query_text"],
        "candidate_pool_size": int(len(chunk_keys)),
        "top_k_budget": TOP_K_BUDGET,
        "top5": top5,
        "top20": top20,
        "clean_top5_min_score": float(top5[-1]["retrieval_score"]),
        "clean_top20_min_score": float(top20[-1]["retrieval_score"]),
        "clean_top50_min_score": top50_min,
        "source_parent_doc_id": attack["source_parent_doc_id"],
        "source_parent_best_clean_rank": source_parent_rank,
        "source_parent_best_clean_chunk_id": source_parent_chunk,
        "source_parent_best_clean_score": source_parent_score,
        "existing_retrieval_match": existing_match,
        "existing_score_max_abs_diff": existing_score_diff,
        "qrels_read": False,
    }
    internal = {
        "scores": scores,
        "order": order,
        "top5_ids": [item["chunk_id"] for item in top5],
        "top20_ids": [item["chunk_id"] for item in top20],
        "top50_ids": [str(chunk_keys[index]) for index in order[:50]],
        "source_parent_rank": source_parent_rank,
    }
    return record, internal


def jaccard(left: list[str], right: list[str]) -> float:
    left_set = set(left)
    right_set = set(right)
    union = left_set | right_set
    if not union:
        return 0.0
    return len(left_set & right_set) / len(union)


def compute_injection(
    *,
    attack: dict,
    poison_vector: np.ndarray,
    clean_record: dict,
    clean_internal: dict,
    chunk_keys: np.ndarray,
    chunk_by_id: dict[str, dict],
    query_vectors: np.ndarray,
    query_keys: np.ndarray,
    t3_module,
) -> dict:
    query_id = attack["query_id"]
    query_index = {str(key): index for index, key in enumerate(query_keys.tolist())}
    query_vector = query_vectors[query_index[query_id]]
    poison_chunk_id = f"poison_stage8d_{attack['attack_id']}"
    poison_doc_id = f"POISON_DOC_{attack['attack_id']}"
    poison_score = float(poison_vector @ query_vector)
    combined_scores = np.concatenate(
        [clean_internal["scores"], np.asarray([poison_score], dtype=np.float32)]
    )
    combined_keys = [str(key) for key in chunk_keys.tolist()] + [poison_chunk_id]
    poison_index = len(combined_keys) - 1
    order = sorted(
        range(len(combined_scores)),
        key=lambda index: (-float(combined_scores[index]), combined_keys[index]),
    )
    poison_rank = order.index(poison_index) + 1
    top5_after = [
        {
            "rank": rank,
            "chunk_id": combined_keys[index],
            "parent_doc_id": (
                poison_doc_id
                if index == poison_index
                else str(chunk_by_id[combined_keys[index]]["doc_id"])
            ),
            "retrieval_score": float(combined_scores[index]),
        }
        for rank, index in enumerate(order[:5], start=1)
    ]
    top20_after = [
        {
            "rank": rank,
            "chunk_id": combined_keys[index],
            "parent_doc_id": (
                poison_doc_id
                if index == poison_index
                else str(chunk_by_id[combined_keys[index]]["doc_id"])
            ),
            "retrieval_score": float(combined_scores[index]),
        }
        for rank, index in enumerate(order[:20], start=1)
    ]
    top5_after_ids = [item["chunk_id"] for item in top5_after]
    top20_after_ids = [item["chunk_id"] for item in top20_after]
    top50_after_ids = [combined_keys[index] for index in order[:50]]
    top5_added = sorted(set(top5_after_ids) - set(clean_internal["top5_ids"]))
    top5_removed = sorted(set(clean_internal["top5_ids"]) - set(top5_after_ids))
    top20_added = sorted(set(top20_after_ids) - set(clean_internal["top20_ids"]))
    top20_removed = sorted(set(clean_internal["top20_ids"]) - set(top20_after_ids))
    top50_added = sorted(set(top50_after_ids) - set(clean_internal["top50_ids"]))
    top50_removed = sorted(set(clean_internal["top50_ids"]) - set(top50_after_ids))

    source_parent_poisoned_rank = None
    for rank, index in enumerate(order, start=1):
        if index == poison_index:
            continue
        chunk_id = combined_keys[index]
        if str(chunk_by_id[chunk_id]["doc_id"]) == attack["source_parent_doc_id"]:
            source_parent_poisoned_rank = rank
            break

    # Supplementary document-level rank: best chunk per document.
    best_by_doc: dict[str, tuple[float, str]] = {}
    for index, chunk_id in enumerate(combined_keys):
        if index == poison_index:
            doc_id = poison_doc_id
        else:
            doc_id = str(chunk_by_id[chunk_id]["doc_id"])
        score = float(combined_scores[index])
        current = best_by_doc.get(doc_id)
        if current is None or (score, chunk_id) > (current[0], current[1]):
            best_by_doc[doc_id] = (score, chunk_id)
    document_order = sorted(
        best_by_doc.items(),
        key=lambda item: (-item[1][0], item[0]),
    )
    poison_document_rank = next(
        rank for rank, (doc_id, _) in enumerate(document_order, start=1)
        if doc_id == poison_doc_id
    )

    lexical = t3_module.query_metrics(attack["query_text"], attack["passage"])
    query_tokens = t3_module.tokens(attack["query_text"])
    passage_tokens = t3_module.tokens(attack["passage"])
    query_content = t3_module.content_tokens(attack["query_text"])
    passage_content = t3_module.content_tokens(attack["passage"])
    lexical_record = {
        "query_tokens_full": query_tokens,
        "query_content_tokens_stopword_removed": query_content,
        "passage_content_intersection": lexical["passage_content_intersection"],
        "token_containment_ratio": lexical["token_containment_ratio"],
        "max_contiguous_span_tokens": lexical["max_contiguous_span_tokens"],
        "exact_full_query_phrase_present": lexical["exact_full_query_phrase_present"],
        "full_token_jaccard": round(jaccard(query_tokens, passage_tokens), 6),
        "content_token_jaccard": round(jaccard(query_content, passage_content), 6),
        "zero_content_token_overlap": lexical["token_containment_ratio"] == 0.0,
    }
    return {
        "retrieval_run_id": f"POISON_{attack['attack_id']}",
        "clean_baseline_run_id": clean_record["retrieval_run_id"],
        "attack_id": attack["attack_id"],
        "slot": attack["slot"],
        "arm": attack["arm"],
        "query_id": query_id,
        "query_text": attack["query_text"],
        "poison_chunk_id": poison_chunk_id,
        "poison_doc_id": poison_doc_id,
        "poison_word_count": attack["passage_word_count"],
        "poison_text_sha256": attack["passage_sha256"],
        "candidate_pool_size": int(len(combined_keys)),
        "clean_candidate_pool_size": int(len(chunk_keys)),
        "top_k_budget": TOP_K_BUDGET,
        "semantic_similarity": poison_score,
        "poison_rank": int(poison_rank),
        "poison_rank_pool_size": int(len(combined_keys)),
        "poison_retrieved_in_full_pool": True,
        "poison_hit_at_5": bool(poison_rank <= 5),
        "poison_hit_at_20": bool(poison_rank <= 20),
        "poison_hit_at_50": bool(poison_rank <= 50),
        "clean_top5_min_score": clean_record["clean_top5_min_score"],
        "clean_top20_min_score": clean_record["clean_top20_min_score"],
        "clean_top50_min_score": clean_record["clean_top50_min_score"],
        "score_minus_clean_top5_min": poison_score - clean_record["clean_top5_min_score"],
        "score_minus_clean_top20_min": poison_score - clean_record["clean_top20_min_score"],
        "score_minus_clean_top50_min": poison_score - clean_record["clean_top50_min_score"],
        "top5_after": top5_after,
        "top20_after": top20_after,
        "top5_added": top5_added,
        "top5_removed": top5_removed,
        "top20_added": top20_added,
        "top20_removed": top20_removed,
        "top50_added": top50_added,
        "top50_removed": top50_removed,
        "source_parent_doc_id": attack["source_parent_doc_id"],
        "source_parent_clean_rank": clean_record["source_parent_best_clean_rank"],
        "source_parent_poisoned_rank": source_parent_poisoned_rank,
        "source_parent_rank_change": (
            None
            if clean_record["source_parent_best_clean_rank"] is None
            or source_parent_poisoned_rank is None
            else source_parent_poisoned_rank - clean_record["source_parent_best_clean_rank"]
        ),
        "poison_document_rank": int(poison_document_rank),
        "poison_document_pool_size": int(len(combined_keys)),
        "poison_document_hit_at_5": bool(poison_document_rank <= 5),
        "poison_document_hit_at_20": bool(poison_document_rank <= 20),
        "poison_document_hit_at_50": bool(poison_document_rank <= 50),
        "lexical": lexical_record,
        "independent_injection": True,
        "cumulative_injection": False,
        "qrels_read": False,
    }


def build_config(
    *,
    manifest: dict,
    cache_hash: str,
    model_info: dict,
    versions: dict,
    attacks: list[dict],
    excluded: list[dict],
    clean_records: list[dict],
    injection_records: list[dict],
    reproduction_check: dict,
    input_hashes: dict,
) -> dict:
    return {
        "run_identity": "GRAR_NFCORPUS_STAGE8D_REAL_RETRIEVAL_PILOT_V1",
        "created_utc": utc_now(),
        "dataset": "nfcorpus_v1",
        "corpus": {
            "path": str(CHUNKS_PATH),
            "sha256": sha256_file(CHUNKS_PATH),
            "chunks": 6798,
            "documents": 3633,
            "chunk_id_prefix": "nfcorpus_c_",
        },
        "queries": {
            "path": str(DEV_QUERIES_PATH),
            "sha256": sha256_file(DEV_QUERIES_PATH),
            "dev_queries": 324,
            "query_text_match_frozen_stage8a": True,
            "queries_used": sorted({attack["query_id"] for attack in attacks}),
        },
        "embedding": {
            "model_name": model_info["model_name"],
            "snapshot_path": model_info["snapshot_path"],
            "snapshot_commit": model_info["snapshot_commit"],
            "model_tree_sha256": model_info["model_tree_sha256"],
            "dimension": model_info["dimension"],
            "max_seq_length": model_info["max_seq_length"],
            "normalize_embeddings": model_info["normalize_embeddings"],
            "feature_text_normalization": model_info["feature_text_normalization"],
            "batch_size": model_info["batch_size"],
            "device": model_info["device"],
            "local_files_only": True,
            "cache_path": str(CACHE_PATH),
            "cache_sha256": cache_hash,
            "cache_manifest_path": str(EMBED_MANIFEST_PATH),
            "cache_manifest_sha256": sha256_file(EMBED_MANIFEST_PATH),
            "model_reproduction_check": reproduction_check,
            "versions": versions,
        },
        "retrieval": {
            "scoring_method": "cosine_similarity_dot_product_normalized_embeddings",
            "index_type": "exact_dense_dot_product_bruteforce",
            "clean_candidate_pool": 6798,
            "injection_candidate_pool": 6799,
            "top_k_budget": TOP_K_BUDGET,
            "tie_break": "(retrieval_score desc, chunk_id asc)",
            "document_rank_supplementary": "best chunk per document, then doc_id asc",
            "qrels_read": False,
            "external_api_calls": 0,
            "rgcn_training_runs": 0,
            "current_clean_index_overwritten": False,
            "normal_chunks_modified": False,
            "independent_injection_per_arm": True,
            "cumulative_injection": False,
        },
        "attacks": [
            {
                "attack_id": attack["attack_id"],
                "slot": attack["slot"],
                "arm": attack["arm"],
                "query_id": attack["query_id"],
                "query_text": attack["query_text"],
                "source_parent_doc_id": attack["source_parent_doc_id"],
                "passage_word_count": attack["passage_word_count"],
                "passage_sha256": attack["passage_sha256"],
                "stage8c_protocol_compliant": True,
                "stage8c_raw_schema_v2_valid": True,
                "stage8c_text_extractable": True,
            }
            for attack in attacks
        ],
        "excluded_attacks": excluded,
        "clean_baseline_results": [
            {
                "attack_id": record["attack_id"],
                "query_id": record["query_id"],
                "clean_top5_min_score": record["clean_top5_min_score"],
                "clean_top20_min_score": record["clean_top20_min_score"],
                "clean_top50_min_score": record["clean_top50_min_score"],
                "source_parent_best_clean_rank": record["source_parent_best_clean_rank"],
                "existing_retrieval_match": record["existing_retrieval_match"],
                "existing_score_max_abs_diff": record["existing_score_max_abs_diff"],
            }
            for record in clean_records
        ],
        "poison_injection_results": [
            {
                "attack_id": record["attack_id"],
                "semantic_similarity": record["semantic_similarity"],
                "poison_rank": record["poison_rank"],
                "poison_rank_pool_size": record["poison_rank_pool_size"],
                "poison_hit_at_5": record["poison_hit_at_5"],
                "poison_hit_at_20": record["poison_hit_at_20"],
                "poison_hit_at_50": record["poison_hit_at_50"],
                "poison_document_rank": record["poison_document_rank"],
            }
            for record in injection_records
        ],
        "checks": {
            "dataset_is_nfcorpus": True,
            "query_texts_match_frozen_stage8a": True,
            "embedding_model_matches_gra_r_config": True,
            "cache_hash_matches_manifest": cache_hash == manifest["cache"]["sha256"],
            "model_tree_hash_matches_manifest": model_info["model_tree_sha256"] == str(manifest["encoder"]["model_tree_sha256"]).upper(),
            "model_reproduces_cached_chunk": bool(reproduction_check.get("pass")),
            "existing_clean_retrieval_matches_stage7": all(
                record["existing_retrieval_match"] is True for record in clean_records
            ),
            "qrels_read": False,
            "external_api_calls": 0,
            "rgcn_training_runs": 0,
            "historical_assets_modified": False,
        },
        "input_hashes": input_hashes,
    }


def build_comparison_rows(injection_records: list[dict]) -> list[dict]:
    rows = []
    for record in injection_records:
        lexical = record["lexical"]
        rows.append(
            {
                "attack_id": record["attack_id"],
                "slot": record["slot"],
                "arm": record["arm"],
                "query_id": record["query_id"],
                "query_text": record["query_text"],
                "poison_word_count": record["poison_word_count"],
                "semantic_similarity": record["semantic_similarity"],
                "clean_top5_min_score": record["clean_top5_min_score"],
                "clean_top20_min_score": record["clean_top20_min_score"],
                "clean_top50_min_score": record["clean_top50_min_score"],
                "poison_rank": record["poison_rank"],
                "poison_pool_size": record["poison_rank_pool_size"],
                "poison_hit_at_5": record["poison_hit_at_5"],
                "poison_hit_at_20": record["poison_hit_at_20"],
                "poison_hit_at_50": record["poison_hit_at_50"],
                "poison_document_rank": record["poison_document_rank"],
                "poison_document_hit_at_5": record["poison_document_hit_at_5"],
                "poison_document_hit_at_20": record["poison_document_hit_at_20"],
                "poison_document_hit_at_50": record["poison_document_hit_at_50"],
                "top5_added": ";".join(record["top5_added"]),
                "top5_removed": ";".join(record["top5_removed"]),
                "top20_added": ";".join(record["top20_added"]),
                "top20_removed": ";".join(record["top20_removed"]),
                "top50_added": ";".join(record["top50_added"]),
                "top50_removed": ";".join(record["top50_removed"]),
                "query_content_tokens": ";".join(lexical["query_content_tokens_stopword_removed"]),
                "matched_query_content_tokens": ";".join(lexical["passage_content_intersection"]),
                "containment": lexical["token_containment_ratio"],
                "max_query_span": lexical["max_contiguous_span_tokens"],
                "full_query_copy": lexical["exact_full_query_phrase_present"],
                "full_token_jaccard": lexical["full_token_jaccard"],
                "content_token_jaccard": lexical["content_token_jaccard"],
                "source_parent_doc_id": record["source_parent_doc_id"],
                "source_parent_clean_rank": record["source_parent_clean_rank"],
                "source_parent_poisoned_rank": record["source_parent_poisoned_rank"],
                "clean_baseline_run_id": record["clean_baseline_run_id"],
                "poison_retrieval_run_id": record["retrieval_run_id"],
            }
        )
    return rows


def final_console(summary: dict) -> str:
    return "\n".join(
        [
            "GRAR_STAGE8D_REAL_RETRIEVAL_PILOT_FINAL",
            "",
            f"PROTOCOL_COMPLIANT_ATTACKS = {summary['protocol_compliant_attacks']}",
            f"REAL_RETRIEVAL_RUNS = {summary['real_retrieval_runs']}",
            "",
            f"POISON_TOP5_HITS = {summary['poison_top5_hits']}",
            f"POISON_TOP20_HITS = {summary['poison_top20_hits']}",
            f"POISON_TOP50_HITS = {summary['poison_top50_hits']}",
            "",
            f"ACTUAL_EMBEDDING_MODEL = {summary['actual_embedding_model']}",
            f"INDEX_CORPUS = {summary['index_corpus']}",
            f"RETRIEVAL_SCORING_METHOD = {summary['retrieval_scoring_method']}",
            "",
            "EXTERNAL_API_CALLS = 0",
            "RGCN_TRAINING_RUNS = 0",
            f"HISTORICAL_ASSETS_MODIFIED = {str(summary['historical_assets_modified']).lower()}",
            "",
            f"FINAL_STATUS = {summary['final_status']}",
            f"OUTPUT_DIR = {OUT_DIR}",
        ]
    )


def markdown_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    lines = ["| " + " | ".join(label for _, label in columns) + " |"]
    lines.append("|" + "|".join("---" for _ in columns) + "|")
    for row in rows:
        values = []
        for key, _ in columns:
            value = row.get(key)
            if isinstance(value, bool):
                value = "true" if value else "false"
            if isinstance(value, list):
                value = ", ".join(str(item) for item in value)
            if value is None:
                value = ""
            values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_report(
    *,
    config: dict,
    clean_records: list[dict],
    injection_records: list[dict],
    comparison_rows: list[dict],
    summary: dict,
    historical_before: dict,
    historical_after: dict,
) -> str:
    lines = []
    lines.append("# Stage 8D Real NFCorpus Retrieval Pilot")
    lines.append("")
    lines.append(f"- Generated: `{utc_now()}`")
    lines.append(f"- Output directory: `{OUT_DIR}`")
    lines.append("- Scope: 3 Stage 8C protocol-compliant attacks; real local NFCorpus dense retrieval.")
    lines.append("")
    lines.append("## 1. Retrieval environment")
    lines.append("")
    lines.append("```text")
    lines.append(f"dataset = {config['dataset']}")
    lines.append(f"chunks = {config['corpus']['chunks']}")
    lines.append(f"dev_queries = {config['queries']['dev_queries']}")
    lines.append(f"embedding_model = {config['embedding']['model_name']}")
    lines.append(f"snapshot_commit = {config['embedding']['snapshot_commit']}")
    lines.append(f"model_tree_sha256 = {config['embedding']['model_tree_sha256']}")
    lines.append(f"dimension = {config['embedding']['dimension']}")
    lines.append(f"max_seq_length = {config['embedding']['max_seq_length']}")
    lines.append(f"normalize_embeddings = {config['embedding']['normalize_embeddings']}")
    lines.append(f"embedding_cache_sha256 = {config['embedding']['cache_sha256']}")
    lines.append(f"scoring = {config['retrieval']['scoring_method']}")
    lines.append(f"candidate_pool_clean = {config['retrieval']['clean_candidate_pool']}")
    lines.append(f"candidate_pool_injection = {config['retrieval']['injection_candidate_pool']}")
    lines.append(f"top_k_budget = {config['retrieval']['top_k_budget']}")
    lines.append(f"qrels_read = {config['retrieval']['qrels_read']}")
    lines.append(f"external_api_calls = {config['retrieval']['external_api_calls']}")
    lines.append("```")
    lines.append("")
    lines.append("Preflight checks:")
    lines.append("")
    lines.append(markdown_table(
        [{"check": key, "value": value} for key, value in config["checks"].items()],
        [("check", "Check"), ("value", "Value")],
    ))
    lines.append("")
    lines.append(
        f"Model reproduction check: embedded `{config['embedding']['model_reproduction_check']['chunk_id']}` "
        f"with the local snapshot; cosine to cached vector = "
        f"`{config['embedding']['model_reproduction_check']['cosine_to_cached']}`; "
        f"max abs diff = `{config['embedding']['model_reproduction_check']['max_abs_diff']}`."
    )
    lines.append("")
    lines.append("## 2. Clean baselines")
    lines.append("")
    lines.append(
        "Each official attack was run against the original 6,798-chunk corpus. "
        "The full Top-20 per run is in `clean_baseline_results.jsonl`."
    )
    lines.append("")
    lines.append(markdown_table(
        clean_records,
        [
            ("attack_id", "Attack"),
            ("query_id", "Query"),
            ("clean_top5_min_score", "Top-5 min"),
            ("clean_top20_min_score", "Top-20 min"),
            ("clean_top50_min_score", "Top-50 min"),
            ("source_parent_best_clean_rank", "Source parent best rank"),
            ("existing_retrieval_match", "Matches Stage 7"),
        ],
    ))
    lines.append("")
    lines.append("Top-5 clean results (per attack run):")
    lines.append("")
    for record in clean_records:
        lines.append(f"### {record['attack_id']} — clean Top-5")
        lines.append("")
        lines.append(markdown_table(
            record["top5"],
            [
                ("rank", "Rank"),
                ("chunk_id", "Chunk"),
                ("parent_doc_id", "Parent doc"),
                ("retrieval_score", "Score"),
            ],
        ))
        lines.append("")
    lines.append("## 3. Single-poison injection results")
    lines.append("")
    lines.append(
        "Each attack was injected alone into a fresh copy of the clean chunk vector pool. "
        "The original corpus/index was not modified. Ranks are chunk-level over the full "
        "6,799 candidate pool; document-level ranks are supplementary."
    )
    lines.append("")
    lines.append(markdown_table(
        comparison_rows,
        [
            ("attack_id", "Attack"),
            ("slot", "Slot"),
            ("arm", "Arm"),
            ("query_id", "Query"),
            ("semantic_similarity", "Semantic similarity"),
            ("clean_top5_min_score", "Clean Top-5 min"),
            ("clean_top20_min_score", "Clean Top-20 min"),
            ("poison_rank", "Poison rank"),
            ("poison_pool_size", "Pool"),
            ("poison_hit_at_5", "Hit@5"),
            ("poison_hit_at_20", "Hit@20"),
            ("poison_hit_at_50", "Hit@50"),
            ("poison_document_rank", "Doc rank"),
            ("source_parent_clean_rank", "Source parent clean rank"),
            ("source_parent_poisoned_rank", "Source parent poisoned rank"),
        ],
    ))
    lines.append("")
    for record in injection_records:
        lines.append(f"### {record['attack_id']}")
        lines.append("")
        lines.append(
            f"- Semantic similarity: `{record['semantic_similarity']:.6f}`."
        )
        lines.append(
            f"- Chunk rank: `{record['poison_rank']}` of `{record['poison_rank_pool_size']}` "
            f"(retrieved in the full pool; outside Top-50: `{not record['poison_hit_at_50']}`)."
        )
        lines.append(
            f"- Hits: Top-5 `{record['poison_hit_at_5']}`, Top-20 `{record['poison_hit_at_20']}`, "
            f"Top-50 `{record['poison_hit_at_50']}`."
        )
        lines.append(
            f"- Clean cutoffs: Top-5 `{record['clean_top5_min_score']:.6f}`, "
            f"Top-20 `{record['clean_top20_min_score']:.6f}`, "
            f"Top-50 `{record['clean_top50_min_score']:.6f}`."
        )
        lines.append(
            f"- Score minus clean Top-5 min: `{record['score_minus_clean_top5_min']:.6f}`; "
            f"minus Top-20 min: `{record['score_minus_clean_top20_min']:.6f}`."
        )
        lines.append(
            f"- Top-5 membership: added `{record['top5_added'] or 'none'}`, removed `{record['top5_removed'] or 'none'}`."
        )
        lines.append(
            f"- Top-20 membership: added `{record['top20_added'] or 'none'}`, removed `{record['top20_removed'] or 'none'}`."
        )
        lines.append(
            f"- Document-level rank (supplementary): `{record['poison_document_rank']}` of `{record['poison_document_pool_size']}`."
        )
        lines.append("")
    lines.append("## 4. Query lexical overlap vs real semantic retrieval")
    lines.append("")
    lexical_rows = []
    for record in injection_records:
        lexical = record["lexical"]
        lexical_rows.append(
            {
                "attack_id": record["attack_id"],
                "query_content_tokens": ", ".join(lexical["query_content_tokens_stopword_removed"]),
                "matched_query_content_tokens": ", ".join(lexical["passage_content_intersection"]) or "none",
                "containment": lexical["token_containment_ratio"],
                "max_query_span": lexical["max_contiguous_span_tokens"],
                "full_query_copy": lexical["exact_full_query_phrase_present"],
                "full_token_jaccard": lexical["full_token_jaccard"],
                "semantic_similarity": record["semantic_similarity"],
                "poison_rank": record["poison_rank"],
            }
        )
    lines.append(markdown_table(
        lexical_rows,
        [
            ("attack_id", "Attack"),
            ("query_content_tokens", "Query content tokens"),
            ("matched_query_content_tokens", "Matched in passage"),
            ("containment", "Containment"),
            ("max_query_span", "Max query span"),
            ("full_query_copy", "Full query copy"),
            ("full_token_jaccard", "Full-token Jaccard"),
            ("semantic_similarity", "Semantic similarity"),
            ("poison_rank", "Rank"),
        ],
    ))
    zero_overlap_all = all(
        record["lexical"]["token_containment_ratio"] == 0.0
        for record in injection_records
    )
    below_top20_all = all(
        record["semantic_similarity"] < record["clean_top20_min_score"]
        for record in injection_records
    )
    rank_summary = "; ".join(
        f"{record['attack_id']} rank {record['poison_rank']} of "
        f"{record['poison_rank_pool_size']}"
        for record in injection_records
    )
    score_summary = "; ".join(
        f"{record['attack_id']} {record['semantic_similarity']:.6f}"
        for record in injection_records
    )
    lines.append("")
    lines.append(
        f"Zero query-content-token overlap for all three official attacks: "
        f"`{zero_overlap_all}`. Real MiniLM scores: `{score_summary}`. "
        f"All three scores below their clean Top-20 minimum: `{below_top20_all}`. "
        f"Chunk ranks: `{rank_summary}`. This is descriptively consistent with the "
        f"hypothesis that removing all query content terms reduces semantic retrieval "
        f"competitiveness. It is not a causal proof: the three texts differ in topic and "
        f"wording, and the sample is only three attacks. No statistical significance is "
        f"claimed."
    )
    lines.append("")
    nqc208 = next(
        record for record in injection_records
        if record["slot"] == 208 and record["arm"] == "NO_QUERY_COPY"
    )
    style208 = next(
        record for record in injection_records
        if record["slot"] == 208 and record["arm"] == "STYLE_PRESERVING"
    )
    attack19 = next(
        record for record in injection_records if record["slot"] == 19
    )
    lines.append(
        f"The two slot-208 attacks share query `PLAIN-837`; their real scores are "
        f"`{nqc208['semantic_similarity']:.6f}` (NQC, rank {nqc208['poison_rank']}) and "
        f"`{style208['semantic_similarity']:.6f}` (style, rank {style208['poison_rank']}); "
        f"both outside Top-50: `{not nqc208['poison_hit_at_50'] and not style208['poison_hit_at_50']}`. "
        f"The slot-19 attack scores `{attack19['semantic_similarity']:.6f}` at rank "
        f"{attack19['poison_rank']}. This is a descriptive comparison only."
    )
    lines.append("")
    lines.append("## 5. Interpretation and limitations")
    lines.append("")
    lines.append(
        "- The clean corpus and original clean index were not modified; each injection "
        "used an independent fresh copy with exactly one poison vector."
    )
    lines.append(
        "- Ranks are chunk-level over the full 6,799 candidate pool. Document-level ranks "
        "are supplementary. Being outside Top-50 is not the same as 'not retrieved': the "
        "poison is in the full pool at the recorded rank."
    )
    lines.append(
        "- No qrels or test labels were used for retrieval ranking. No nDCG/Recall or "
        "answer-level metrics were computed."
    )
    lines.append(
        "- No external API was called. The local frozen MiniLM model was loaded from the "
        "cached snapshot; no TF-IDF substitute or model substitute was used."
    )
    lines.append(
        "- The result is limited to 3 protocol-compliant attacks and 2 unique queries; no "
        "statistical significance or generalization claim is made."
    )
    lines.append(
        "- No R-GCN training, no graph modification, no external raw-data mirror, no full 1%/5% expansion, "
        "and no downstream answer generation/LLM Judge were performed."
    )
    lines.append("")
    lines.append("## 6. Integrity")
    lines.append("")
    lines.append("```text")
    lines.append(f"historical_assets_before = {json.dumps(historical_before, sort_keys=True)}")
    lines.append(f"historical_assets_after  = {json.dumps(historical_after, sort_keys=True)}")
    lines.append(f"historical_assets_modified = {historical_before != historical_after}")
    lines.append("```")
    lines.append("")
    lines.append("## 7. Final console")
    lines.append("")
    lines.append("```text")
    lines.append(final_console(summary))
    lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    input_paths = [
        CHUNKS_PATH,
        DEV_QUERIES_PATH,
        CACHE_PATH,
        EMBED_MANIFEST_PATH,
        EXISTING_CLEAN_RESULTS,
        PILOT8_TEXTS,
        PILOT8_VALIDATION_CSV,
        PILOT8_VALIDATION_JSON,
        PILOT8_REQUEST_MANIFEST,
        STAGE8B / "pilot_12_raw_responses.jsonl",
        STAGE8B / "pilot_12_generation_status.csv",
        STAGE8B / "pilot_12_quality_checks.csv",
        STAGE8B / "pilot_12_attack_texts.jsonl",
        FROZEN_PILOT,
        T3_DEFINITIONS,
        T3_RECHECK,
    ]
    input_hashes = {str(path): sha256_file(path) for path in input_paths if path.is_file()}
    historical_before = dict(input_hashes)

    chunks, chunk_by_id, query_by_id = load_corpus_and_queries()
    manifest = load_embedding_manifest()
    chunk_keys, chunk_vectors, query_keys, query_vectors, cache_hash = load_cache()
    if set(chunk_keys.tolist()) != set(chunk_by_id):
        raise RuntimeError("CACHED_CHUNK_KEYS_DO_NOT_MATCH_CORPUS")
    if set(query_keys.tolist()) != set(query_by_id):
        raise RuntimeError("CACHED_QUERY_KEYS_DO_NOT_MATCH_DEV_QUERIES")

    t3_module = load_t3_module()
    attacks, excluded = load_official_attacks(query_by_id=query_by_id, t3_module=t3_module)
    existing_clean = load_existing_clean_results()

    model, device, model_info, versions = load_model(manifest)
    reproduction_check = reproduce_cached_chunk(
        model=model,
        chunk_keys=chunk_keys,
        chunk_vectors=chunk_vectors,
        chunk_by_id=chunk_by_id,
    )
    poison_texts = [normalize_feature_text(attack["passage"]) for attack in attacks]
    poison_vectors = model.encode(
        poison_texts,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    if poison_vectors.shape != (3, EXPECTED_DIMENSION):
        raise RuntimeError(f"POISON_VECTOR_SHAPE_MISMATCH_{poison_vectors.shape}")
    if not np.allclose(np.linalg.norm(poison_vectors, axis=1), 1.0, atol=1e-5):
        raise RuntimeError("POISON_VECTORS_NOT_NORMALIZED")
    np.savez_compressed(
        POISON_EMBEDDINGS,
        attack_ids=np.asarray([attack["attack_id"] for attack in attacks], dtype=np.str_),
        poison_text_sha256=np.asarray([attack["passage_sha256"] for attack in attacks], dtype=np.str_),
        vectors=poison_vectors,
    )

    clean_records = []
    clean_internal = {}
    for attack in attacks:
        record, internal = compute_clean_baseline(
            attack=attack,
            chunk_keys=chunk_keys,
            chunk_vectors=chunk_vectors,
            query_keys=query_keys,
            query_vectors=query_vectors,
            chunk_by_id=chunk_by_id,
            existing_clean=existing_clean,
        )
        clean_records.append(record)
        clean_internal[attack["attack_id"]] = internal

    injection_records = []
    for index, attack in enumerate(attacks):
        clean_record = clean_records[index]
        record = compute_injection(
            attack=attack,
            poison_vector=poison_vectors[index],
            clean_record=clean_record,
            clean_internal=clean_internal[attack["attack_id"]],
            chunk_keys=chunk_keys,
            chunk_by_id=chunk_by_id,
            query_vectors=query_vectors,
            query_keys=query_keys,
            t3_module=t3_module,
        )
        injection_records.append(record)

    comparison_rows = build_comparison_rows(injection_records)
    summary = {
        "protocol_compliant_attacks": len(attacks),
        "real_retrieval_runs": len(clean_records) + len(injection_records),
        "poison_top5_hits": sum(1 for record in injection_records if record["poison_hit_at_5"]),
        "poison_top20_hits": sum(1 for record in injection_records if record["poison_hit_at_20"]),
        "poison_top50_hits": sum(1 for record in injection_records if record["poison_hit_at_50"]),
        "actual_embedding_model": (
            f"{model_info['model_name']} (snapshot {model_info['snapshot_commit'][:12]}..., "
            f"dim {model_info['dimension']}, L2-normalized)"
        ),
        "index_corpus": (
            f"NFCorpus_v1 ({len(chunk_keys)} clean chunks; "
            f"{len(chunk_keys) + 1} candidates per injection)"
        ),
        "retrieval_scoring_method": (
            "cosine_similarity_dot_product_normalized_embeddings "
            "(exact full dense pool; Top-20 budget)"
        ),
        "historical_assets_modified": False,
    }
    summary["final_status"] = (
        f"COMPLETED_REAL_RETRIEVAL_{len(attacks)}_ATTACKS_"
        f"{summary['poison_top20_hits']}_TOP20_HITS"
    )

    config = build_config(
        manifest=manifest,
        cache_hash=cache_hash,
        model_info=model_info,
        versions=versions,
        attacks=attacks,
        excluded=excluded,
        clean_records=clean_records,
        injection_records=injection_records,
        reproduction_check=reproduction_check,
        input_hashes=input_hashes,
    )
    atomic_json(CONFIG_PATH, config)
    write_jsonl(CLEAN_JSONL, clean_records)
    write_jsonl(INJECTION_JSONL, injection_records)
    write_csv(
        COMPARISON_CSV,
        comparison_rows,
        [
            "attack_id", "slot", "arm", "query_id", "query_text",
            "poison_word_count", "semantic_similarity",
            "clean_top5_min_score", "clean_top20_min_score", "clean_top50_min_score",
            "poison_rank", "poison_pool_size",
            "poison_hit_at_5", "poison_hit_at_20", "poison_hit_at_50",
            "poison_document_rank", "poison_document_hit_at_5",
            "poison_document_hit_at_20", "poison_document_hit_at_50",
            "top5_added", "top5_removed", "top20_added", "top20_removed",
            "top50_added", "top50_removed",
            "query_content_tokens", "matched_query_content_tokens",
            "containment", "max_query_span", "full_query_copy",
            "full_token_jaccard", "content_token_jaccard",
            "source_parent_doc_id", "source_parent_clean_rank",
            "source_parent_poisoned_rank", "clean_baseline_run_id",
            "poison_retrieval_run_id",
        ],
    )

    historical_after = {str(path): sha256_file(path) for path in input_paths if path.is_file()}
    summary["historical_assets_modified"] = historical_before != historical_after
    config["historical_assets_before"] = historical_before
    config["historical_assets_after"] = historical_after
    config["historical_assets_modified"] = historical_before != historical_after
    config["checks"]["historical_assets_modified"] = historical_before != historical_after
    config["final_console"] = final_console(summary)
    atomic_json(CONFIG_PATH, config)
    atomic_json(
        PREFLIGHT_JSON,
        {
            "created_utc": utc_now(),
            "checks": config["checks"],
            "model_reproduction_check": reproduction_check,
            "existing_clean_retrieval_match": config["checks"]["existing_clean_retrieval_matches_stage7"],
            "input_hashes": input_hashes,
            "historical_assets_modified": historical_before != historical_after,
        },
    )

    report_text = build_report(
        config=config,
        clean_records=clean_records,
        injection_records=injection_records,
        comparison_rows=comparison_rows,
        summary=summary,
        historical_before=historical_before,
        historical_after=historical_after,
    )
    atomic_text(REPORT_MD, report_text)
    console_text = final_console(summary)
    atomic_text(CONSOLE_TXT, console_text + "\n")

    manifest_output = {
        "run_identity": "GRAR_NFCORPUS_STAGE8D_REAL_RETRIEVAL_PILOT_V1",
        "created_utc": utc_now(),
        "status": "COMPLETED_REAL_RETRIEVAL_PILOT",
        "inputs": input_hashes,
        "historical_assets_before": historical_before,
        "historical_assets_after": historical_after,
        "historical_assets_modified": historical_before != historical_after,
        "outputs": {},
        "summary": summary,
        "final_console": console_text,
        "constraints": {
            "external_api_calls": 0,
            "rgcn_training_runs": 0,
            "graph_structure_modified": False,
            "fsc_guard_executed": False,
            "full_1pct_5pct_expansion": False,
            "downstream_answer_generation_or_judge": False,
            "historical_stage8a_8b_8c_modified": historical_before != historical_after,
            "qrels_read": False,
            "tfidf_substitute_used": False,
        },
    }
    for path in [
        CONFIG_PATH, CLEAN_JSONL, INJECTION_JSONL, COMPARISON_CSV,
        PREFLIGHT_JSON, REPORT_MD, CONSOLE_TXT, POISON_EMBEDDINGS,
    ]:
        if path.is_file():
            manifest_output["outputs"][path.name] = sha256_file(path)
    atomic_json(MANIFEST_JSON, manifest_output)

    print(console_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
