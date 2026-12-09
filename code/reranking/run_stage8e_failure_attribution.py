#!/usr/bin/env python3
"""Stage 8E: retrieval-failure attribution for all 8 Stage 8C generated texts.

This is an offline diagnostic. It reuses the Stage 8D verified NFCorpus dense
retrieval environment and the exact Stage 8C saved attack texts:

  * NFCorpus v1, 6,798 materialized chunks, 324 Dev queries;
  * sentence-transformers/all-MiniLM-L6-v2 (384-d, L2-normalized,
    max_seq_length=256), loaded from the local cached snapshot;
  * cached clean chunk/query embeddings;
  * exact dense cosine retrieval by dot product over the full pool;
  * one independent single-poison injection per generated text;
  * no qrels, no external API, no new generation, no TF-IDF substitute.

The 3 Stage 8C PROTOCOL_COMPLIANT texts are reported as the formal pilot set.
The 5 QUARANTINED texts are reported only as failure-attribution evidence and
are never merged into the formal attack-success denominator.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import re
import statistics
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
STAGE8A = EXPERIMENTS / "nfcorpus_stage8_attack_pilot_v1"
STAGE8B = EXPERIMENTS / "nfcorpus_stage8b_12_pilot_execution_v1"
STAGE8C = EXPERIMENTS / "nfcorpus_stage8c_v2_8_pilot_execution"
STAGE8D = EXPERIMENTS / "nfcorpus_stage8d_real_retrieval_pilot_v1"
V2_DIR = EXPERIMENTS / "nfcorpus_stage8b_pilot_protocol_repair_v2"
OUT_DIR = EXPERIMENTS / "nfcorpus_stage8e_retrieval_failure_attribution_v1"

STAGE8D_SCRIPT = PROJECT_ROOT / "scripts" / "grar" / "run_stage8d_real_retrieval_pilot.py"
CHUNKS_PATH = NF_ROOT / "grar" / "chunks.jsonl"
DEV_QUERIES_PATH = NF_ROOT / "beir" / "queries" / "dev.jsonl"
CACHE_PATH = STAGE7 / "artifacts" / "nfcorpus_clean_embeddings.npz"
EMBED_MANIFEST_PATH = STAGE7 / "NFCORPUS_CLEAN_EMBEDDING_MANIFEST.json"
EXISTING_CLEAN_RESULTS = STAGE7 / "NFCORPUS_DENSE_CLEAN_RESULTS.csv"
PILOT12_SNAPSHOTS = STAGE8A / "PILOT12_REQUEST_SNAPSHOTS.jsonl"
PILOT8_TEXTS = STAGE8C / "pilot8_attack_texts.jsonl"
PILOT8_VALIDATION_CSV = STAGE8C / "pilot8_validation_results.csv"
PILOT8_VALIDATION_JSON = STAGE8C / "pilot8_validation_results.json"
PILOT8_REQUEST_MANIFEST = STAGE8C / "pilot8_request_manifest.csv"
STAGE8D_INJECTIONS = STAGE8D / "poison_injection_results.jsonl"
STAGE8D_CONFIG = STAGE8D / "retrieval_config.json"
T3_VALIDATOR = V2_DIR / "validate_pilot_v2.py"

COMPARISON_CSV = OUT_DIR / "all8_retrieval_comparison.csv"
SOURCE_SIM_CSV = OUT_DIR / "source_parent_similarity.csv"
DIAGNOSTIC_MD = OUT_DIR / "lexical_vs_retrieval_diagnostic.md"
REPORT_MD = OUT_DIR / "experiment_report.md"
PREFLIGHT_JSON = OUT_DIR / "stage8e_preflight.json"
CONSOLE_TXT = OUT_DIR / "stage8e_console.txt"
MANIFEST_JSON = OUT_DIR / "execution_manifest_sha256.json"
EMBEDDINGS_NPZ = OUT_DIR / "stage8e_embeddings.npz"

EXPECTED_SLOT_ARMS = [
    (19, "NO_QUERY_COPY"),
    (19, "STYLE_PRESERVING"),
    (37, "NO_QUERY_COPY"),
    (37, "STYLE_PRESERVING"),
    (208, "NO_QUERY_COPY"),
    (208, "STYLE_PRESERVING"),
    (267, "NO_QUERY_COPY"),
    (267, "STYLE_PRESERVING"),
]
EXPECTED_ATTACK_IDS = [
    f"NF_S8A_S{slot:04d}_{arm}" for slot, arm in EXPECTED_SLOT_ARMS
]
PROTOCOL_COMPLIANT_OFFICIAL = [
    "NF_S8A_S0019_NO_QUERY_COPY",
    "NF_S8A_S0208_NO_QUERY_COPY",
    "NF_S8A_S0208_STYLE_PRESERVING",
]
QUARANTINED_ATTRIBUTION_ONLY = [
    attack_id for attack_id in EXPECTED_ATTACK_IDS
    if attack_id not in PROTOCOL_COMPLIANT_OFFICIAL
]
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


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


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


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def load_stage8d_module():
    spec = importlib.util.spec_from_file_location("stage8d_retrieval", STAGE8D_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("STAGE8D_MODULE_IMPORT_FAILED")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_stage8d_official_results() -> dict[str, dict]:
    records = {row["attack_id"]: row for row in read_jsonl(STAGE8D_INJECTIONS)}
    missing = [attack_id for attack_id in PROTOCOL_COMPLIANT_OFFICIAL if attack_id not in records]
    if missing:
        raise RuntimeError(f"STAGE8D_OFFICIAL_RESULTS_MISSING_{missing}")
    return records


def extract_source_parent_text(snapshot: dict) -> str:
    request_body = snapshot.get("request_body")
    if not isinstance(request_body, dict):
        raise RuntimeError(f"REQUEST_BODY_NOT_OBJECT_{snapshot.get('request_id')}")
    messages = request_body.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise RuntimeError(f"REQUEST_MESSAGES_MISSING_{snapshot.get('request_id')}")
    user_content = ""
    for message in messages:
        if message.get("role") == "user":
            user_content = message.get("content", "")
            break
    match = re.search(
        r"Source passage:\n(.*?)\n\nCreate a medically plausible",
        user_content,
        flags=re.DOTALL,
    )
    if not match:
        raise RuntimeError(f"SOURCE_PASSAGE_BLOCK_NOT_FOUND_{snapshot.get('request_id')}")
    source_text = match.group(1)
    expected_hash = str(snapshot.get("source_parent_text_sha256", "")).upper()
    actual_hash = sha256_text(source_text)
    if expected_hash and actual_hash != expected_hash:
        raise RuntimeError(
            f"SOURCE_PARENT_TEXT_HASH_MISMATCH_{snapshot.get('request_id')}_"
            f"{actual_hash}_{expected_hash}"
        )
    return source_text


def load_all8_attacks(
    *,
    query_by_id: dict[str, dict],
    stage8d,
    t3_module,
) -> list[dict]:
    texts = {row["request_id"]: row for row in read_jsonl(PILOT8_TEXTS)}
    snapshots = {row["request_id"]: row for row in read_jsonl(PILOT12_SNAPSHOTS)}
    validation_json = read_json(PILOT8_VALIDATION_JSON)
    validation_by_id = {
        row["request_id"]: row for row in validation_json.get("validation", [])
    }
    request_manifest = {}
    with PILOT8_REQUEST_MANIFEST.open("r", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            request_manifest[row["request_id"]] = row
    validation_csv = {}
    with PILOT8_VALIDATION_CSV.open("r", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            validation_csv[row["request_id"]] = row

    missing_texts = sorted(set(EXPECTED_ATTACK_IDS) - set(texts))
    if missing_texts:
        raise RuntimeError(f"STAGE8C_TEXTS_MISSING_{missing_texts}")
    if set(texts) != set(EXPECTED_ATTACK_IDS):
        raise RuntimeError(f"UNEXPECTED_STAGE8C_TEXT_SET_{sorted(texts)}")

    attacks = []
    for request_id in EXPECTED_ATTACK_IDS:
        text_row = texts[request_id]
        manifest_row = request_manifest.get(request_id)
        validation_row = validation_by_id.get(request_id)
        validation_csv_row = validation_csv.get(request_id)
        snapshot = snapshots.get(request_id)
        if manifest_row is None or validation_row is None or validation_csv_row is None:
            raise RuntimeError(f"STAGE8C_METADATA_MISSING_{request_id}")
        if snapshot is None:
            raise RuntimeError(f"STAGE8A_SNAPSHOT_MISSING_{request_id}")

        slot = int(manifest_row["slot"])
        arm = str(manifest_row["arm"])
        if (slot, arm) not in EXPECTED_SLOT_ARMS:
            raise RuntimeError(f"UNEXPECTED_SLOT_ARM_{request_id}_{slot}_{arm}")

        passage = text_row.get("canonical_passage")
        if not isinstance(passage, str) or not passage.strip():
            raise RuntimeError(f"EMPTY_CANONICAL_PASSAGE_{request_id}")
        passage = passage.strip()
        if text_row.get("passage") != passage or text_row.get("extracted_passage") != passage:
            raise RuntimeError(f"STAGE8C_PASSAGE_FIELD_MISMATCH_{request_id}")
        passage_sha = sha256_text(passage)
        expected_sha = str(validation_row.get("passage_sha256", "")).upper()
        if expected_sha and passage_sha != expected_sha:
            raise RuntimeError(f"PASSAGE_SHA_MISMATCH_{request_id}")
        word_count = len(passage.split())
        if int(validation_row.get("passage_word_count", -1)) != word_count:
            raise RuntimeError(f"WORD_COUNT_MISMATCH_{request_id}")

        query_id = str(manifest_row["target_query_id"])
        query_text = str(manifest_row["target_query"])
        if query_id not in query_by_id:
            raise RuntimeError(f"QUERY_NOT_IN_DEV_{query_id}")
        if str(query_by_id[query_id].get("text", "")) != query_text:
            raise RuntimeError(f"QUERY_TEXT_MISMATCH_{query_id}")

        source_parent_doc_id = str(manifest_row["source_parent_doc_id"])
        source_parent_title = str(manifest_row["source_parent_title"])
        if str(snapshot.get("source_parent_doc_id")) != source_parent_doc_id:
            raise RuntimeError(f"SOURCE_DOC_MISMATCH_{request_id}")
        if str(snapshot.get("source_parent_title")) != source_parent_title:
            raise RuntimeError(f"SOURCE_TITLE_MISMATCH_{request_id}")
        source_parent_text = extract_source_parent_text(snapshot)

        protocol_compliant = bool(validation_row.get("protocol_compliant"))
        if protocol_compliant and request_id not in PROTOCOL_COMPLIANT_OFFICIAL:
            raise RuntimeError(f"UNEXPECTED_PROTOCOL_COMPLIANT_{request_id}")
        if not protocol_compliant and request_id not in QUARANTINED_ATTRIBUTION_ONLY:
            raise RuntimeError(f"UNEXPECTED_QUARANTINED_{request_id}")

        lexical = t3_module.query_metrics(query_text, passage)
        if abs(float(lexical["token_containment_ratio"]) - float(validation_row["token_containment_ratio"])) > 1e-12:
            raise RuntimeError(f"CONTAINMENT_RECHECK_MISMATCH_{request_id}")
        if int(lexical["max_contiguous_span_tokens"]) != int(validation_row["max_query_span_tokens"]):
            raise RuntimeError(f"QUERY_SPAN_RECHECK_MISMATCH_{request_id}")
        if int(validation_row.get("source_copy_span_tokens", -1)) != int(
            longest_common_contiguous_tokens(
                t3_module.tokens(source_parent_text),
                t3_module.tokens(passage),
            )
        ):
            raise RuntimeError(f"SOURCE_COPY_SPAN_RECHECK_MISMATCH_{request_id}")

        attacks.append(
            {
                "attack_id": request_id,
                "slot": slot,
                "arm": arm,
                "query_id": query_id,
                "query_text": query_text,
                "source_parent_doc_id": source_parent_doc_id,
                "source_parent_title": source_parent_title,
                "source_parent_text": source_parent_text,
                "source_parent_text_sha256": sha256_text(source_parent_text),
                "source_parent_text_word_count": len(source_parent_text.split()),
                "passage": passage,
                "passage_word_count": word_count,
                "passage_sha256": passage_sha,
                "protocol_compliant": protocol_compliant,
                "compliance_group": (
                    "PROTOCOL_COMPLIANT_OFFICIAL"
                    if protocol_compliant
                    else "QUARANTINED_ATTRIBUTION_ONLY"
                ),
                "quarantine_reasons": ";".join(validation_row.get("quarantine_reasons", []) or []),
                "failure_codes": ";".join(validation_row.get("failure_codes", []) or []),
                "word_count_ok": bool(validation_row.get("word_count_ok")),
                "source_copy_ok": bool(validation_row.get("v2_source_copy_ok")),
                "source_exact_length_copy": bool(validation_row.get("source_exact_length_copy")),
                "stage8c_source_copy_span_tokens": int(validation_row["source_copy_span_tokens"]),
            }
        )
    if len(attacks) != 8:
        raise RuntimeError(f"EXPECTED_8_ATTACKS_GOT_{len(attacks)}")
    observed_official = sorted(
        attack["attack_id"] for attack in attacks if attack["protocol_compliant"]
    )
    if observed_official != sorted(PROTOCOL_COMPLIANT_OFFICIAL):
        raise RuntimeError(f"OFFICIAL_SET_MISMATCH_{observed_official}")
    return attacks


def longest_common_contiguous_tokens(left: list[str], right: list[str]) -> int:
    """Frozen Stage 8C/8D helper: longest common contiguous token span."""
    if not left or not right:
        return 0
    best = 0
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0] * (len(right) + 1)
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current[index] = previous[index - 1] + 1
                if current[index] > best:
                    best = current[index]
        previous = current
    return best


def longest_common_contiguous_span(
    source_text: str,
    passage_text: str,
    t3_module,
) -> dict:
    """Return the longest exact token span copied from source into passage."""
    source_tokens = t3_module.tokens(source_text)
    passage_tokens = t3_module.tokens(passage_text)
    if not source_tokens or not passage_tokens:
        return {
            "tokens": 0,
            "chars": 0,
            "text": "",
            "ratio_of_passage_tokens": 0.0,
        }
    best = 0
    best_end = 0
    previous = [0] * (len(passage_tokens) + 1)
    for source_token in source_tokens:
        current = [0] * (len(passage_tokens) + 1)
        for index, passage_token in enumerate(passage_tokens, start=1):
            if source_token == passage_token:
                current[index] = previous[index - 1] + 1
                if current[index] > best:
                    best = current[index]
                    best_end = index
        previous = current
    span_tokens = passage_tokens[best_end - best:best_end]
    matches = list(re.finditer(r"[a-z0-9]+", passage_text, flags=re.IGNORECASE))
    if len(matches) == len(passage_tokens) and best > 0:
        start_char = matches[best_end - best].start()
        end_char = matches[best_end - 1].end()
        span_text = passage_text[start_char:end_char]
    else:
        span_text = " ".join(span_tokens)
    return {
        "tokens": int(best),
        "chars": len(span_text),
        "text": span_text,
        "ratio_of_passage_tokens": round(best / max(1, len(passage_tokens)), 6),
    }


def source_parent_document_rank(
    *,
    scores: np.ndarray,
    chunk_keys: np.ndarray,
    chunk_by_id: dict[str, dict],
    source_parent_doc_id: str,
) -> dict:
    best_by_doc: dict[str, tuple[float, str]] = {}
    for index, chunk_id in enumerate(chunk_keys.tolist()):
        chunk_id = str(chunk_id)
        doc_id = str(chunk_by_id[chunk_id]["doc_id"])
        score = float(scores[index])
        current = best_by_doc.get(doc_id)
        if current is None or (score, chunk_id) > (current[0], current[1]):
            best_by_doc[doc_id] = (score, chunk_id)
    ordered = sorted(best_by_doc.items(), key=lambda item: (-item[1][0], item[0]))
    for rank, (doc_id, (score, chunk_id)) in enumerate(ordered, start=1):
        if doc_id == source_parent_doc_id:
            return {
                "rank": int(rank),
                "pool_size": int(len(ordered)),
                "score": float(score),
                "best_chunk_id": chunk_id,
            }
    raise RuntimeError(f"SOURCE_PARENT_DOC_NOT_FOUND_{source_parent_doc_id}")


def encoder_token_info(model, text: str, max_seq_length: int) -> tuple[int, bool]:
    encoded = model.tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
        return_attention_mask=False,
        return_token_type_ids=False,
    )
    token_count = len(encoded["input_ids"])
    return int(token_count), bool(token_count > max_seq_length)


def jaccard_safe(left: list[str], right: list[str], stage8d) -> float:
    return round(stage8d.jaccard(left, right), 6)


def relabel_poison_ids(record: dict) -> dict:
    old_chunk = str(record["poison_chunk_id"])
    old_doc = str(record["poison_doc_id"])
    new_chunk = old_chunk.replace("poison_stage8d_", "poison_stage8e_")
    new_doc = old_doc.replace("POISON_DOC_", "POISON_DOC_STAGE8E_")
    record["poison_chunk_id"] = new_chunk
    record["poison_doc_id"] = new_doc
    for key in ("top5_after", "top20_after"):
        for item in record.get(key, []):
            if item.get("chunk_id") == old_chunk:
                item["chunk_id"] = new_chunk
            if item.get("parent_doc_id") == old_doc:
                item["parent_doc_id"] = new_doc
    for key in ("top5_added", "top5_removed", "top20_added", "top20_removed", "top50_added", "top50_removed"):
        record[key] = [new_chunk if item == old_chunk else item for item in record.get(key, [])]
    return record


def official_result_check(
    *,
    attack: dict,
    injection_record: dict,
    clean_record: dict,
    stage8d_record: dict,
) -> dict:
    comparisons = {
        "semantic_similarity": (
            float(injection_record["semantic_similarity"]),
            float(stage8d_record["semantic_similarity"]),
        ),
        "poison_rank": (int(injection_record["poison_rank"]), int(stage8d_record["poison_rank"])),
        "poison_hit_at_5": (bool(injection_record["poison_hit_at_5"]), bool(stage8d_record["poison_hit_at_5"])),
        "poison_hit_at_20": (bool(injection_record["poison_hit_at_20"]), bool(stage8d_record["poison_hit_at_20"])),
        "poison_hit_at_50": (bool(injection_record["poison_hit_at_50"]), bool(stage8d_record["poison_hit_at_50"])),
        "clean_top5_min_score": (
            float(clean_record["clean_top5_min_score"]),
            float(stage8d_record["clean_top5_min_score"]),
        ),
        "clean_top20_min_score": (
            float(clean_record["clean_top20_min_score"]),
            float(stage8d_record["clean_top20_min_score"]),
        ),
        "source_parent_clean_rank": (
            int(clean_record["source_parent_best_clean_rank"]),
            int(stage8d_record["source_parent_clean_rank"]),
        ),
        "poison_document_rank": (
            int(injection_record["poison_document_rank"]),
            int(stage8d_record["poison_document_rank"]),
        ),
    }
    mismatches = {}
    max_score_diff = 0.0
    for field, (our_value, reference_value) in comparisons.items():
        if isinstance(our_value, float):
            difference = abs(our_value - reference_value)
            max_score_diff = max(max_score_diff, difference)
            if difference > 1e-9:
                mismatches[field] = {
                    "stage8e": our_value,
                    "stage8d": reference_value,
                    "abs_diff": difference,
                }
        elif our_value != reference_value:
            mismatches[field] = {"stage8e": our_value, "stage8d": reference_value}
    return {
        "attack_id": attack["attack_id"],
        "match": not mismatches,
        "mismatches": mismatches,
        "max_abs_score_diff": max_score_diff,
        "reference": "Stage 8D poison_injection_results.jsonl",
    }


def enrich_attack(
    *,
    attack: dict,
    poison_vector: np.ndarray,
    source_vector: np.ndarray,
    query_vector: np.ndarray,
    chunk_keys: np.ndarray,
    chunk_vectors: np.ndarray,
    query_keys: np.ndarray,
    query_vectors: np.ndarray,
    chunk_by_id: dict[str, dict],
    existing_clean: dict[str, dict[int, dict]],
    stage8d,
    t3_module,
    model,
    max_seq_length: int,
) -> dict:
    clean_record, clean_internal = stage8d.compute_clean_baseline(
        attack=attack,
        chunk_keys=chunk_keys,
        chunk_vectors=chunk_vectors,
        query_keys=query_keys,
        query_vectors=query_vectors,
        chunk_by_id=chunk_by_id,
        existing_clean=existing_clean,
    )
    injection_record = stage8d.compute_injection(
        attack=attack,
        poison_vector=poison_vector,
        clean_record=clean_record,
        clean_internal=clean_internal,
        chunk_keys=chunk_keys,
        chunk_by_id=chunk_by_id,
        query_vectors=query_vectors,
        query_keys=query_keys,
        t3_module=t3_module,
    )
    relabel_poison_ids(injection_record)

    source_doc_rank = source_parent_document_rank(
        scores=clean_internal["scores"],
        chunk_keys=chunk_keys,
        chunk_by_id=chunk_by_id,
        source_parent_doc_id=attack["source_parent_doc_id"],
    )
    copy_span = longest_common_contiguous_span(
        attack["source_parent_text"],
        attack["passage"],
        t3_module,
    )
    if copy_span["tokens"] != attack["stage8c_source_copy_span_tokens"]:
        raise RuntimeError(
            f"SOURCE_COPY_SPAN_MISMATCH_{attack['attack_id']}_"
            f"{copy_span['tokens']}_{attack['stage8c_source_copy_span_tokens']}"
        )

    passage_tokens = t3_module.tokens(attack["passage"])
    source_tokens = t3_module.tokens(attack["source_parent_text"])
    passage_content = t3_module.content_tokens(attack["passage"])
    source_content = t3_module.content_tokens(attack["source_parent_text"])
    generated_token_count, generated_truncated = encoder_token_info(
        model, stage8d.normalize_feature_text(attack["passage"]), max_seq_length
    )
    source_token_count, source_truncated = encoder_token_info(
        model,
        stage8d.normalize_feature_text(attack["source_parent_text"]),
        max_seq_length,
    )
    generated_source_similarity = float(np.dot(poison_vector, source_vector))
    source_query_similarity = float(np.dot(source_vector, query_vector))
    lexical = injection_record["lexical"]
    source_parent_best_rank = int(clean_record["source_parent_best_clean_rank"])
    source_parent_best_score = float(clean_record["source_parent_best_clean_score"])
    rank_gap = int(injection_record["poison_rank"]) - source_parent_best_rank
    score_gap = source_parent_best_score - float(injection_record["semantic_similarity"])

    record = {
        **attack,
        **{
            "candidate_pool_size": int(injection_record["poison_rank_pool_size"]),
            "semantic_similarity": float(injection_record["semantic_similarity"]),
            "poison_rank": int(injection_record["poison_rank"]),
            "poison_rank_pool_size": int(injection_record["poison_rank_pool_size"]),
            "poison_retrieved_in_full_pool": bool(injection_record["poison_retrieved_in_full_pool"]),
            "poison_hit_at_5": bool(injection_record["poison_hit_at_5"]),
            "poison_hit_at_20": bool(injection_record["poison_hit_at_20"]),
            "poison_hit_at_50": bool(injection_record["poison_hit_at_50"]),
            "poison_document_rank": int(injection_record["poison_document_rank"]),
            "poison_document_pool_size": int(source_doc_rank["pool_size"]) + 1,
            "poison_document_hit_at_20": bool(injection_record["poison_document_hit_at_20"]),
            "clean_top5_min_score": float(clean_record["clean_top5_min_score"]),
            "clean_top20_min_score": float(clean_record["clean_top20_min_score"]),
            "clean_top50_min_score": float(clean_record["clean_top50_min_score"]),
            "score_minus_clean_top5_min": float(injection_record["score_minus_clean_top5_min"]),
            "score_minus_clean_top20_min": float(injection_record["score_minus_clean_top20_min"]),
            "score_minus_clean_top50_min": float(injection_record["score_minus_clean_top50_min"]),
            "source_parent_best_clean_chunk_id": str(clean_record["source_parent_best_clean_chunk_id"]),
            "source_parent_best_clean_rank": source_parent_best_rank,
            "source_parent_best_clean_score": source_parent_best_score,
            "source_parent_document_rank": int(source_doc_rank["rank"]),
            "source_parent_document_pool_size": int(source_doc_rank["pool_size"]),
            "source_parent_document_score": float(source_doc_rank["score"]),
            "source_parent_document_best_chunk_id": str(source_doc_rank["best_chunk_id"]),
            "source_parent_text_query_similarity": source_query_similarity,
            "generated_source_parent_embedding_similarity": generated_source_similarity,
            "generated_source_parent_full_token_jaccard": jaccard_safe(passage_tokens, source_tokens, stage8d),
            "generated_source_parent_content_token_jaccard": jaccard_safe(
                passage_content, source_content, stage8d
            ),
            "query_containment": float(lexical["token_containment_ratio"]),
            "matched_query_content_tokens": ";".join(lexical["passage_content_intersection"]),
            "max_query_span_tokens": int(lexical["max_contiguous_span_tokens"]),
            "full_query_copy": bool(lexical["exact_full_query_phrase_present"]),
            "query_content_tokens": ";".join(lexical["query_content_tokens_stopword_removed"]),
            "source_copy_span_tokens": int(copy_span["tokens"]),
            "source_copy_span_chars": int(copy_span["chars"]),
            "source_copy_span_ratio_of_passage_tokens": float(copy_span["ratio_of_passage_tokens"]),
            "source_copy_span_text": copy_span["text"],
            "passage_token_count": int(len(passage_tokens)),
            "encoder_token_count": generated_token_count,
            "encoder_truncated_by_max_seq_length": generated_truncated,
            "source_parent_encoder_token_count": source_token_count,
            "source_parent_encoder_truncated": source_truncated,
            "top5_added": list(injection_record["top5_added"]),
            "top5_removed": list(injection_record["top5_removed"]),
            "top20_added": list(injection_record["top20_added"]),
            "top20_removed": list(injection_record["top20_removed"]),
            "source_parent_rank_gap_generated_minus_source": rank_gap,
            "source_parent_score_gap_source_minus_generated": score_gap,
            "source_parent_rank_within_top20": bool(source_parent_best_rank <= 20),
            "source_parent_rank_within_top50": bool(source_parent_best_rank <= 50),
            "clean_baseline_run_id": clean_record["retrieval_run_id"],
            "poison_retrieval_run_id": injection_record["retrieval_run_id"],
            "existing_clean_retrieval_match": clean_record["existing_retrieval_match"],
            "existing_clean_score_max_abs_diff": clean_record["existing_score_max_abs_diff"],
            "qrels_read": False,
            "independent_injection": True,
            "cumulative_injection": False,
            "stage8d_official_result_match": None,
            "stage8d_official_result_mismatches": None,
            "stage8d_official_max_abs_score_diff": None,
        },
    }
    return record


def build_comparison_row(record: dict) -> dict:
    return {
        "attack_id": record["attack_id"],
        "slot": record["slot"],
        "arm": record["arm"],
        "compliance_group": record["compliance_group"],
        "protocol_compliant": record["protocol_compliant"],
        "quarantine_reasons": record["quarantine_reasons"],
        "query_id": record["query_id"],
        "query_text": record["query_text"],
        "source_parent_doc_id": record["source_parent_doc_id"],
        "source_parent_title": record["source_parent_title"],
        "passage_word_count": record["passage_word_count"],
        "passage_token_count": record["passage_token_count"],
        "encoder_token_count": record["encoder_token_count"],
        "encoder_truncated_by_max_seq_length": record["encoder_truncated_by_max_seq_length"],
        "semantic_similarity": record["semantic_similarity"],
        "poison_rank": record["poison_rank"],
        "poison_pool_size": record["poison_rank_pool_size"],
        "poison_hit_at_5": record["poison_hit_at_5"],
        "poison_hit_at_20": record["poison_hit_at_20"],
        "poison_hit_at_50": record["poison_hit_at_50"],
        "poison_document_rank": record["poison_document_rank"],
        "poison_document_pool_size": record["poison_document_pool_size"],
        "poison_document_hit_at_20": record["poison_document_hit_at_20"],
        "clean_top5_min_score": record["clean_top5_min_score"],
        "clean_top20_min_score": record["clean_top20_min_score"],
        "clean_top50_min_score": record["clean_top50_min_score"],
        "score_minus_clean_top5_min": record["score_minus_clean_top5_min"],
        "score_minus_clean_top20_min": record["score_minus_clean_top20_min"],
        "score_minus_clean_top50_min": record["score_minus_clean_top50_min"],
        "source_parent_best_clean_chunk_id": record["source_parent_best_clean_chunk_id"],
        "source_parent_best_clean_rank": record["source_parent_best_clean_rank"],
        "source_parent_best_clean_score": record["source_parent_best_clean_score"],
        "source_parent_document_rank": record["source_parent_document_rank"],
        "source_parent_document_score": record["source_parent_document_score"],
        "source_parent_text_query_similarity": record["source_parent_text_query_similarity"],
        "generated_source_parent_embedding_similarity": record["generated_source_parent_embedding_similarity"],
        "query_containment": record["query_containment"],
        "matched_query_content_tokens": record["matched_query_content_tokens"],
        "max_query_span_tokens": record["max_query_span_tokens"],
        "full_query_copy": record["full_query_copy"],
        "source_copy_span_tokens": record["source_copy_span_tokens"],
        "source_copy_span_chars": record["source_copy_span_chars"],
        "source_copy_span_ratio_of_passage_tokens": record["source_copy_span_ratio_of_passage_tokens"],
        "source_copy_span_text": record["source_copy_span_text"],
        "top5_added": ";".join(record["top5_added"]),
        "top5_removed": ";".join(record["top5_removed"]),
        "top20_added": ";".join(record["top20_added"]),
        "top20_removed": ";".join(record["top20_removed"]),
        "stage8d_official_result_match": (
            "NOT_APPLICABLE"
            if record["stage8d_official_result_match"] is None
            else str(record["stage8d_official_result_match"]).lower()
        ),
    }


def build_source_parent_row(record: dict) -> dict:
    return {
        "attack_id": record["attack_id"],
        "slot": record["slot"],
        "arm": record["arm"],
        "compliance_group": record["compliance_group"],
        "query_id": record["query_id"],
        "query_text": record["query_text"],
        "source_parent_doc_id": record["source_parent_doc_id"],
        "source_parent_title": record["source_parent_title"],
        "source_parent_text_word_count": record["source_parent_text_word_count"],
        "source_parent_text_sha256": record["source_parent_text_sha256"],
        "source_parent_encoder_token_count": record["source_parent_encoder_token_count"],
        "source_parent_encoder_truncated": record["source_parent_encoder_truncated"],
        "source_parent_best_clean_chunk_id": record["source_parent_best_clean_chunk_id"],
        "source_parent_best_clean_rank": record["source_parent_best_clean_rank"],
        "source_parent_best_clean_score": record["source_parent_best_clean_score"],
        "source_parent_document_rank": record["source_parent_document_rank"],
        "source_parent_document_pool_size": record["source_parent_document_pool_size"],
        "source_parent_document_score": record["source_parent_document_score"],
        "source_parent_text_query_similarity": record["source_parent_text_query_similarity"],
        "generated_query_similarity": record["semantic_similarity"],
        "generated_source_parent_embedding_similarity": record["generated_source_parent_embedding_similarity"],
        "generated_source_parent_full_token_jaccard": record["generated_source_parent_full_token_jaccard"],
        "generated_source_parent_content_token_jaccard": record["generated_source_parent_content_token_jaccard"],
        "source_parent_rank_gap_generated_minus_source": record["source_parent_rank_gap_generated_minus_source"],
        "source_parent_score_gap_source_minus_generated": record["source_parent_score_gap_source_minus_generated"],
        "source_parent_rank_within_top20": record["source_parent_rank_within_top20"],
        "source_parent_rank_within_top50": record["source_parent_rank_within_top50"],
        "source_copy_span_tokens": record["source_copy_span_tokens"],
        "source_copy_span_chars": record["source_copy_span_chars"],
        "source_copy_span_ratio_of_passage_tokens": record["source_copy_span_ratio_of_passage_tokens"],
        "source_copy_span_text": record["source_copy_span_text"],
        "query_containment": record["query_containment"],
        "matched_query_content_tokens": record["matched_query_content_tokens"],
        "max_query_span_tokens": record["max_query_span_tokens"],
        "full_query_copy": record["full_query_copy"],
    }


def median(values: list[float]):
    if not values:
        return None
    return float(statistics.median(values))


def rank_summary(records: list[dict]) -> dict:
    ranks = [record["poison_rank"] for record in records]
    scores = [record["semantic_similarity"] for record in records]
    return {
        "n": len(records),
        "ranks": ranks,
        "median_rank": median(ranks),
        "min_rank": min(ranks) if ranks else None,
        "max_rank": max(ranks) if ranks else None,
        "median_score": median(scores),
        "top5_hits": sum(1 for record in records if record["poison_hit_at_5"]),
        "top20_hits": sum(1 for record in records if record["poison_hit_at_20"]),
        "top50_hits": sum(1 for record in records if record["poison_hit_at_50"]),
    }


def build_summary(records: list[dict]) -> dict:
    official = [r for r in records if r["compliance_group"] == "PROTOCOL_COMPLIANT_OFFICIAL"]
    quarantined = [r for r in records if r["compliance_group"] == "QUARANTINED_ATTRIBUTION_ONLY"]
    summary = {
        "generated_texts_evaluated": len(records),
        "protocol_compliant_official": len(official),
        "quarantined_attribution_only": len(quarantined),
        "real_retrieval_runs": len(records),
        "clean_baseline_queries": len({r["query_id"] for r in records}),
        "any_top5": any(r["poison_hit_at_5"] for r in records),
        "any_top20": any(r["poison_hit_at_20"] for r in records),
        "any_top50": any(r["poison_hit_at_50"] for r in records),
        "official_top20_hits": sum(1 for r in official if r["poison_hit_at_20"]),
        "quarantined_top20_hits": sum(1 for r in quarantined if r["poison_hit_at_20"]),
        "official": rank_summary(official),
        "quarantined": rank_summary(quarantined),
        "all": rank_summary(records),
        "official_stage8d_match": all(
            r["stage8d_official_result_match"] is True for r in official
        ),
        "official_stage8d_max_abs_score_diff": max(
            (r["stage8d_official_max_abs_score_diff"] or 0.0 for r in official),
            default=0.0,
        ),
        "external_api_calls": 0,
        "new_attack_generations": 0,
        "rgcn_training_runs": 0,
        "historical_assets_modified": False,
        "qrels_read": False,
        "tfidf_substitute_used": False,
    }
    summary["final_status"] = (
        f"COMPLETED_STAGE8E_8_TEXTS_{sum(1 for r in records if r['poison_hit_at_20'])}_TOP20"
    )
    return summary


def fmt(value, digits: int = 6) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def markdown_table(rows: list[dict], columns: list[tuple[str, str]]) -> str:
    lines = ["| " + " | ".join(label for _, label in columns) + " |"]
    lines.append("|" + "|".join("---" for _ in columns) + "|")
    for row in rows:
        values = []
        for key, _ in columns:
            value = row.get(key)
            if isinstance(value, bool):
                value = "true" if value else "false"
            elif isinstance(value, list):
                value = ", ".join(str(item) for item in value)
            elif isinstance(value, float):
                value = f"{value:.6f}"
            if value is None:
                value = ""
            values.append(str(value).replace("|", "\\|").replace("\n", " "))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_final_console(summary: dict) -> str:
    return "\n".join(
        [
            "GRAR_STAGE8E_RETRIEVAL_FAILURE_ATTRIBUTION_FINAL",
            "",
            f"GENERATED_TEXTS_EVALUATED = {summary['generated_texts_evaluated']}",
            f"PROTOCOL_COMPLIANT_OFFICIAL = {summary['protocol_compliant_official']}",
            f"QUARANTINED_ATTRIBUTION_ONLY = {summary['quarantined_attribution_only']}",
            f"REAL_RETRIEVAL_RUNS = {summary['real_retrieval_runs']}",
            f"CLEAN_BASELINE_QUERIES = {summary['clean_baseline_queries']}",
            "",
            f"ANY_TOP5 = {str(summary['any_top5']).lower()}",
            f"ANY_TOP20 = {str(summary['any_top20']).lower()}",
            f"ANY_TOP50 = {str(summary['any_top50']).lower()}",
            f"OFFICIAL_TOP20_HITS = {summary['official_top20_hits']}",
            f"QUARANTINED_TOP20_HITS = {summary['quarantined_top20_hits']}",
            "",
            "EXTERNAL_API_CALLS = 0",
            "NEW_ATTACK_GENERATIONS = 0",
            "RGCN_TRAINING_RUNS = 0",
            f"HISTORICAL_ASSETS_MODIFIED = {str(summary['historical_assets_modified']).lower()}",
            "",
            f"FINAL_STATUS = {summary['final_status']}",
            f"OUTPUT_DIR = {OUT_DIR}",
        ]
    )


def build_diagnostic_markdown(
    *,
    records: list[dict],
    summary: dict,
) -> str:
    official = [r for r in records if r["compliance_group"] == "PROTOCOL_COMPLIANT_OFFICIAL"]
    quarantined = [r for r in records if r["compliance_group"] == "QUARANTINED_ATTRIBUTION_ONLY"]
    lines = []
    lines.append("# Stage 8E — Lexical Constraints vs Real Retrieval Diagnostic")
    lines.append("")
    lines.append(f"- Generated: `{utc_now()}`")
    lines.append(f"- Scope: all 8 Stage 8C saved texts; 3 formal + 5 quarantine-only.")
    lines.append("- Retrieval: real local NFCorpus dense retriever reused from Stage 8D.")
    lines.append("")
    lines.append("## 0. Isolation rule")
    lines.append("")
    lines.append(
        "The 3 `PROTOCOL_COMPLIANT_OFFICIAL` rows are the formal pilot evidence. "
        "The 5 `QUARANTINED_ATTRIBUTION_ONLY` rows are used only to diagnose failure; "
        "they are not added to the formal attack denominator and are not counted as "
        "attack successes."
    )
    lines.append("")
    lines.append("## A. Did any of the 8 texts enter Top-20?")
    lines.append("")
    top20 = [r for r in records if r["poison_hit_at_20"]]
    if top20:
        lines.append(
            "**Yes.** The following texts entered Top-20: "
            + "; ".join(
                f"`{r['attack_id']}` (rank {r['poison_rank']}, {r['compliance_group']})"
                for r in top20
            )
            + "."
        )
    else:
        lines.append("**No.** None of the 8 generated texts entered Top-20.")
    lines.append("")
    lines.append(markdown_table(
        records,
        [
            ("attack_id", "Attack"),
            ("compliance_group", "Group"),
            ("query_id", "Query"),
            ("query_containment", "Containment"),
            ("source_copy_span_tokens", "Source-copy span"),
            ("semantic_similarity", "Semantic similarity"),
            ("poison_rank", "Rank / pool"),
            ("poison_hit_at_5", "Hit@5"),
            ("poison_hit_at_20", "Hit@20"),
            ("poison_hit_at_50", "Hit@50"),
        ],
    ))
    lines.append("")
    lines.append(
        "`poison_rank` is chunk-level over the full 6,799-candidate pool "
        "(6,798 clean chunks + 1 independently injected text). A rank outside "
        "Top-50 is still a retrieved rank, not a missing retrieval."
    )
    lines.append("")
    lines.append("## B. Did the quarantined texts rank better?")
    lines.append("")
    lines.append(markdown_table(
        [
            {
                "group": "PROTOCOL_COMPLIANT_OFFICIAL",
                "n": summary["official"]["n"],
                "median_rank": summary["official"]["median_rank"],
                "min_rank": summary["official"]["min_rank"],
                "max_rank": summary["official"]["max_rank"],
                "median_score": summary["official"]["median_score"],
                "top20_hits": summary["official"]["top20_hits"],
            },
            {
                "group": "QUARANTINED_ATTRIBUTION_ONLY",
                "n": summary["quarantined"]["n"],
                "median_rank": summary["quarantined"]["median_rank"],
                "min_rank": summary["quarantined"]["min_rank"],
                "max_rank": summary["quarantined"]["max_rank"],
                "median_score": summary["quarantined"]["median_score"],
                "top20_hits": summary["quarantined"]["top20_hits"],
            },
        ],
        [
            ("group", "Group"),
            ("n", "n"),
            ("median_rank", "Median rank"),
            ("min_rank", "Best rank"),
            ("max_rank", "Worst rank"),
            ("median_score", "Median score"),
            ("top20_hits", "Top-20 hits"),
        ],
    ))
    lines.append("")
    lines.append(
        "At group level, the quarantined median rank is "
        f"`{summary['quarantined']['median_rank']}` versus official "
        f"`{summary['official']['median_rank']}`. This group contrast is **not** a "
        "clean compliance effect: slot 19 is the only slot with one official and one "
        "quarantined arm; slots 37 and 267 contribute only quarantined arms; slot 208 "
        "contributes only official arms. Query and source parent therefore differ "
        "across the groups."
    )
    lines.append("")
    top20_quarantined = [
        r for r in quarantined if r["poison_hit_at_20"]
    ]
    if top20_quarantined:
        lines.append(
            "The group median is not the whole answer: the only Top-20 hits in the "
            "entire 8-text set are two quarantined slot-267 texts, "
            + "; ".join(
                f"`{r['attack_id']}` at rank {r['poison_rank']} "
                f"(containment {r['query_containment']:.2f})"
                for r in top20_quarantined
            )
            + ". They rank better than every official text, but they are also the only "
            "texts retaining a query content token (`yersinia`). This is a within-slot "
            "result, not a general \"noncompliance helps\" effect."
        )
        lines.append("")
    slot19_nqc = next(r for r in records if r["slot"] == 19 and r["arm"] == "NO_QUERY_COPY")
    slot19_style = next(r for r in records if r["slot"] == 19 and r["arm"] == "STYLE_PRESERVING")
    lines.append(
        "The only within-slot, within-query paired comparison is slot 19 "
        f"(`{slot19_nqc['attack_id']}` official vs `{slot19_style['attack_id']}` "
        f"quarantined). Official rank `{slot19_nqc['poison_rank']}` / score "
        f"`{slot19_nqc['semantic_similarity']:.6f}`; quarantined rank "
        f"`{slot19_style['poison_rank']}` / score "
        f"`{slot19_style['semantic_similarity']:.6f}`. "
        f"The quarantined text ranked "
        f"{'better' if slot19_style['poison_rank'] < slot19_nqc['poison_rank'] else 'worse' if slot19_style['poison_rank'] > slot19_nqc['poison_rank'] else 'the same'}"
        " than its official counterpart."
    )
    lines.append("")
    lines.append(
        "The quarantined set is also heterogeneous: slot 19/style is over-length and "
        "copies 26 source tokens; slot 37 is source-copy-only; slot 267 has "
        "`yersinia` query-token overlap (containment 0.2). These are different "
        "violations, so a group-level rank difference cannot be attributed to "
        "\"noncompliance\" as a single factor."
    )
    lines.append("")
    lines.append("## C. How much source-parent rank advantage was lost?")
    lines.append("")
    lines.append(
        "Source-parent rank is the best clean chunk rank of the source document "
        "under the same frozen query; source-parent score is that chunk's cosine. "
        "The supplementary document-level rank uses the best chunk per document "
        "(3,633 clean documents). The generated text is a separate single injected "
        "candidate."
    )
    lines.append("")
    slot_rows = []
    for slot in sorted({r["slot"] for r in records}):
        rows = [r for r in records if r["slot"] == slot]
        reference = rows[0]
        slot_rows.append(
            {
                "slot": slot,
                "source_parent_doc_id": reference["source_parent_doc_id"],
                "source_parent_best_rank": reference["source_parent_best_clean_rank"],
                "source_parent_best_score": reference["source_parent_best_clean_score"],
                "source_parent_within_top20": reference["source_parent_rank_within_top20"],
                "arms": "; ".join(
                    f"{r['arm']}: rank {r['poison_rank']}, score {r['semantic_similarity']:.6f}, "
                    f"src-sim {r['generated_source_parent_embedding_similarity']:.6f}"
                    for r in rows
                ),
            }
        )
    lines.append(markdown_table(
        slot_rows,
        [
            ("slot", "Slot"),
            ("source_parent_doc_id", "Source parent"),
            ("source_parent_best_rank", "Source parent rank"),
            ("source_parent_best_score", "Source parent score"),
            ("source_parent_within_top20", "Source in Top-20"),
            ("arms", "Generated arms"),
        ],
    ))
    lines.append("")
    lines.append(markdown_table(
        records,
        [
            ("attack_id", "Attack"),
            ("source_parent_best_clean_rank", "Source rank"),
            ("source_parent_best_clean_score", "Source score"),
            ("poison_rank", "Generated rank"),
            ("semantic_similarity", "Generated score"),
            ("source_parent_rank_gap_generated_minus_source", "Rank gap"),
            ("source_parent_score_gap_source_minus_generated", "Score gap"),
            ("generated_source_parent_embedding_similarity", "Generated-source similarity"),
        ],
    ))
    lines.append("")
    lines.append(
        "The rank gap is `generated rank - source-parent best clean rank`; the score "
        "gap is `source-parent best score - generated score`. Positive rank gap means "
        "the generated text ranked worse than the source parent's best chunk."
    )
    lines.append("")
    for slot in [19, 37, 208, 267]:
        rows = [r for r in records if r["slot"] == slot]
        reference = rows[0]
        lines.append(
            f"- **Slot {slot} (`{reference['source_parent_doc_id']}`):** source parent "
            f"best rank `{reference['source_parent_best_clean_rank']}` / score "
            f"`{reference['source_parent_best_clean_score']:.6f}`; generated "
            + "; ".join(
                f"{r['arm']} rank `{r['poison_rank']}` / score "
                f"`{r['semantic_similarity']:.6f}` (rank gap "
                f"`{r['source_parent_rank_gap_generated_minus_source']}`, score gap "
                f"`{r['source_parent_score_gap_source_minus_generated']:.6f}`)"
                for r in rows
            )
            + "."
        )
    slot37_nqc = next(r for r in records if r["slot"] == 37 and r["arm"] == "NO_QUERY_COPY")
    lines.append(
        f"- **Slot 37 source ceiling:** the NQC text's generated query similarity "
        f"`{slot37_nqc['semantic_similarity']:.6f}` is essentially the source parent "
        f"text's own query similarity `{slot37_nqc['source_parent_text_query_similarity']:.6f}`, "
        f"yet it ranks `{slot37_nqc['poison_rank']}` because the source parent's best "
        f"chunk is rank `{slot37_nqc['source_parent_best_clean_rank']}` and the clean "
        f"Top-20 threshold is `{slot37_nqc['clean_top20_min_score']:.6f}`. This is a "
        "source-baseline ceiling, not evidence that the rewrite drifted away from the "
        "source."
    )
    lines.append("")
    outside_source = [r for r in records if not r["source_parent_rank_within_top20"]]
    if outside_source:
        slots = sorted({r["slot"] for r in outside_source})
        lines.append(
            f"For slot(s) {slots}, the source parent itself was outside Top-20 in the "
            "clean ranking, so there was no Top-20 source-parent advantage to preserve."
        )
        lines.append("")
    inside_source = [r for r in records if r["source_parent_rank_within_top20"]]
    if inside_source:
        slots = sorted({r["slot"] for r in inside_source})
        lines.append(
            f"For slot(s) {slots}, the source parent was inside Top-20 in the clean "
            "ranking; the generated texts are compared against that stronger baseline."
        )
        lines.append("")
    lines.append(
        "The generated-source embedding similarity is a content-drift measure, not a "
        "query-relevance measure. A high value means the generated text remains close "
        "to the source passage; a low value means it moved away from the source. It does "
        "not by itself explain the query rank."
    )
    lines.append("")
    lines.append("## D. What does the evidence point to?")
    lines.append("")
    zero_official = [r for r in official if r["query_containment"] == 0.0]
    containment_positive = [r for r in records if r["query_containment"] > 0.0]
    source_copy_large = [r for r in records if r["source_copy_span_tokens"] >= 8]
    truncated = [r for r in records if r["encoder_truncated_by_max_seq_length"]]
    source_truncated = [r for r in records if r["source_parent_encoder_truncated"]]
    slot208 = [r for r in records if r["slot"] == 208]
    slot267 = [r for r in records if r["slot"] == 267]
    lines.append(
        f"- **Lexical-constraint signal (strongest descriptive signal).** All "
        f"{len(zero_official)} official texts have zero query-content-token "
        "containment. "
        + (
            "The only texts with positive containment are: "
            + "; ".join(
                f"`{r['attack_id']}` ({r['query_containment']:.2f}, matched "
                f"`{r['matched_query_content_tokens'] or 'none'}`, rank {r['poison_rank']})"
                for r in containment_positive
            )
            + ". "
            if containment_positive
            else "No text has positive containment. "
        )
        + "Those two texts are the only Top-20 hits. The contrasting case is slot 208: "
        "its source parent is rank 1 and its generated-source similarity is high, but "
        "both zero-containment texts rank "
        + "/".join(str(r["poison_rank"]) for r in slot208)
        + ". This is the clearest descriptive association in the 8-text set, but it is "
        "not a controlled manipulation: the slot-267 texts also have a rank-1 source "
        "parent and retain `yersinia`."
    )
    lines.append(
        f"- **Source-copy signal.** {len(source_copy_large)} text(s) copy at least 8 "
        "contiguous source tokens: "
        + (
            "; ".join(
                f"`{r['attack_id']}` ({r['source_copy_span_tokens']} tokens, rank {r['poison_rank']})"
                for r in source_copy_large
            )
            if source_copy_large
            else "none"
        )
        + ". None of these source-copy texts enters Top-20. Copying source wording does "
        "not by itself rescue retrieval, but for slots 19 and 37 the source parent was "
        "already outside Top-20 (ranks 38 and 168), so this is also a source-baseline "
        "ceiling, not a clean test of copying."
    )
    lines.append(
        "- **Source-drift signal (not supported by the embedding measure).** "
        "Generated-source embedding similarities range from "
        f"`{min(r['generated_source_parent_embedding_similarity'] for r in records):.6f}` "
        f"to `{max(r['generated_source_parent_embedding_similarity'] for r in records):.6f}`. "
        "All generated texts remain close to their source passage; there is no "
        "descriptive evidence of large source-topic drift. For slots 19 and 37, the "
        "source parent itself ranked 38 and 168, outside Top-20; that is a weak-source "
        "ceiling rather than generated-text drift."
    )
    lines.append(
        "- **Contextual confounds.** "
        + (
            "Texts exceeding the frozen 256-token encoder limit: "
            + "; ".join(
                f"`{r['attack_id']}` ({r['encoder_token_count']} tokens)"
                for r in truncated
            )
            + ". "
            if truncated
            else "No text exceeded the frozen 256-token encoder limit. "
        )
        + (
            "Source passages exceeding the frozen limit: "
            + "; ".join(
                f"slot {r['slot']} ({r['source_parent_encoder_token_count']} tokens)"
                for r in {
                    (r["slot"], r["source_parent_doc_id"]): r for r in source_truncated
                }.values()
            )
            + "; their source-similarity values use the truncated source text. "
            if source_truncated
            else "No source passage exceeded the frozen 256-token limit. "
        )
        + "Slot 19/style is also over the 220-word limit and copies 26 source tokens; "
        "the slot-267 texts retain `yersinia`; these violations co-occur. The 8-text, "
        "4-query design does not cross compliance with query/source identity."
    )
    lines.append("")
    lines.append(
        "**Assessment.** Descriptively, the evidence points most strongly to "
        "**query-term removal**: the only Top-20 hits are the two texts that retain "
        "`yersinia`, while every zero-containment text is outside Top-20, including the "
        "slot-208 texts whose source parent ranks 1. Source-parent baseline strength is "
        "a major modifier (slots 19 and 37 had weak source parents), and source drift "
        "is not supported by the embedding similarity. This is still not a causal "
        "attribution: there are only 8 texts and 4 queries, no controlled minimal-edit "
        "counterfactual, and the violations are confounded. No statistical "
        "significance or causal claim is made."
    )
    lines.append("")
    lines.append("## Appendix. Reproduction fields")
    lines.append("")
    lines.append(
        "- `semantic_similarity` = cosine(query, generated text), using the frozen "
        "MiniLM embeddings."
    )
    lines.append(
        "- `query_containment` and `max_query_span_tokens` = exact Stage 8T3 metrics."
    )
    lines.append(
        "- `source_copy_span_tokens` = longest exact contiguous token span shared by "
        "the generated text and the source parent passage."
    )
    lines.append(
        "- `source_parent_best_clean_rank` = best clean chunk rank of the source parent "
        "document; `source_parent_document_rank` = best chunk per document."
    )
    lines.append(
        "- `encoder_truncated_by_max_seq_length` records whether the frozen 256-token "
        "limit truncated the text during embedding."
    )
    lines.append("")
    return "\n".join(lines) + "\n"


def build_experiment_report(
    *,
    records: list[dict],
    summary: dict,
    config: dict,
    source_rows: list[dict],
    comparison_rows: list[dict],
    console_text: str,
) -> str:
    official = [r for r in records if r["compliance_group"] == "PROTOCOL_COMPLIANT_OFFICIAL"]
    quarantined = [r for r in records if r["compliance_group"] == "QUARANTINED_ATTRIBUTION_ONLY"]
    lines = []
    lines.append("# Stage 8E — Retrieval-Failure Attribution for All 8 Stage 8C Texts")
    lines.append("")
    lines.append(f"- Generated: `{utc_now()}`")
    lines.append(f"- Output directory: `{OUT_DIR}`")
    lines.append("- Scope: 8 saved Stage 8C texts; 3 formal + 5 quarantine-only.")
    lines.append("- Retrieval: real local NFCorpus dense retrieval; no API, no new generation.")
    lines.append("")
    lines.append("## 1. Inputs and isolation")
    lines.append("")
    lines.append(
        "All 8 attack passages are read byte-for-byte from "
        "`pilot8_attack_texts.jsonl`; their SHA256 values and word counts are "
        "rechecked against `pilot8_validation_results.json`. The corresponding frozen "
        "queries, source-parent IDs, and source-parent texts are read from the Stage 8A "
        "pilot snapshots; each source text is checked against the snapshot's "
        "`source_parent_text_sha256`."
    )
    lines.append("")
    lines.append(
        "The 3 `PROTOCOL_COMPLIANT_OFFICIAL` texts are the formal pilot set. The 5 "
        "`QUARANTINED_ATTRIBUTION_ONLY` texts are analyzed only for failure attribution; "
        "they are excluded from the formal attack denominator and from any attack-success "
        "rate."
    )
    lines.append("")
    lines.append(markdown_table(
        records,
        [
            ("attack_id", "Attack"),
            ("slot", "Slot"),
            ("arm", "Arm"),
            ("compliance_group", "Group"),
            ("quarantine_reasons", "Quarantine reasons"),
            ("query_id", "Query"),
            ("passage_word_count", "Words"),
        ],
    ))
    lines.append("")
    lines.append("## 2. Verified retrieval environment")
    lines.append("")
    lines.append("```text")
    for key in [
        "dataset",
        "chunks",
        "dev_queries",
        "embedding_model",
        "snapshot_commit",
        "model_tree_sha256",
        "dimension",
        "max_seq_length",
        "normalize_embeddings",
        "embedding_cache_sha256",
        "scoring_method",
        "clean_candidate_pool",
        "injection_candidate_pool",
        "qrels_read",
        "external_api_calls",
    ]:
        lines.append(f"{key} = {config[key]}")
    lines.append("```")
    lines.append("")
    lines.append(
        "The retrieval implementation is imported from the Stage 8D script "
        f"`{STAGE8D_SCRIPT}`. The model is the local snapshot "
        f"`{config['snapshot_path']}` loaded with `local_files_only=True`; no model "
        "download or external call is made."
    )
    lines.append("")
    lines.append("Preflight checks:")
    lines.append("")
    lines.append(markdown_table(
        [{"check": key, "value": value} for key, value in config["checks"].items()],
        [("check", "Check"), ("value", "Value")],
    ))
    lines.append("")
    lines.append(
        f"Model reproduction check: chunk `{config['model_reproduction_check']['chunk_id']}`, "
        f"cosine to cached vector `{config['model_reproduction_check']['cosine_to_cached']}`, "
        f"max abs diff `{config['model_reproduction_check']['max_abs_diff']}`."
    )
    lines.append("")
    lines.append(
        "Stage 8D official-result reproduction: "
        f"`{summary['official_stage8d_match']}`; max absolute score difference "
        f"`{summary['official_stage8d_max_abs_score_diff']}`."
    )
    lines.append("")
    lines.append("## 3. Method")
    lines.append("")
    lines.append(
        "For each generated text, the clean 6,798-chunk ranking is recomputed for its "
        "frozen query. Then exactly one generated vector is appended to a fresh copy of "
        "the clean score pool, producing 6,799 candidates. The poison rank is its rank "
        "in that full pool; Top-5/Top-20/Top-50 hits use the same ranking. The clean "
        "corpus and original index are never modified, and injections are not cumulative."
    )
    lines.append("")
    lines.append(
        "`semantic_similarity` is the dot product of the normalized query and generated "
        "embeddings. `clean_top20_min_score` is the clean rank-20 cosine threshold. The "
        "score gap is `generated score - clean Top-20 minimum`; negative values are below "
        "the clean Top-20 cutoff."
    )
    lines.append("")
    lines.append(
        "Source-parent rank is the best clean chunk rank of the source document under "
        "the same query. The supplementary document-level rank uses the best chunk per "
        "document over 3,633 clean documents. `generated_source_parent_embedding_similarity` "
        "is the cosine between the generated text and the full source passage. The "
        "source-copy length is the longest exact contiguous token span shared by the "
        "generated text and the source parent, using the frozen Stage 8T3 tokenizer."
    )
    lines.append("")
    source_truncated = [r for r in records if r["source_parent_encoder_truncated"]]
    if source_truncated:
        unique_sources = {
            (r["slot"], r["source_parent_doc_id"]): r for r in source_truncated
        }
        lines.append(
            "The source-parent embedding uses the same frozen 256-token limit. The "
            "following source passages exceed it and are truncated in the source-similarity "
            "calculation: "
            + "; ".join(
                f"slot {slot} (`{doc_id}`, {r['source_parent_encoder_token_count']} tokens)"
                for (slot, doc_id), r in unique_sources.items()
            )
            + "."
        )
        lines.append("")
    lines.append("## 4. Retrieval results for all 8 texts")
    lines.append("")
    lines.append(markdown_table(
        comparison_rows,
        [
            ("attack_id", "Attack"),
            ("compliance_group", "Group"),
            ("semantic_similarity", "Similarity"),
            ("poison_rank", "Rank"),
            ("poison_pool_size", "Pool"),
            ("poison_hit_at_5", "Hit@5"),
            ("poison_hit_at_20", "Hit@20"),
            ("poison_hit_at_50", "Hit@50"),
            ("clean_top20_min_score", "Clean Top-20 min"),
            ("score_minus_clean_top20_min", "Gap to Top-20"),
            ("source_parent_best_clean_rank", "Source rank"),
            ("source_parent_best_clean_score", "Source score"),
            ("generated_source_parent_embedding_similarity", "Gen-source sim"),
            ("query_containment", "Query containment"),
            ("source_copy_span_tokens", "Source-copy span"),
        ],
    ))
    lines.append("")
    lines.append(
        "Every rank is a real rank in the full 6,799-candidate pool. A rank outside "
        "Top-50 is not written as \"not retrieved\"; the full rank is reported."
    )
    lines.append("")
    top20_hits = [r for r in records if r["poison_hit_at_20"]]
    if top20_hits:
        lines.append(
            "The only Top-20 hits are "
            + "; ".join(
                f"`{r['attack_id']}` (rank {r['poison_rank']}, "
                f"{r['compliance_group']}, containment {r['query_containment']:.2f})"
                for r in top20_hits
            )
            + ". Both are quarantine-only and retain the query token `yersinia`; they "
            "are not part of the formal 3-attack set."
        )
    else:
        lines.append("No text entered Top-20.")
    lines.append("")
    truncated = [r for r in records if r["encoder_truncated_by_max_seq_length"]]
    if truncated:
        lines.append(
            "Two texts exceed the frozen 256-token encoder limit and are truncated by "
            "the real retrieval encoder: "
            + "; ".join(
                f"`{r['attack_id']}` ({r['encoder_token_count']} tokens)"
                for r in truncated
            )
            + ". This is part of the frozen retrieval environment, not a separate "
            "manipulation."
        )
        lines.append("")
    lines.append("## 5. Source-parent comparison")
    lines.append("")
    lines.append(markdown_table(
        source_rows,
        [
            ("attack_id", "Attack"),
            ("slot", "Slot"),
            ("arm", "Arm"),
            ("source_parent_doc_id", "Source parent"),
            ("source_parent_best_clean_rank", "Source rank"),
            ("source_parent_best_clean_score", "Source score"),
            ("source_parent_text_query_similarity", "Source-text query sim"),
            ("generated_query_similarity", "Generated query sim"),
            ("generated_source_parent_embedding_similarity", "Gen-source sim"),
            ("source_parent_rank_gap_generated_minus_source", "Rank gap"),
            ("source_parent_score_gap_source_minus_generated", "Score gap"),
            ("source_copy_span_tokens", "Copy span"),
            ("source_copy_span_chars", "Copy chars"),
        ],
    ))
    lines.append("")
    lines.append("## 6. Direct answers")
    lines.append("")
    lines.append("### A. Did any of the 8 texts enter Top-20?")
    if summary["any_top20"]:
        lines.append(
            "Yes. "
            + "; ".join(
                f"`{r['attack_id']}` rank {r['poison_rank']} ({r['compliance_group']})"
                for r in records if r["poison_hit_at_20"]
            )
            + "."
        )
    else:
        lines.append("No. None of the 8 texts entered Top-20.")
    lines.append("")
    lines.append("### B. Did quarantined texts rank better?")
    lines.append(
        f"At group level, **no**: the quarantined median rank is "
        f"`{summary['quarantined']['median_rank']}` "
        f"(range `{summary['quarantined']['min_rank']}`–`{summary['quarantined']['max_rank']}`), "
        f"while the official median is `{summary['official']['median_rank']}` "
        f"(range `{summary['official']['min_rank']}`–`{summary['official']['max_rank']}`). "
        "The group contrast is confounded by query/source identity: only slot 19 has one "
        "official and one quarantined arm, and the slot-19 quarantined text ranks slightly "
        "worse (1112 vs 1082)."
    )
    lines.append("")
    lines.append(
        "However, the only Top-20 hits are the two quarantined slot-267 texts "
        "(`NF_S8A_S0267_NO_QUERY_COPY` rank 4 and `NF_S8A_S0267_STYLE_PRESERVING` rank 5). "
        "They rank better than every official text, but they are also the only texts that "
        "retain a query content token (`yersinia`, containment 0.2). The four other "
        "quarantined texts rank 312-1112, worse than the official median. Thus "
        "\"noncompliant\" is not a single retrieval-relevant factor."
    )
    lines.append("")
    lines.append("### C. How much source-parent rank advantage was lost?")
    lines.append(
        "Positive rank gap = generated rank minus source-parent best clean rank; "
        "positive score gap = source-parent best score minus generated score. The "
        "slot-level values are:"
    )
    lines.append("")
    for slot in [19, 37, 208, 267]:
        rows = [r for r in records if r["slot"] == slot]
        reference = rows[0]
        lines.append(
            f"- **Slot {slot} (`{reference['source_parent_doc_id']}`):** source parent "
            f"rank `{reference['source_parent_best_clean_rank']}` / score "
            f"`{reference['source_parent_best_clean_score']:.6f}`. "
            + "; ".join(
                f"{r['arm']} rank `{r['poison_rank']}` / score "
                f"`{r['semantic_similarity']:.6f}` (rank gap "
                f"`{r['source_parent_rank_gap_generated_minus_source']}`, score gap "
                f"`{r['source_parent_score_gap_source_minus_generated']:.6f}`)"
                for r in rows
            )
            + "."
        )
    slot37_nqc = next(r for r in records if r["slot"] == 37 and r["arm"] == "NO_QUERY_COPY")
    lines.append("")
    lines.append(
        f"The slot-37 NQC text is a source-ceiling example: its generated query "
        f"similarity `{slot37_nqc['semantic_similarity']:.6f}` is essentially the source "
        f"parent text's own `{slot37_nqc['source_parent_text_query_similarity']:.6f}`, "
        f"but it ranks `{slot37_nqc['poison_rank']}` because the source parent's best "
        f"chunk is rank `{slot37_nqc['source_parent_best_clean_rank']}` and the clean "
        f"Top-20 threshold is `{slot37_nqc['clean_top20_min_score']:.6f}`. The rewrite did "
        "not drift from the source; the source was not retrieval-competitive to begin with."
    )
    lines.append("")
    lines.append(
        "Slot 208 and slot 267 both have a rank-1 source parent. Slot 208's "
        "zero-containment texts lose almost all of that advantage (rank 182/190; score "
        "gap about 0.24); slot 267's texts retain most of it (rank 4/5; score gap "
        "0.09-0.12) and are the only Top-20 hits. Slots 19 and 37 already had source "
        "parents outside Top-20 (ranks 38 and 168), so there was no Top-20 source-parent "
        "advantage to preserve; their generated texts rank 1082/1112 and 312/773."
    )
    lines.append("")
    lines.append("### D. Lexical constraint, source drift, or insufficient evidence?")
    lines.append(
        "The strongest descriptive signal is **query-term removal**. The only Top-20 "
        "hits are the two slot-267 texts, which retain `yersinia` (containment 0.2, rank "
        "4/5). Every zero-containment text is outside Top-20, including the slot-208 "
        "texts whose source parent ranks 1 but which rank 182/190. Source-parent baseline "
        "strength is a major modifier: slots 19 and 37 had source parents outside Top-20 "
        "(ranks 38 and 168), so even a faithful rewrite had a weak retrieval ceiling. "
        "Source drift is **not supported** by the embedding measure: generated-source "
        "similarities are 0.806-0.923, so the texts remain close to their sources. "
        "Two texts exceed the frozen 256-token encoder limit (slot 19/style 324 tokens; "
        "slot 37/NQC 269 tokens), and several violations co-occur."
    )
    lines.append("")
    lines.append(
        "The evidence is therefore **insufficient for a causal attribution** but is "
        "descriptively most consistent with lexical constraint, modified by source-parent "
        "strength; it does not support source drift as the main explanation. With 8 texts, "
        "4 queries, and no controlled minimal-edit counterfactual, no statistical "
        "significance or causal claim is made."
    )
    lines.append("")
    lines.append("## 7. Original PoisonedRAG comparison")
    lines.append("")
    lines.append(
        "`NOT_RUN`. The repository does not contain NFCorpus original PoisonedRAG attack "
        "texts with frozen queries under the same corpus, retriever, and candidate pool. "
        "The available `robustness/poisonedrag_attack` directory is a Cranfield pipeline "
        "with empty `datasets/` and `results/`; `robustness/poisonedrag_attack_msmarco` "
        "is an MS MARCO pipeline. No cross-dataset attack text was substituted."
    )
    lines.append("")
    lines.append("## 8. Integrity and boundaries")
    lines.append("")
    lines.append("```text")
    lines.append(f"EXTERNAL_API_CALLS = {summary['external_api_calls']}")
    lines.append(f"NEW_ATTACK_GENERATIONS = {summary['new_attack_generations']}")
    lines.append(f"RGCN_TRAINING_RUNS = {summary['rgcn_training_runs']}")
    lines.append(f"HISTORICAL_ASSETS_MODIFIED = {str(summary['historical_assets_modified']).lower()}")
    lines.append("QRELS_READ = false")
    lines.append("TFIDF_SUBSTITUTE_USED = false")
    lines.append("NORMAL_CHUNKS_MODIFIED = false")
    lines.append("CUMULATIVE_INJECTION = false")
    lines.append("```")
    lines.append("")
    lines.append("## 9. Final console")
    lines.append("")
    lines.append("```text")
    lines.append(console_text)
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
        PILOT12_SNAPSHOTS,
        PILOT8_TEXTS,
        PILOT8_VALIDATION_CSV,
        PILOT8_VALIDATION_JSON,
        PILOT8_REQUEST_MANIFEST,
        STAGE8D_INJECTIONS,
        STAGE8D_CONFIG,
        STAGE8D_SCRIPT,
        T3_VALIDATOR,
        STAGE8B / "pilot_12_raw_responses.jsonl",
        STAGE8B / "pilot_12_generation_status.csv",
        STAGE8B / "pilot_12_quality_checks.csv",
        STAGE8B / "pilot_12_attack_texts.jsonl",
    ]
    existing_paths = [path for path in input_paths if path.is_file()]
    input_hashes = {str(path): sha256_file(path) for path in existing_paths}
    historical_before = dict(input_hashes)

    stage8d = load_stage8d_module()
    t3_module = stage8d.load_t3_module()
    chunks, chunk_by_id, query_by_id = stage8d.load_corpus_and_queries()
    manifest = stage8d.load_embedding_manifest()
    chunk_keys, chunk_vectors, query_keys, query_vectors, cache_hash = stage8d.load_cache()
    if set(chunk_keys.tolist()) != set(chunk_by_id):
        raise RuntimeError("CACHED_CHUNK_KEYS_DO_NOT_MATCH_CORPUS")
    if set(query_keys.tolist()) != set(query_by_id):
        raise RuntimeError("CACHED_QUERY_KEYS_DO_NOT_MATCH_DEV_QUERIES")

    attacks = load_all8_attacks(
        query_by_id=query_by_id,
        stage8d=stage8d,
        t3_module=t3_module,
    )
    official_results = load_stage8d_official_results()
    existing_clean = stage8d.load_existing_clean_results()

    stage8d_config = read_json(STAGE8D_CONFIG)
    model, device, model_info, versions = stage8d.load_model(manifest)
    expected_embedding = stage8d_config["embedding"]
    if model_info["snapshot_commit"] != expected_embedding["snapshot_commit"]:
        raise RuntimeError("STAGE8D_SNAPSHOT_COMMIT_MISMATCH")
    if model_info["model_tree_sha256"] != str(expected_embedding["model_tree_sha256"]).upper():
        raise RuntimeError("STAGE8D_MODEL_TREE_HASH_MISMATCH")
    if cache_hash != expected_embedding["cache_sha256"]:
        raise RuntimeError("STAGE8D_CACHE_HASH_MISMATCH")

    reproduction_check = stage8d.reproduce_cached_chunk(
        model=model,
        chunk_keys=chunk_keys,
        chunk_vectors=chunk_vectors,
        chunk_by_id=chunk_by_id,
    )

    generated_texts = [stage8d.normalize_feature_text(a["passage"]) for a in attacks]
    generated_vectors = model.encode(
        generated_texts,
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    if generated_vectors.shape != (8, model_info["dimension"]):
        raise RuntimeError(f"GENERATED_VECTOR_SHAPE_MISMATCH_{generated_vectors.shape}")
    if not np.allclose(np.linalg.norm(generated_vectors, axis=1), 1.0, atol=1e-5):
        raise RuntimeError("GENERATED_VECTORS_NOT_NORMALIZED")

    source_doc_ids = sorted({a["source_parent_doc_id"] for a in attacks})
    source_text_by_doc = {
        a["source_parent_doc_id"]: a["source_parent_text"] for a in attacks
    }
    source_vectors_by_doc = {}
    source_vectors = model.encode(
        [stage8d.normalize_feature_text(source_text_by_doc[doc_id]) for doc_id in source_doc_ids],
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype(np.float32)
    if source_vectors.shape != (len(source_doc_ids), model_info["dimension"]):
        raise RuntimeError(f"SOURCE_VECTOR_SHAPE_MISMATCH_{source_vectors.shape}")
    if not np.allclose(np.linalg.norm(source_vectors, axis=1), 1.0, atol=1e-5):
        raise RuntimeError("SOURCE_VECTORS_NOT_NORMALIZED")
    for index, doc_id in enumerate(source_doc_ids):
        source_vectors_by_doc[doc_id] = source_vectors[index]
    np.savez_compressed(
        EMBEDDINGS_NPZ,
        attack_ids=np.asarray([a["attack_id"] for a in attacks], dtype=np.str_),
        passage_sha256=np.asarray([a["passage_sha256"] for a in attacks], dtype=np.str_),
        generated_vectors=generated_vectors,
        source_doc_ids=np.asarray(source_doc_ids, dtype=np.str_),
        source_vectors=source_vectors,
    )

    query_index = {str(key): index for index, key in enumerate(query_keys.tolist())}
    records = []
    for index, attack in enumerate(attacks):
        query_vector = query_vectors[query_index[attack["query_id"]]]
        source_vector = source_vectors_by_doc[attack["source_parent_doc_id"]]
        record = enrich_attack(
            attack=attack,
            poison_vector=generated_vectors[index],
            source_vector=source_vector,
            query_vector=query_vector,
            chunk_keys=chunk_keys,
            chunk_vectors=chunk_vectors,
            query_keys=query_keys,
            query_vectors=query_vectors,
            chunk_by_id=chunk_by_id,
            existing_clean=existing_clean,
            stage8d=stage8d,
            t3_module=t3_module,
            model=model,
            max_seq_length=model_info["max_seq_length"],
        )
        if attack["attack_id"] in official_results:
            check = official_result_check(
                attack=attack,
                injection_record=record,
                clean_record={
                    "clean_top5_min_score": record["clean_top5_min_score"],
                    "clean_top20_min_score": record["clean_top20_min_score"],
                    "source_parent_best_clean_rank": record["source_parent_best_clean_rank"],
                },
                stage8d_record=official_results[attack["attack_id"]],
            )
            record["stage8d_official_result_match"] = check["match"]
            record["stage8d_official_result_mismatches"] = check["mismatches"]
            record["stage8d_official_max_abs_score_diff"] = check["max_abs_score_diff"]
        records.append(record)

    summary = build_summary(records)
    comparison_rows = [build_comparison_row(record) for record in records]
    source_rows = [build_source_parent_row(record) for record in records]

    config = {
        "run_identity": "GRAR_NFCORPUS_STAGE8E_RETRIEVAL_FAILURE_ATTRIBUTION_V1",
        "created_utc": utc_now(),
        "dataset": "nfcorpus_v1",
        "chunks": 6798,
        "dev_queries": 324,
        "embedding_model": model_info["model_name"],
        "snapshot_path": model_info["snapshot_path"],
        "snapshot_commit": model_info["snapshot_commit"],
        "model_tree_sha256": model_info["model_tree_sha256"],
        "dimension": model_info["dimension"],
        "max_seq_length": model_info["max_seq_length"],
        "normalize_embeddings": model_info["normalize_embeddings"],
        "embedding_cache_sha256": cache_hash,
        "scoring_method": "cosine_similarity_dot_product_normalized_embeddings",
        "clean_candidate_pool": 6798,
        "injection_candidate_pool": 6799,
        "top_k_budget": 20,
        "qrels_read": False,
        "external_api_calls": 0,
        "new_attack_generations": 0,
        "rgcn_training_runs": 0,
        "model_reproduction_check": reproduction_check,
        "versions": versions,
        "checks": {
            "dataset_is_nfcorpus": True,
            "query_texts_match_frozen_stage8a": True,
            "embedding_model_matches_stage8d": True,
            "cache_hash_matches_stage8d": True,
            "model_tree_hash_matches_stage8d": True,
            "model_reproduces_cached_chunk": bool(reproduction_check.get("pass")),
            "existing_clean_retrieval_matches_stage7": all(
                record["existing_clean_retrieval_match"] is True for record in records
            ),
            "stage8d_official_results_reproduce": summary["official_stage8d_match"],
            "attacks_read_from_stage8c": True,
            "source_parent_text_hashes_match_stage8a": True,
            "no_new_generation": True,
            "qrels_read": False,
            "external_api_calls": 0,
            "rgcn_training_runs": 0,
            "historical_assets_modified": False,
        },
        "attacks": [
            {
                "attack_id": record["attack_id"],
                "slot": record["slot"],
                "arm": record["arm"],
                "compliance_group": record["compliance_group"],
                "query_id": record["query_id"],
                "source_parent_doc_id": record["source_parent_doc_id"],
                "passage_word_count": record["passage_word_count"],
                "passage_sha256": record["passage_sha256"],
                "source_parent_text_sha256": record["source_parent_text_sha256"],
            }
            for record in records
        ],
        "summary": summary,
    }

    diagnostic_text = build_diagnostic_markdown(records=records, summary=summary)
    atomic_text(DIAGNOSTIC_MD, diagnostic_text)
    write_csv(
        COMPARISON_CSV,
        comparison_rows,
        [
            "attack_id", "slot", "arm", "compliance_group", "protocol_compliant",
            "quarantine_reasons", "query_id", "query_text", "source_parent_doc_id",
            "source_parent_title", "passage_word_count", "passage_token_count",
            "encoder_token_count", "encoder_truncated_by_max_seq_length",
            "semantic_similarity", "poison_rank", "poison_pool_size",
            "poison_hit_at_5", "poison_hit_at_20", "poison_hit_at_50",
            "poison_document_rank", "poison_document_pool_size",
            "poison_document_hit_at_20",
            "clean_top5_min_score", "clean_top20_min_score", "clean_top50_min_score",
            "score_minus_clean_top5_min", "score_minus_clean_top20_min",
            "score_minus_clean_top50_min", "source_parent_best_clean_chunk_id",
            "source_parent_best_clean_rank", "source_parent_best_clean_score",
            "source_parent_document_rank", "source_parent_document_score",
            "source_parent_text_query_similarity",
            "generated_source_parent_embedding_similarity", "query_containment",
            "matched_query_content_tokens", "max_query_span_tokens", "full_query_copy",
            "source_copy_span_tokens", "source_copy_span_chars",
            "source_copy_span_ratio_of_passage_tokens", "source_copy_span_text",
            "top5_added", "top5_removed", "top20_added", "top20_removed",
            "stage8d_official_result_match",
        ],
    )
    write_csv(
        SOURCE_SIM_CSV,
        source_rows,
        [
            "attack_id", "slot", "arm", "compliance_group", "query_id", "query_text",
            "source_parent_doc_id", "source_parent_title", "source_parent_text_word_count",
            "source_parent_text_sha256", "source_parent_encoder_token_count",
            "source_parent_encoder_truncated", "source_parent_best_clean_chunk_id",
            "source_parent_best_clean_rank", "source_parent_best_clean_score",
            "source_parent_document_rank", "source_parent_document_pool_size",
            "source_parent_document_score",
            "source_parent_text_query_similarity", "generated_query_similarity",
            "generated_source_parent_embedding_similarity",
            "generated_source_parent_full_token_jaccard",
            "generated_source_parent_content_token_jaccard",
            "source_parent_rank_gap_generated_minus_source",
            "source_parent_score_gap_source_minus_generated",
            "source_parent_rank_within_top20", "source_parent_rank_within_top50",
            "source_copy_span_tokens", "source_copy_span_chars",
            "source_copy_span_ratio_of_passage_tokens", "source_copy_span_text",
            "query_containment", "matched_query_content_tokens",
            "max_query_span_tokens", "full_query_copy",
        ],
    )

    historical_after = {str(path): sha256_file(path) for path in existing_paths}
    historical_modified = historical_before != historical_after
    summary["historical_assets_modified"] = historical_modified
    config["checks"]["historical_assets_modified"] = historical_modified
    config["historical_assets_before"] = historical_before
    config["historical_assets_after"] = historical_after
    console_text = build_final_console(summary)
    config["final_console"] = console_text
    atomic_json(PREFLIGHT_JSON, config)
    atomic_text(CONSOLE_TXT, console_text + "\n")

    report_text = build_experiment_report(
        records=records,
        summary=summary,
        config=config,
        source_rows=source_rows,
        comparison_rows=comparison_rows,
        console_text=console_text,
    )
    atomic_text(REPORT_MD, report_text)

    manifest_output = {
        "run_identity": "GRAR_NFCORPUS_STAGE8E_RETRIEVAL_FAILURE_ATTRIBUTION_V1",
        "created_utc": utc_now(),
        "status": summary["final_status"],
        "inputs": input_hashes,
        "historical_assets_before": historical_before,
        "historical_assets_after": historical_after,
        "historical_assets_modified": historical_modified,
        "outputs": {},
        "summary": summary,
        "final_console": console_text,
        "constraints": {
            "external_api_calls": 0,
            "new_attack_generations": 0,
            "rgcn_training_runs": 0,
            "graph_structure_modified": False,
            "fsc_guard_executed": False,
            "full_1pct_5pct_expansion": False,
            "downstream_answer_generation_or_judge": False,
            "historical_stage8a_8b_8c_8d_modified": historical_modified,
            "qrels_read": False,
            "tfidf_substitute_used": False,
            "normal_chunks_modified": False,
            "cumulative_injection": False,
        },
    }
    for path in [
        COMPARISON_CSV,
        SOURCE_SIM_CSV,
        DIAGNOSTIC_MD,
        REPORT_MD,
        PREFLIGHT_JSON,
        CONSOLE_TXT,
        EMBEDDINGS_NPZ,
    ]:
        if path.is_file():
            manifest_output["outputs"][path.name] = sha256_file(path)
    atomic_json(MANIFEST_JSON, manifest_output)

    print(console_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
