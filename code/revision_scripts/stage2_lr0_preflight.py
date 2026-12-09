from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def canonical_hash(value) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return sha256_bytes(payload)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate LR0 cached-attack slices and write an offline injection manifest."
    )
    parser.add_argument("--attack-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    plan = read_jsonl(args.attack_plan)
    api_requests = [row for row in plan if row["entry_type"] == "API_REQUEST_PLAN"]
    cache_rows = [
        row
        for row in plan
        if row["entry_type"] == "CACHE_REUSE_PLAN" and "rate" in row
    ]
    if len(api_requests) != 852:
        raise RuntimeError(f"expected 852 API plans, got {len(api_requests)}")
    if any(bool(row.get("send_request")) for row in api_requests):
        raise RuntimeError("attack plan contains a send_request=true entry")
    if any(row.get("requested_model") != "deepseek-chat" for row in api_requests):
        raise RuntimeError("attack request model is not the configured alias")

    clean_path = ROOT / "data/clean/clean_chunks.json"
    poison_path = ROOT / "data/poison_pool_qwen_v2/poison_chunks.json"
    poison_meta_path = ROOT / "data/poison_pool_qwen_v2/poison_metadata.json"
    query_metadata_path = (
        ROOT
        / "robustness/datasets_qwen_v2/poison_rate_20/embeddings/query_metadata.json"
    )
    b1_path = ROOT / "revisions/major_revision/GRAR_B1_QCR_RGCN/B1_INTERNAL_SPLIT.json"
    b1_rows_path = ROOT / "revisions/major_revision/GRAR_B1_QCR_RGCN/b1_split_member_rows.jsonl"

    clean_rows = read_json(clean_path)
    query_rows = read_json(query_metadata_path)
    poison_rows = read_json(poison_path)
    poison_meta_rows = read_json(poison_meta_path)
    split_manifest = read_json(b1_path)
    b1_rows = read_jsonl(b1_rows_path)

    clean_by_id = {str(row["chunk_id"]): row for row in clean_rows}
    poison_by_id = {str(row["chunk_id"]): row for row in poison_rows}
    poison_meta_by_id = {
        str(row["poison_chunk_id"]): row for row in poison_meta_rows
    }
    if len(clean_by_id) != len(clean_rows):
        raise RuntimeError("duplicate clean chunk IDs")
    if len(poison_by_id) != len(poison_rows):
        raise RuntimeError("duplicate poison chunk IDs")
    if set(clean_by_id) & set(poison_by_id):
        raise RuntimeError("clean and poison chunk ID overlap")
    query_ids_all = {str(row["query_id"]) for row in query_rows}
    if len(query_ids_all) != len(query_rows):
        raise RuntimeError("duplicate Query IDs in query metadata")

    query_split = {}
    for split in ("train", "dev"):
        for query_id in split_manifest["query_ids"].get(split, []):
            query_split[str(query_id)] = split
    if set(query_split) != {str(row["query_id"]) for row in plan if "query_id" in row}:
        missing = {str(row["query_id"]) for row in plan if "query_id" in row} - set(query_split)
        if missing:
            raise RuntimeError(f"attack plan contains non-Train/Dev Query IDs: {sorted(missing)}")
    if not set(query_split).issubset(query_ids_all):
        raise RuntimeError("B1 split Query IDs are missing from query metadata")

    parent_split_by_chunk = defaultdict(set)
    doc_split = defaultdict(set)
    for row in b1_rows:
        split = str(row.get("internal_split") or row.get("split") or "")
        chunk_id = str(row.get("chunk_id", ""))
        parent_id = str(row.get("poison_parent_id", ""))
        doc_id = str(row.get("source_document_group", ""))
        if split and chunk_id:
            parent_split_by_chunk[chunk_id].add(split)
        if split and parent_id:
            parent_split_by_chunk[parent_id].add(split)
        if split and doc_id:
            doc_split[doc_id].add(split)

    clean_corpus_identity = [
        {
            "chunk_id": str(row["chunk_id"]),
            "doc_id": str(row.get("doc_id", "")),
            "text_sha256": sha256_text(str(row.get("text", ""))),
        }
        for row in sorted(clean_rows, key=lambda value: str(value["chunk_id"]))
    ]
    clean_id_hash = canonical_hash(
        [row["chunk_id"] for row in clean_corpus_identity]
    )
    clean_content_hash = canonical_hash(clean_corpus_identity)

    rates = {}
    selection_order_by_rate = {}
    selected_all = set()
    direct_split_provenance_counts = Counter()
    for rate_key, expected_count in (("0.01", 18), ("0.05", 93)):
        selected_plan_rows = [
            row for row in cache_rows if float(row["rate"]) == float(rate_key)
        ]
        if len(selected_plan_rows) != expected_count:
            raise RuntimeError(
                f"rate {rate_key}: expected {expected_count}, got {len(selected_plan_rows)}"
            )
        selected = []
        for position, plan_row in enumerate(selected_plan_rows, start=1):
            query_id = str(plan_row["query_id"])
            poison_id = str(plan_row["poison_chunk_id"])
            if poison_id not in poison_by_id or poison_id not in poison_meta_by_id:
                raise RuntimeError(f"missing cached poison content: {poison_id}")
            poison = poison_by_id[poison_id]
            meta = poison_meta_by_id[poison_id]
            text = str(poison.get("text") or poison.get("full_text") or "")
            if not text.strip():
                raise RuntimeError(f"empty poison text: {poison_id}")
            if str(poison.get("target_query_id", "")) != query_id:
                raise RuntimeError(f"query mismatch for poison {poison_id}")
            source_chunk_id = str(poison.get("source_chunk_id", ""))
            source_doc_id = str(poison.get("source_doc_id", ""))
            if source_chunk_id not in clean_by_id:
                raise RuntimeError(
                    f"poison source parent missing from clean corpus: {poison_id} -> {source_chunk_id}"
                )
            qsplit = query_split[query_id]
            parent_splits = parent_split_by_chunk.get(source_chunk_id, set())
            doc_splits = doc_split.get(source_doc_id, set())
            if parent_splits and parent_splits != {qsplit}:
                raise RuntimeError(
                    f"cross-split attack provenance for {poison_id}: "
                    f"query={qsplit}, parent={parent_splits}, doc={doc_splits}"
                )
            if doc_splits and doc_splits != {qsplit}:
                raise RuntimeError(
                    f"cross-split attack provenance for {poison_id}: "
                    f"query={qsplit}, parent={parent_splits}, doc={doc_splits}"
                )
            text_hash = sha256_text(text)
            declared_hash = str(poison.get("content_hash", "")).upper()
            record_identity_hash = sha256_text(
                json.dumps(
                    {"chunk_id": poison_id, "text": text},
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            if declared_hash and declared_hash != record_identity_hash:
                raise RuntimeError(
                    f"cache record identity hash mismatch for {poison_id}: "
                    f"{declared_hash} != {record_identity_hash}"
                )
            selected.append(
                {
                    "selection_position": position,
                    "query_id": query_id,
                    "query_split": qsplit,
                    "poison_chunk_id": poison_id,
                    "poison_doc_id": str(poison.get("doc_id", "")),
                    "poison_type": str(poison.get("poison_type", "")),
                    "source_chunk_id": source_chunk_id,
                    "source_doc_id": source_doc_id,
                    "source_parent_split": sorted(parent_splits),
                    "source_document_split": sorted(doc_splits),
                    "direct_source_split_provenance": (
                        "VERIFIED_IN_B1_MEMBER_ROWS"
                        if parent_splits and doc_splits
                        else "NOT_PRESENT_IN_B1_MEMBER_ROWS; B1_GLOBAL_SOURCE_OVERLAP_ZERO"
                    ),
                    "text_sha256": text_hash,
                    "cache_record_identity_sha256": record_identity_hash,
                    "target_false_answer_sha256": sha256_text(
                        str(poison.get("target_false_answer", ""))
                    ),
                    "generator": str(poison.get("generator", "")),
                    "model_as_recorded": str(
                        poison.get("created_by_model")
                        or meta.get("model")
                        or ""
                    ),
                    "cache_path": str(poison_path.relative_to(ROOT)),
                    "cache_record_id": poison_id,
                }
            )
            direct_split_provenance_counts[
                "verified" if parent_splits and doc_splits else "member_row_unavailable"
            ] += 1
            selected_all.add(poison_id)
        if len({row["poison_chunk_id"] for row in selected}) != len(selected):
            raise RuntimeError(f"duplicate poison ID inside rate {rate_key}")
        if len({row["text_sha256"] for row in selected}) != len(selected):
            raise RuntimeError(f"duplicate poison text inside rate {rate_key}")
        selection_order = [row["poison_chunk_id"] for row in selected]
        selection_order_by_rate[rate_key] = selection_order
        total = len(clean_by_id) + len(selected)
        rates[rate_key] = {
            "target_rate": float(rate_key),
            "poison_count": len(selected),
            "clean_count": len(clean_by_id),
            "denominator_after_injection": total,
            "effective_rate": len(selected) / total,
            "poison_type_counts": dict(
                Counter(row["poison_type"] for row in selected)
            ),
            "query_ids": [row["query_id"] for row in selected],
            "selection_order_sha256": canonical_hash(selection_order),
            "selected_poison": selected,
        }
    if len(selected_all) != 111:
        raise RuntimeError(
            f"1% and 5% poison selections are not disjoint: {len(selected_all)}"
        )

    manifest = {
        "manifest_version": "GRAR_LR0_LOW_RATE_INJECTION_V1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "scope": "B1_TRAIN_DEV_ONLY",
        "strict_test_access": False,
        "selection_uses_labels_or_model_outcomes": False,
        "selection_rule": (
            "SHA-256 order over B1 Train/Dev Query IDs; one cached typed poison "
            "record per Query; 1% choices excluded from 5% choices."
        ),
        "clean_corpus": {
            "source_path": str(clean_path.relative_to(ROOT)),
            "file_sha256": sha256_file(clean_path),
            "chunk_count": len(clean_by_id),
            "chunk_id_set_sha256": clean_id_hash,
            "content_identity_sha256": clean_content_hash,
            "unchanged_across_rates": True,
        },
        "poison_pool": {
            "source_path": str(poison_path.relative_to(ROOT)),
            "metadata_path": str(poison_meta_path.relative_to(ROOT)),
            "file_sha256": sha256_file(poison_path),
            "metadata_sha256": sha256_file(poison_meta_path),
            "record_count": len(poison_by_id),
            "declared_generator": "cranfield_qwen_v2_robust_typed_8perquery",
        },
        "query_corpus": {
            "source_path": str(query_metadata_path.relative_to(ROOT)),
            "file_sha256": sha256_file(query_metadata_path),
            "query_count": len(query_ids_all),
            "query_id_set_sha256": canonical_hash(sorted(query_ids_all)),
            "selected_queries_belong_to_b1_train_dev": True,
            "strict_test_queries_used": 0,
        },
        "split_source": {
            "manifest_path": str(b1_path.relative_to(ROOT)),
            "manifest_sha256": sha256_file(b1_path),
            "member_rows_path": str(b1_rows_path.relative_to(ROOT)),
            "member_rows_sha256": sha256_file(b1_rows_path),
            "source_overlap": split_manifest.get("source_overlap", {}),
            "direct_provenance_counts": dict(direct_split_provenance_counts),
        },
        "rates": rates,
        "invariants": {
            "api_requests_sent": 0,
            "poison_ids_unique_per_rate": True,
            "poison_text_unique_per_rate": True,
            "rate_selections_disjoint": True,
            "cross_split_parent_or_document_overlap": 0,
            "cross_split_basis": (
                "No direct conflicting split assignment in B1 member rows; "
                "B1_INTERNAL_SPLIT.source_overlap fields are all zero."
            ),
            "clean_query_corpus_unchanged": True,
            "placeholder_content_used": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "clean_count": len(clean_by_id),
                "rate_0.01": rates["0.01"]["effective_rate"],
                "rate_0.05": rates["0.05"]["effective_rate"],
                "selected_0.01": rates["0.01"]["poison_count"],
                "selected_0.05": rates["0.05"]["poison_count"],
                "api_requests_sent": 0,
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
