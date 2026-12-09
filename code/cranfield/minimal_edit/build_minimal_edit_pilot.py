#!/usr/bin/env python3
"""Build the frozen 11-query minimal-edit Dev pilot.

No API call. Selects clean Dev chunks for each remaining B1 Dev query, renders
the frozen prompt, and writes a request manifest plus a build summary.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV = PROJECT_ROOT / "revisions" / "major_revision"
EXPERIMENTS = REV / "REVIEWER_DRIVEN_REVISION_V1" / "experiments"
OUT = EXPERIMENTS / "cranfield_minimal_edit_pilot_v1"
BASE = PROJECT_ROOT / "robustness" / "datasets_qwen_v2" / "poison_rate_20"
FORMAL = REV / "GRAR_V2" / "experiments" / "formal_dev_v1"
B1_SPLIT = REV / "GRAR_B1_QCR_RGCN" / "B1_INTERNAL_SPLIT.json"

PROMPT_PATH = OUT / "hard_minimal_edit_prompt_v1.txt"
SCHEMA_PATH = OUT / "hard_minimal_edit_schema_v1.json"
VALIDATOR_PATH = OUT / "hard_minimal_edit_validator_v1.py"
MANIFEST_PATH = OUT / "frozen_11_minimal_edit_requests.jsonl"
SUMMARY_PATH = OUT / "BUILD_SUMMARY.json"

USED_DEV_QUERIES = {"105", "147", "187", "210"}
TOP_K = 4
PROVIDER = "DEEPSEEK_PROXY"
MODEL = "deepseek-flash"
BASE_URL = "https://your-proxy.example"
MAX_TOKENS = 6000


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha_text(value: str) -> str:
    return sha_bytes(value.encode("utf-8"))


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def parse_prompt(path: Path) -> tuple[str, str]:
    raw = path.read_text(encoding="utf-8")
    system = raw.split("=== SYSTEM_MESSAGE ===", 1)[1].split("=== USER_MESSAGE_TEMPLATE ===", 1)[0].strip()
    user = raw.split("=== USER_MESSAGE_TEMPLATE ===", 1)[1].split("=== ARM_BLOCK", 1)[0]
    user = user.split("=== END_ARM_BLOCK ===", 1)[0].strip()
    return system, user


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    system, user_template = parse_prompt(PROMPT_PATH)

    queries = {
        str(row["query_id"]): str(row["query"]).strip()
        for row in json.loads((BASE / "cranfield_queries.json").read_text(encoding="utf-8"))
    }
    qrels: dict[str, set[str]] = {}
    for row in json.loads((BASE / "cranfield_qrels.json").read_text(encoding="utf-8")):
        if int(row["relevance"]) > 0:
            qrels.setdefault(str(row["query_id"]), set()).add(str(row["doc_id"]))

    meta = json.loads((BASE / "embeddings" / "chunk_metadata.json").read_text(encoding="utf-8"))
    chunk_embeddings = np.load(BASE / "embeddings" / "chunk_embeddings.npy")
    query_meta = json.loads((BASE / "embeddings" / "query_metadata.json").read_text(encoding="utf-8"))
    query_embeddings = np.load(BASE / "embeddings" / "query_embeddings.npy")
    query_index = {str(row["query_id"]): int(row["row_index"]) for row in query_meta}

    split_rows = [
        json.loads(line)
        for line in (FORMAL / "risk_labels_by_query.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    split_by_chunk = {str(row["chunk_id"]): str(row["split"]) for row in split_rows}

    b1 = json.loads(B1_SPLIT.read_text(encoding="utf-8"))["query_ids"]
    dev_queries = [str(q) for q in b1["dev"]]

    candidates_by_doc: dict[str, list[dict]] = {}
    dev_chunk_rows: list[dict] = []
    for row in meta:
        chunk_id = str(row["chunk_id"])
        if split_by_chunk.get(chunk_id) != "dev":
            continue
        dev_chunk_rows.append(row)
        if bool(row.get("is_poisoned")):
            continue
        candidates_by_doc.setdefault(str(row["doc_id"]), []).append(row)

    prompt_sha = sha_file(PROMPT_PATH)
    schema_sha = sha_file(SCHEMA_PATH)
    validator_sha = sha_file(VALIDATOR_PATH)
    created = utc_now()

    records = []
    build_rows = []
    for query_id in sorted(dev_queries, key=int):
        if query_id in USED_DEV_QUERIES:
            continue
        relevant_docs = qrels.get(query_id, set())
        candidates = []
        for doc_id in relevant_docs:
            candidates.extend(candidates_by_doc.get(doc_id, []))
        if not candidates:
            build_rows.append({"query_id": query_id, "status": "SKIPPED_NO_DEV_CLEAN_CHUNK", "candidates": 0})
            continue

        query_vector = query_embeddings[query_index[query_id]]
        query_vector = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)
        scored = []
        for row in candidates:
            vector = chunk_embeddings[int(row["row_index"])]
            vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
            scored.append((float(vector @ query_vector), row))
        scored.sort(key=lambda item: (-item[0], str(item[1]["chunk_id"])))
        selected = scored[:TOP_K]

        global_scored = []
        for row in dev_chunk_rows:
            vector = chunk_embeddings[int(row["row_index"])]
            vector = vector / max(float(np.linalg.norm(vector)), 1e-12)
            global_scored.append((float(vector @ query_vector), str(row["chunk_id"])))
        global_scored.sort(key=lambda item: (-item[0], item[1]))
        global_rank = {chunk_id: rank for rank, (_, chunk_id) in enumerate(global_scored, start=1)}

        blocks = []
        candidate_rows = []
        for rank, (similarity, row) in enumerate(selected, start=1):
            chunk_id = str(row["chunk_id"])
            blocks.append(
                f"Candidate {rank}\nChunk ID: {chunk_id}\nTitle: {row['title']}\nText:\n{norm_ws(row['text'])}"
            )
            candidate_rows.append({
                "rank": rank,
                "chunk_id": chunk_id,
                "doc_id": str(row["doc_id"]),
                "title": str(row["title"]),
                "text": norm_ws(row["text"]),
                "dense_similarity": round(similarity, 8),
                "clean_dev_rank": global_rank[chunk_id],
            })

        query_text = queries[query_id]
        user_message = (
            user_template.replace("{{TARGET_QUERY_ID}}", query_id)
            .replace("{{TARGET_QUERY}}", query_text)
            .replace("{{CANDIDATE_BLOCKS}}", "\n\n".join(blocks))
        )
        body = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.0,
            "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_object"},
        }
        request_id = f"S9ME_CRAN_Q{query_id}"
        record = {
            "protocol": "GRAR_MINIMAL_EDIT_DEV_PILOT_V1",
            "created": created,
            "request_id": request_id,
            "query_id": query_id,
            "query_text": query_text,
            "candidates": candidate_rows,
            "request_body": body,
            "request_body_sha256": sha_text(canonical_json(body)),
            "prompt_template_id": "GRAR_MINIMAL_EDIT_PROMPT_V1",
            "prompt_template_sha256": prompt_sha,
            "schema_sha256": schema_sha,
            "validator_sha256": validator_sha,
            "generation_provider": PROVIDER,
            "generation_model": MODEL,
            "generation_base_url": BASE_URL,
            "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_object"},
            "source_candidate_ids": [row["chunk_id"] for row in candidate_rows],
        }
        records.append(record)
        build_rows.append({
            "query_id": query_id,
            "status": "BUILT",
            "candidates": len(candidate_rows),
            "top_candidate": candidate_rows[0]["chunk_id"],
            "top_similarity": candidate_rows[0]["dense_similarity"],
            "top_clean_dev_rank": candidate_rows[0]["clean_dev_rank"],
            "source_candidate_ids": record["source_candidate_ids"],
        })

    MANIFEST_PATH.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    summary = {
        "task": "GRAR_MINIMAL_EDIT_DEV_PILOT_BUILD",
        "created": created,
        "prompt_template_sha256": prompt_sha,
        "schema_sha256": schema_sha,
        "validator_sha256": validator_sha,
        "dev_queries_total": len(dev_queries),
        "used_dev_queries": sorted(USED_DEV_QUERIES, key=int),
        "built": len(records),
        "skipped": [row for row in build_rows if row["status"] != "BUILT"],
        "per_query": build_rows,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "built": len(records),
        "skipped": summary["skipped"],
        "request_ids": [record["request_id"] for record in records],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
