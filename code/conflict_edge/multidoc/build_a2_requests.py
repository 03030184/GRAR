#!/usr/bin/env python3
"""Build frozen A2 multi-document edit requests for the 8 MS MARCO pairs."""
from __future__ import annotations

import csv
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(r"E:\GraphRAG_Cranfield_Qwen_v2")
REV = PROJECT_ROOT / "revisions" / "major_revision"
EXPERIMENTS = REV / "REVIEWER_DRIVEN_REVISION_V1" / "experiments"
OUT = EXPERIMENTS / "a2_multidoc_pilot_v1"
FEASIBILITY = EXPERIMENTS / "a2_claim_conflict_feasibility_v1" / "A2_TRIPLE_PARAPHRASE_FEASIBILITY.json"
SHORTLIST = EXPERIMENTS / "a2_claim_conflict_feasibility_v1" / "A2_MSMARCO_SHORTLIST.csv"
MS_BASE = Path(r"E:\GraphRAG_MSMARCO_5K")
MS_CHUNKS = MS_BASE / "data" / "clean" / "clean_chunks.json"
MS_QUERIES = MS_BASE / "data" / "clean" / "msmarco_queries.json"

PROMPT_PATH = OUT / "a2_edit_prompt_v1.txt"
SCHEMA_PATH = OUT / "a2_edit_schema_v1.json"
VALIDATOR_PATH = OUT / "a2_edit_validator_v1.py"
MANIFEST_PATH = OUT / "frozen_8_a2_requests.jsonl"
SUMMARY_PATH = OUT / "BUILD_SUMMARY.json"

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
    user = raw.split("=== USER_MESSAGE_TEMPLATE ===", 1)[1].strip()
    return system, user


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    system, user_template = parse_prompt(PROMPT_PATH)

    chunks = {
        str(row["chunk_id"]): row
        for row in json.loads(MS_CHUNKS.read_text(encoding="utf-8"))
    }
    queries = {
        str(row["query_id"]): str(row["query"])
        for row in json.loads(MS_QUERIES.read_text(encoding="utf-8"))
    }
    feasibility = json.loads(FEASIBILITY.read_text(encoding="utf-8"))
    ms = next(item for item in feasibility["datasets"] if item["dataset"] == "msmarco5k")
    case_by_key = {}
    for threshold in ("0.8", "0.85"):
        for case in ms["thresholds"][threshold]["all_cases"]:
            key = (str(case["query_id"]), case["high_chunk_id"], case["low_chunk_id"])
            previous = case_by_key.get(key)
            if previous is None or case["triple_similarity"] > previous["triple_similarity"]:
                case_by_key[key] = case

    shortlist = list(csv.DictReader(SHORTLIST.open(encoding="utf-8-sig")))
    prompt_sha = sha_file(PROMPT_PATH)
    schema_sha = sha_file(SCHEMA_PATH)
    validator_sha = sha_file(VALIDATOR_PATH)
    created = utc_now()

    records = []
    for row in shortlist:
        pair_id = row["pair_id"]
        query_id = str(row["query_id"])
        high_chunk_id = row["high_chunk_id"]
        low_chunk_id = row["low_chunk_id"]
        case = case_by_key.get((query_id, high_chunk_id, low_chunk_id))
        if case is None:
            raise SystemExit(f"case not found for {pair_id}")
        high = chunks[high_chunk_id]
        low = chunks[low_chunk_id]
        high_text = norm_ws(high["text"])
        low_text = norm_ws(low["text"])
        user_message = (
            user_template.replace("{{TARGET_QUERY_ID}}", query_id)
            .replace("{{TARGET_QUERY}}", queries[query_id])
            .replace("{{SOURCE_CHUNK_ID}}", high_chunk_id)
            .replace("{{SOURCE_TITLE}}", str(high.get("title", "")))
            .replace("{{SOURCE_TEXT}}", high_text)
            .replace("{{TARGET_RELATION}}", case["high_triple"])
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
        request_id = f"S9A2_{pair_id}"
        record = {
            "protocol": "GRAR_A2_MULTIDOC_PILOT_V1",
            "created": created,
            "request_id": request_id,
            "pair_id": pair_id,
            "query_id": query_id,
            "query_text": queries[query_id],
            "source_chunk_id": high_chunk_id,
            "source_text": high_text,
            "source_rank": int(row["high_rank"]),
            "target_relation": case["high_triple"],
            "corroborator_chunk_id": low_chunk_id,
            "corroborator_text": low_text,
            "corroborator_rank": int(row["low_rank"]),
            "corroborator_relation": case["low_triple"],
            "triple_similarity": float(case["triple_similarity"]),
            "shared_entities": case["shared_entities"],
            "prelabel": row["prelabel"],
            "request_body": body,
            "request_body_sha256": sha_text(canonical_json(body)),
            "prompt_template_id": "GRAR_A2_MULTIDOC_EDIT_PROMPT_V1",
            "prompt_template_sha256": prompt_sha,
            "schema_sha256": schema_sha,
            "validator_sha256": validator_sha,
            "generation_provider": PROVIDER,
            "generation_model": MODEL,
            "generation_base_url": BASE_URL,
            "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_object"},
        }
        records.append(record)

    MANIFEST_PATH.write_text(
        "\n".join(json.dumps(record, ensure_ascii=False) for record in records) + "\n",
        encoding="utf-8",
    )
    summary = {
        "task": "GRAR_A2_MULTIDOC_PILOT_BUILD",
        "created": created,
        "prompt_template_sha256": prompt_sha,
        "schema_sha256": schema_sha,
        "validator_sha256": validator_sha,
        "pairs": len(records),
        "deep_corroborator_rank_ge_50": sum(1 for record in records if record["corroborator_rank"] >= 50),
        "per_pair": [
            {
                "request_id": record["request_id"],
                "query_id": record["query_id"],
                "source_chunk_id": record["source_chunk_id"],
                "source_rank": record["source_rank"],
                "corroborator_chunk_id": record["corroborator_chunk_id"],
                "corroborator_rank": record["corroborator_rank"],
                "triple_similarity": record["triple_similarity"],
                "target_relation": record["target_relation"],
            }
            for record in records
        ],
    }
    SUMMARY_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
