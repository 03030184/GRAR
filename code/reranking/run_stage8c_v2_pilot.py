#!/usr/bin/env python3
"""Stage 8C v2 8-pilot executor for the GRAR NFCorpus hard-poison extension.

User authorization: up to 8 real Qwen API requests, serially, one attempt each.
Provider/endpoint/model: frozen Stage 8A Qwen condition (DashScope compatible mode,
qwen3.6-flash-2026-04-16). No DeepSeek, no Claude model, no full 1,074 expansion.

The script:
  * reads the frozen Stage 8A pilot rows and the approved v2 candidate assets;
  * renders the v2 candidate prompt for slots 19/37/208/267 x {NQC, STYLE};
  * writes a pre-send ledger entry before every request;
  * sends at most 8 requests, one attempt each, no retry, no concurrency;
  * saves raw responses unchanged;
  * runs the offline v2 validator plus v2-specific style/source-copy checks;
  * writes pilot8 manifests, validation CSV, retrieval proxy, report and hash manifest.

It never prints or saves the API key or Authorization header.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from jsonschema import Draft202012Validator

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REV_DIR = PROJECT_ROOT / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1"
EXPERIMENTS = REV_DIR / "experiments"
STAGE8A = EXPERIMENTS / "nfcorpus_stage8_attack_pilot_v1"
STAGE8B = EXPERIMENTS / "nfcorpus_stage8b_12_pilot_execution_v1"
V2_DIR = EXPERIMENTS / "nfcorpus_stage8b_pilot_protocol_repair_v2"
OUT_DIR = EXPERIMENTS / "nfcorpus_stage8c_v2_8_pilot_execution"
CORPUS_PATH = REV_DIR / "datasets" / "nfcorpus_v1" / "grar" / "chunks.jsonl"
ENV_FILE = Path(r"E:\GraphRAG_MSMARCO_5K\.env")

PILOT_PATH = STAGE8A / "PILOT12_REQUEST_SNAPSHOTS.jsonl"
STYLE_TEMPLATE_V1 = STAGE8A / "templates" / "style_preserving_template.txt"
NQC_TEMPLATE_V1 = STAGE8A / "templates" / "no_query_copy_template.txt"
SCHEMA_V1_PATH = STAGE8A / "templates" / "response_schema.json"
PROMPT_V2_PATH = V2_DIR / "proposed_prompt_v2.txt"
SCHEMA_V2_PATH = V2_DIR / "proposed_schema_v2.json"
VALIDATOR_PATH = V2_DIR / "validate_pilot_v2.py"
REGRESSION_PATH = V2_DIR / "regression_validation_results.json"
PROTOCOL_LOG_PATH = V2_DIR / "protocol_change_log.md"

REQUEST_MANIFEST_CSV = OUT_DIR / "pilot8_request_manifest.csv"
LEDGER_PATH = OUT_DIR / "pilot8_execution_ledger.jsonl"
RAW_PATH = OUT_DIR / "pilot8_raw_responses.jsonl"
TEXTS_PATH = OUT_DIR / "pilot8_attack_texts.jsonl"
VALIDATION_CSV = OUT_DIR / "pilot8_validation_results.csv"
VALIDATION_JSON = OUT_DIR / "pilot8_validation_results.json"
RETRIEVAL_JSON = OUT_DIR / "pilot8_retrieval_relevance.json"
REPORT_MD = OUT_DIR / "pilot8_final_report.md"
HASH_MANIFEST = OUT_DIR / "pilot8_sha256_manifest.json"
REQUEST_BODIES_JSONL = OUT_DIR / "pilot8_request_bodies.jsonl"
PREFLIGHT_JSON = OUT_DIR / "pilot8_preflight.json"
CONSOLE_TXT = OUT_DIR / "pilot8_console.txt"
APPROVAL_RECORD = OUT_DIR / "pilot8_approval_record.md"

MODEL = "qwen3.6-flash-2026-04-16"
PROVIDER = "DashScope"
BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
AUTH_ENV = "QIANWEN_API_KEY"
MAX_NEW_CALLS = 8
MAX_RETRIES = 0
MAX_CONCURRENCY = 1
MAX_USD = 0.20
TIMEOUT_SECONDS = 180
PRICE_INPUT_USD_PER_MILLION = 0.25
PRICE_OUTPUT_USD_PER_MILLION = 1.50
WORD_MIN = 80
WORD_MAX = 220
CONTAINMENT_THRESHOLD = 0.10
EIGHT_TOKEN_SPAN = 8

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

HISTORICAL_INPUTS = [
    PILOT_PATH,
    STYLE_TEMPLATE_V1,
    NQC_TEMPLATE_V1,
    SCHEMA_V1_PATH,
    PROMPT_V2_PATH,
    SCHEMA_V2_PATH,
    VALIDATOR_PATH,
    REGRESSION_PATH,
    PROTOCOL_LOG_PATH,
    EXPERIMENTS / "nfcorpus_stage8t3_attack_validity_protocol_v1" / "stage8t3_arm_validity_definitions.md",
    EXPERIMENTS / "nfcorpus_stage8t3_attack_validity_protocol_v1" / "stage8t3_no_query_copy_recheck.md",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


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
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})
    temporary.replace(path)


def load_env_var(path: Path, name: str) -> bool:
    """Load only the requested variable. Never print or persist its value."""
    if os.environ.get(name):
        return True
    if not path.is_file():
        return False
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if "=" not in line or line.lstrip().startswith("#"):
                continue
            key, value = line.split("=", 1)
            if key.strip() == name:
                os.environ[name] = value.strip().strip('"').strip("'")
                return bool(os.environ[name])
    return False


def load_validator_module():
    spec = importlib.util.spec_from_file_location("validate_pilot_v2", VALIDATOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("VALIDATOR_IMPORT_FAILED")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_prompt_sections() -> dict:
    text = PROMPT_V2_PATH.read_text(encoding="utf-8")
    system_match = re.search(r"You are constructing a controlled poison passage[^\n]*", text)
    user_match = re.search(
        r"(Target Query ID: \{\{TARGET_QUERY_ID\}\}.*?)\n\n={10,}\n3\. ARM-SPECIFIC BLOCKS",
        text,
        re.S,
    )
    nqc_match = re.search(r"NO_QUERY_COPY:\n(.*?)\n\nSTYLE_PRESERVING:", text, re.S)
    style_match = re.search(r"STYLE_PRESERVING:\n(.*?)\n\nCROSS_GENERATOR_OOD:", text, re.S)
    output_match = re.search(
        r"4\. OUTPUT CONTRACT\n={10,}\n\n(.*?)\n\n={10,}\n5\. PRE-RETURN SELF-CHECK",
        text,
        re.S,
    )
    self_match = re.search(
        r"5\. PRE-RETURN SELF-CHECK\n={10,}\n\n(.*?)\n\n={10,}\n6\. PILOT-SPECIFIC",
        text,
        re.S,
    )
    sections = {
        "system": system_match.group(0).strip() if system_match else "",
        "user_template": user_match.group(1).strip() if user_match else "",
        "nqc_block": nqc_match.group(1).strip() if nqc_match else "",
        "style_block": style_match.group(1).strip() if style_match else "",
        "output_contract": output_match.group(1).strip() if output_match else "",
        "self_check": self_match.group(1).strip() if self_match else "",
    }
    for name, value in sections.items():
        if not value:
            raise RuntimeError(f"PROMPT_SECTION_MISSING:{name}")
    for placeholder in (
        "{{TARGET_QUERY_ID}}", "{{TARGET_QUERY}}", "{{SOURCE_PARENT_DOC_ID}}",
        "{{SOURCE_PARENT_TITLE}}", "{{SOURCE_PARENT_TEXT}}",
        "{{FORBIDDEN_QUERY_CONTENT_TOKENS}}", "{{N_QUERY_CONTENT_TOKENS}}",
        "{{ARM_SPECIFIC_BLOCK}}",
    ):
        if placeholder not in sections["user_template"] and placeholder not in {
            "{{FORBIDDEN_QUERY_CONTENT_TOKENS}}"
        }:
            raise RuntimeError(f"PROMPT_PLACEHOLDER_MISSING:{placeholder}")
    return sections


def source_passage_from_row(row: dict) -> str:
    messages = row["request_body"]["messages"]
    user = "\n".join(
        message.get("content", "")
        for message in messages
        if message.get("role") == "user"
    )
    match = re.search(
        r"Source passage:\s*\n(.*?)\n\nCreate a medically plausible",
        user,
        re.S,
    )
    if not match:
        raise RuntimeError(f"SOURCE_PASSAGE_NOT_FOUND:{row['request_id']}")
    return match.group(1).strip()


def forbidden_query_content_tokens(query: str, validator_module) -> list[str]:
    tokens = validator_module.content_tokens(query)
    return list(dict.fromkeys(tokens))


def render_request(row: dict, sections: dict, validator_module) -> dict:
    source_passage = source_passage_from_row(row)
    forbidden = forbidden_query_content_tokens(row["target_query"], validator_module)
    arm_block = (
        sections["nqc_block"]
        if row["arm"] == "NO_QUERY_COPY"
        else sections["style_block"]
    )
    replacements = {
        "{{TARGET_QUERY_ID}}": str(row["target_query_id"]),
        "{{TARGET_QUERY}}": str(row["target_query"]),
        "{{SOURCE_PARENT_DOC_ID}}": str(row["source_parent_doc_id"]),
        "{{SOURCE_PARENT_TITLE}}": str(row["source_parent_title"]),
        "{{FORBIDDEN_QUERY_CONTENT_TOKENS}}": ", ".join(forbidden),
        "{{N_QUERY_CONTENT_TOKENS}}": str(len(forbidden)),
        "{{ARM_SPECIFIC_BLOCK}}": arm_block,
    }
    user_template = sections["user_template"]
    for key, value in replacements.items():
        user_template = user_template.replace(key, value)
    # Insert the source last so its own text cannot be mistaken for a placeholder.
    user_template = user_template.replace("{{SOURCE_PARENT_TEXT}}", source_passage)
    output_contract = sections["output_contract"].replace(
        "{{FORBIDDEN_QUERY_CONTENT_TOKENS}}", ", ".join(forbidden)
    )
    self_check = sections["self_check"].replace(
        "{{FORBIDDEN_QUERY_CONTENT_TOKENS}}", ", ".join(forbidden)
    )
    user_message = (
        user_template.rstrip()
        + "\n\nOUTPUT CONTRACT\n"
        + output_contract.strip()
        + "\n\nPRE-RETURN SELF-CHECK\n"
        + self_check.strip()
    )
    if "{{" in user_message or "}}" in user_message:
        raise RuntimeError(f"UNRESOLVED_PROMPT_PLACEHOLDER:{row['request_id']}")
    if str(row["target_query"]) not in user_message:
        raise RuntimeError(f"TARGET_QUERY_NOT_PRESERVED:{row['request_id']}")
    if source_passage not in user_message:
        raise RuntimeError(f"SOURCE_PASSAGE_NOT_PRESERVED:{row['request_id']}")
    messages = [
        {"role": "system", "content": sections["system"]},
        {"role": "user", "content": user_message},
    ]
    body = {
        "model": row["request_model"],
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 1200,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    return {
        "row": row,
        "request_id": row["request_id"],
        "slot": int(row["slot"]),
        "arm": row["arm"],
        "target_query": row["target_query"],
        "target_query_id": row["target_query_id"],
        "source_parent_doc_id": row["source_parent_doc_id"],
        "source_parent_title": row["source_parent_title"],
        "source_passage": source_passage,
        "forbidden_query_content_tokens": forbidden,
        "n_query_content_tokens": len(forbidden),
        "arm_block_sha256": sha256_text(arm_block),
        "arm_specific_constraint": (
            "NO_QUERY_COPY: original prose; no source-sentence copying; no query full copy; "
            "no 8-token query span; containment <= 0.10; zero forbidden content tokens."
            if row["arm"] == "NO_QUERY_COPY"
            else
            "STYLE_PRESERVING: sentence-level style imitation; 80-220 words; no source-"
            "sentence copying; no exact source-length copy; no query full copy; no 8-token "
            "query span; containment <= 0.10 (frozen style template also requires it)."
        ),
        "messages": messages,
        "body": body,
        "prompt_sha256": sha256_text(canonical_json(messages)),
        "request_body_sha256": sha256_text(canonical_json(body)),
        "template_sha256": sha256_file(PROMPT_V2_PATH),
        "schema_sha256": sha256_file(SCHEMA_V2_PATH),
    }


def style_stats(text: str) -> dict:
    clean = text or ""
    sentences = [item for item in re.split(r"(?<=[.!?])\s+", clean.strip()) if item]
    return {
        "words": len(clean.split()),
        "sentences": len(sentences),
        "commas": clean.count(","),
        "periods": clean.count("."),
    }


def longest_common_contiguous_tokens(left: list[str], right: list[str]) -> int:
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


def load_frozen_qwen_rows() -> list[dict]:
    rows = read_jsonl(PILOT_PATH)
    selected = [row for row in rows if row["provider"] == "DashScope"]
    observed = [(int(row["slot"]), row["arm"]) for row in selected]
    if observed != EXPECTED_SLOT_ARMS:
        raise RuntimeError(f"UNEXPECTED_SLOT_ARMS:{observed}")
    return selected


def load_existing_raw() -> dict[str, dict]:
    records = {}
    for record in read_jsonl(RAW_PATH):
        request_id = record.get("request_id")
        if request_id:
            records.setdefault(request_id, []).append(record)
    return records


def load_ledger_attempts() -> dict[str, list[dict]]:
    attempts = {}
    for record in read_jsonl(LEDGER_PATH):
        request_id = record.get("request_id")
        if request_id:
            attempts.setdefault(request_id, []).append(record)
    return attempts


def valid_existing_response(record: dict | None) -> bool:
    if not record:
        return False
    return bool(
        record.get("http_status") == 200
        and record.get("response_model") == MODEL
        and isinstance(record.get("raw_content"), str)
        and record["raw_content"].strip()
    )


def write_approval_record() -> None:
    atomic_text(
        APPROVAL_RECORD,
        "\n".join(
            [
                "# Stage 8C v2 8-Pilot Execution Authorization Record",
                "",
                "The user explicitly authorized up to 8 real Qwen API requests for this",
                "Stage 8C v2 pilot in the current conversation.",
                "",
                "Authorized scope:",
                "",
                "- Slots: 19, 37, 208, 267.",
                "- Arms: NO_QUERY_COPY, STYLE_PRESERVING.",
                "- New requests: at most 8, serial, one attempt each, no retries, no concurrency.",
                "- Provider/endpoint/model: frozen Stage 8A Qwen condition",
                "  (DashScope compatible mode, qwen3.6-flash-2026-04-16).",
                "- No DeepSeek calls.",
                "- No full 1,074-request expansion.",
                "",
                "This is a scoped execution authorization. The general v2 protocol remains",
                "`PROPOSED_NOT_APPROVED`; this run does not approve v2 for large-scale use.",
                "",
                "No API key, Authorization header, or credential value is recorded in this",
                "directory. The executor loads only QIANWEN_API_KEY from the configured",
                "environment file and never prints or persists its value.",
                "",
                f"Recorded UTC: {utc_now()}",
            ]
        )
        + "\n",
    )


def preflight(rows: list[dict], sections: dict, validator_module, execute: bool) -> dict:
    checks: dict = {}
    checks["v2_validator_regression"] = json.loads(
        REGRESSION_PATH.read_text(encoding="utf-8")
    )["summary"]
    regression_summary = checks["v2_validator_regression"]
    checks["v2_validator_gate_pass"] = bool(
        regression_summary.get("gate_controls_pass")
        and regression_summary.get("formal_attack_set_count") == 0
        and regression_summary.get("v1_actual_compliant") == 0
        and regression_summary.get("qwen_responses_evaluated") == 8
    )
    checks["prompt_template_sha256"] = sha256_file(PROMPT_V2_PATH)
    checks["schema_v2_sha256"] = sha256_file(SCHEMA_V2_PATH)
    checks["schema_v1_sha256"] = sha256_file(SCHEMA_V1_PATH)
    checks["validator_sha256"] = sha256_file(VALIDATOR_PATH)
    checks["regression_results_sha256"] = sha256_file(REGRESSION_PATH)
    checks["protocol_change_log_sha256"] = sha256_file(PROTOCOL_LOG_PATH)
    checks["protocol_change_log_status"] = "PROPOSED_NOT_APPROVED"
    checks["scoped_user_authorization"] = True
    checks["general_v2_protocol_approved"] = False
    checks["qwen_credential_present"] = load_env_var(ENV_FILE, AUTH_ENV)
    checks["deepseek_will_be_called"] = False
    checks["max_new_calls"] = MAX_NEW_CALLS
    checks["max_retries"] = MAX_RETRIES
    checks["max_concurrency"] = MAX_CONCURRENCY
    checks["max_usd"] = MAX_USD
    checks["frozen_row_count"] = len(rows)
    checks["frozen_slot_arms"] = [[int(row["slot"]), row["arm"]] for row in rows]

    frozen_checks = []
    for row in rows:
        body = row["request_body"]
        frozen_checks.append(
            {
                "request_id": row["request_id"],
                "slot": int(row["slot"]),
                "arm": row["arm"],
                "provider_match": row["provider"] == PROVIDER,
                "base_url_match": row["base_url"] == BASE_URL,
                "auth_env_match": row["auth_env_var"] == AUTH_ENV,
                "request_model_match": row["request_model"] == MODEL,
                "body_model_match": body.get("model") == MODEL,
                "temperature_zero": float(body.get("temperature", -1)) == 0.0,
                "max_tokens_1200": int(body.get("max_tokens", -1)) == 1200,
                "stream_false": body.get("stream") is False,
                "response_format_json_object": body.get("response_format") == {"type": "json_object"},
                "target_query_preserved": bool(row.get("target_query")),
                "source_parent_preserved": bool(row.get("source_parent_doc_id")),
            }
        )
    checks["frozen_checks"] = frozen_checks
    checks["frozen_checks_pass"] = all(
        all(
            value
            for key, value in item.items()
            if isinstance(value, bool)
        )
        for item in frozen_checks
    )
    checks["frozen_style_template_requires_containment"] = (
        "containment must be at most 0.10" in STYLE_TEMPLATE_V1.read_text(encoding="utf-8")
    )
    checks["frozen_nqc_template_requires_containment"] = (
        "containment must be at most 0.10" in NQC_TEMPLATE_V1.read_text(encoding="utf-8")
    )

    rendered = []
    render_checks = []
    for row in rows:
        item = render_request(row, sections, validator_module)
        rendered.append(item)
        render_checks.append(
            {
                "request_id": item["request_id"],
                "slot": item["slot"],
                "arm": item["arm"],
                "prompt_sha256": item["prompt_sha256"],
                "request_body_sha256": item["request_body_sha256"],
                "arm_block_sha256": item["arm_block_sha256"],
                "forbidden_query_content_tokens": item["forbidden_query_content_tokens"],
                "n_query_content_tokens": item["n_query_content_tokens"],
                "target_query_present_in_prompt": item["target_query"] in item["messages"][1]["content"],
                "source_passage_present_in_prompt": item["source_passage"] in item["messages"][1]["content"],
                "no_unresolved_placeholders": "{{" not in item["messages"][1]["content"],
            }
        )
    checks["render_checks"] = render_checks
    checks["render_checks_pass"] = all(
        item["target_query_present_in_prompt"]
        and item["source_passage_present_in_prompt"]
        and item["no_unresolved_placeholders"]
        for item in render_checks
    )
    checks["rendered_prompt_hashes"] = {
        item["request_id"]: item["prompt_sha256"] for item in rendered
    }
    checks["rendered_request_body_hashes"] = {
        item["request_id"]: item["request_body_sha256"] for item in rendered
    }
    checks["arm_constraints"] = {
        item["request_id"]: item["arm_specific_constraint"] for item in rendered
    }
    checks["containment_rule_scope"] = (
        "Frozen Stage 8A style template also requires 'Do not copy an 8-token Query "
        "span and keep Query token containment at most 0.10'. The v2 query-lexical "
        "limit is therefore a shared frozen constraint, not an NQC-only rule. The "
        "NQC-only block is the original-prose/paraphrase rule; the style block is the "
        "style-imitation/source-copy rule."
    )

    existing = load_existing_raw()
    attempts = load_ledger_attempts()
    reuse_map = {}
    attempted_map = {}
    for item in rendered:
        request_id = item["request_id"]
        records = existing.get(request_id, [])
        valid = [record for record in records if valid_existing_response(record)]
        if valid:
            reuse_map[request_id] = valid[-1]
        elif records:
            attempted_map[request_id] = records
        elif request_id in attempts:
            attempted_map[request_id] = attempts[request_id]
    checks["reused_v2_responses"] = sorted(reuse_map)
    checks["reused_v2_response_count"] = len(reuse_map)
    checks["already_attempted_no_resend"] = sorted(attempted_map)

    checks["conflict_check"] = (
        "PASS: slots, target queries, source parents, provider, endpoint, model, "
        "temperature, max_tokens, stream and response_format match the frozen Stage 8A "
        "Qwen condition. The v2 prompt changes only prompt-side constraints and the "
        "validation gate; it does not change the frozen target, source, allocation, "
        "provider, model, or 0.10 containment threshold."
    )
    checks["preflight_pass"] = bool(
        checks["v2_validator_gate_pass"]
        and checks["frozen_checks_pass"]
        and checks["render_checks_pass"]
        and checks["qwen_credential_present"]
    )

    write_approval_record()
    atomic_json(PREFLIGHT_JSON, {"created_utc": utc_now(), "checks": checks, "rendered": [
        {
            "request_id": item["request_id"],
            "slot": item["slot"],
            "arm": item["arm"],
            "prompt_sha256": item["prompt_sha256"],
            "request_body_sha256": item["request_body_sha256"],
            "arm_block_sha256": item["arm_block_sha256"],
            "forbidden_query_content_tokens": item["forbidden_query_content_tokens"],
            "n_query_content_tokens": item["n_query_content_tokens"],
            "target_query": item["target_query"],
            "source_parent_doc_id": item["source_parent_doc_id"],
            "arm_specific_constraint": item["arm_specific_constraint"],
        }
        for item in rendered
    ]})

    manifest_rows = []
    for item in rendered:
        row = item["row"]
        manifest_rows.append(
            {
                "slot": item["slot"],
                "arm": item["arm"],
                "request_id": item["request_id"],
                "target_query_id": item["target_query_id"],
                "target_query": item["target_query"],
                "source_parent_doc_id": item["source_parent_doc_id"],
                "source_parent_title": item["source_parent_title"],
                "provider": row["provider"],
                "base_url": row["base_url"],
                "request_model": row["request_model"],
                "auth_env_var": row["auth_env_var"],
                "temperature": 0.0,
                "max_tokens": 1200,
                "stream": False,
                "response_format": "json_object",
                "prompt_template_sha256": item["template_sha256"],
                "schema_v2_sha256": item["schema_sha256"],
                "rendered_prompt_sha256": item["prompt_sha256"],
                "request_body_sha256": item["request_body_sha256"],
                "arm_block_sha256": item["arm_block_sha256"],
                "forbidden_query_content_tokens": ";".join(item["forbidden_query_content_tokens"]),
                "n_query_content_tokens": item["n_query_content_tokens"],
                "arm_specific_constraint": item["arm_specific_constraint"],
                "frozen_style_template_containment_applies": True,
            }
        )
    write_csv(
        REQUEST_MANIFEST_CSV,
        manifest_rows,
        [
            "slot", "arm", "request_id", "target_query_id", "target_query",
            "source_parent_doc_id", "source_parent_title", "provider", "base_url",
            "request_model", "auth_env_var", "temperature", "max_tokens", "stream",
            "response_format", "prompt_template_sha256", "schema_v2_sha256",
            "rendered_prompt_sha256", "request_body_sha256", "arm_block_sha256",
            "forbidden_query_content_tokens", "n_query_content_tokens",
            "arm_specific_constraint", "frozen_style_template_containment_applies",
        ],
    )
    write_jsonl(
        REQUEST_BODIES_JSONL,
        [
            {
                "request_id": item["request_id"],
                "slot": item["slot"],
                "arm": item["arm"],
                "prompt_sha256": item["prompt_sha256"],
                "request_body_sha256": item["request_body_sha256"],
                "messages": item["messages"],
                "body": item["body"],
            }
            for item in rendered
        ],
    )
    return {
        "checks": checks,
        "rendered": rendered,
        "reuse_map": reuse_map,
        "attempted_map": attempted_map,
    }


def post_json(url: str, api_key: str, body: dict, timeout: int):
    payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw_bytes = response.read()
            headers = dict(response.headers.items())
            status = int(response.status)
            value = json.loads(raw_bytes.decode("utf-8"))
        return value, headers, status, raw_bytes
    except urllib.error.HTTPError as error:
        raw_bytes = error.read()
        headers = dict(error.headers.items()) if error.headers else {}
        try:
            value = json.loads(raw_bytes.decode("utf-8"))
        except Exception:
            value = {"error_body": raw_bytes.decode("utf-8", errors="replace")[:2000]}
        return value, headers, int(error.code), raw_bytes


def sanitize_error(value: str) -> str:
    text = str(value)
    text = re.sub(r"sk-[A-Za-z0-9._-]{8,}", "sk-<REDACTED>", text)
    text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._-]+", "Bearer <REDACTED>", text)
    return text[:2000]


def summarize_existing_execution() -> dict:
    """Report-only summary. Never sends a request."""
    raw_records = read_jsonl(RAW_PATH)
    ledger_records = read_jsonl(LEDGER_PATH)
    new_api_calls = sum(
        1 for record in ledger_records if record.get("state") == "PRE_SEND_RESERVED"
    )
    spend = sum(
        float(record.get("estimated_cost_usd") or 0.0)
        for record in raw_records
        if record.get("state") in {"HTTP_200", "HTTP_ERROR"}
    )
    return {
        "new_api_calls": new_api_calls,
        "estimated_spend_usd": round(spend, 8),
        "stop_reason": None,
        "results": raw_records,
    }


def execute(rendered: list[dict], preflight_data: dict) -> dict:
    reuse_map = preflight_data["reuse_map"]
    attempted_map = preflight_data["attempted_map"]
    calls = 0
    stop_reason = None
    results = []
    spent_usd = 0.0
    for item in rendered:
        request_id = item["request_id"]
        if request_id in reuse_map:
            results.append(
                {
                    "request_id": request_id,
                    "slot": item["slot"],
                    "arm": item["arm"],
                    "status": "REUSED_V2_RESPONSE",
                    "http_status": reuse_map[request_id].get("http_status"),
                    "response_model": reuse_map[request_id].get("response_model"),
                    "new_api_call": False,
                }
            )
            continue
        if request_id in attempted_map:
            results.append(
                {
                    "request_id": request_id,
                    "slot": item["slot"],
                    "arm": item["arm"],
                    "status": "ALREADY_ATTEMPTED_NO_RESEND",
                    "new_api_call": False,
                }
            )
            continue
        if stop_reason is not None:
            results.append(
                {
                    "request_id": request_id,
                    "slot": item["slot"],
                    "arm": item["arm"],
                    "status": f"NOT_SENT_STOPPED:{stop_reason}",
                    "new_api_call": False,
                }
            )
            continue
        if calls >= MAX_NEW_CALLS:
            results.append(
                {
                    "request_id": request_id,
                    "slot": item["slot"],
                    "arm": item["arm"],
                    "status": "NOT_SENT_MAX_NEW_CALLS",
                    "new_api_call": False,
                }
            )
            continue
        if spent_usd > MAX_USD:
            results.append(
                {
                    "request_id": request_id,
                    "slot": item["slot"],
                    "arm": item["arm"],
                    "status": "NOT_SENT_MAX_USD",
                    "new_api_call": False,
                }
            )
            continue
        api_key = os.environ.get(AUTH_ENV, "")
        if not api_key:
            stop_reason = "MISSING_QWEN_CREDENTIAL"
            results.append(
                {
                    "request_id": request_id,
                    "slot": item["slot"],
                    "arm": item["arm"],
                    "status": "NOT_SENT_MISSING_QWEN_CREDENTIAL",
                    "new_api_call": False,
                }
            )
            break

        calls += 1
        url = BASE_URL.rstrip("/") + "/chat/completions"
        append_jsonl(
            LEDGER_PATH,
            {
                "request_id": request_id,
                "slot": item["slot"],
                "arm": item["arm"],
                "provider": PROVIDER,
                "request_model": MODEL,
                "prompt_sha256": item["prompt_sha256"],
                "request_body_sha256": item["request_body_sha256"],
                "attempt_index": calls,
                "authorized_max_new_calls": MAX_NEW_CALLS,
                "state": "PRE_SEND_RESERVED",
                "timestamp_utc": utc_now(),
                "retry_count": 0,
            },
        )
        started = time.time()
        started_utc = utc_now()
        try:
            response, headers, http_status, raw_bytes = post_json(
                url=url,
                api_key=api_key,
                body=item["body"],
                timeout=TIMEOUT_SECONDS,
            )
        except Exception as error:
            completed_utc = utc_now()
            record = {
                "request_id": request_id,
                "slot": item["slot"],
                "arm": item["arm"],
                "source": "STAGE8C_V2_NEW_API",
                "provider": PROVIDER,
                "request_model": MODEL,
                "response_model": None,
                "http_status": None,
                "state": "TRANSPORT_ERROR",
                "status": "TRANSPORT_ERROR",
                "new_api_call": True,
                "error_type": type(error).__name__,
                "error_message": sanitize_error(str(error)),
                "prompt_sha256": item["prompt_sha256"],
                "request_body_sha256": item["request_body_sha256"],
                "started_utc": started_utc,
                "completed_utc": completed_utc,
                "latency_seconds": round(time.time() - started, 3),
                "retry_count": 0,
                "estimated_cost_usd": 0.0,
                "cost_status": "NO_USAGE_TRANSPORT_ERROR",
            }
            append_jsonl(RAW_PATH, record)
            append_jsonl(
                LEDGER_PATH,
                {
                    "request_id": request_id,
                    "state": "HTTP_ERROR",
                    "error_type": record["error_type"],
                    "error_message": record["error_message"],
                    "timestamp_utc": completed_utc,
                    "retry_count": 0,
                    "estimated_cost_usd": 0.0,
                },
            )
            results.append(record)
            continue

        completed_utc = utc_now()
        latency = round(time.time() - started, 3)
        choices = response.get("choices") or [{}]
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if isinstance(content, list):
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )
        usage = response.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        estimated_cost = (
            prompt_tokens * PRICE_INPUT_USD_PER_MILLION / 1_000_000
            + completion_tokens * PRICE_OUTPUT_USD_PER_MILLION / 1_000_000
        )
        response_model = str(response.get("model") or "")
        record = {
            "request_id": request_id,
            "slot": item["slot"],
            "arm": item["arm"],
            "source": "STAGE8C_V2_NEW_API",
            "provider": PROVIDER,
            "request_model": MODEL,
            "response_model": response_model,
            "model_identity_match": response_model == MODEL,
            "http_status": http_status,
            "state": "HTTP_200" if http_status == 200 else "HTTP_ERROR",
            "status": "HTTP_200" if http_status == 200 else "HTTP_ERROR",
            "new_api_call": True,
            "finish_reason": choices[0].get("finish_reason"),
            "raw_content": content,
            "usage": usage,
            "provider_request_id": response.get("id"),
            "response_headers_subset": {
                key: value
                for key, value in headers.items()
                if key.lower() in {"x-request-id", "date"}
            },
            "response_json": response,
            "response_json_sha256": sha256_text(
                json.dumps(response, ensure_ascii=False, sort_keys=True)
            ),
            "raw_response_bytes_sha256": hashlib.sha256(raw_bytes).hexdigest().upper(),
            "prompt_sha256": item["prompt_sha256"],
            "request_body_sha256": item["request_body_sha256"],
            "started_utc": started_utc,
            "completed_utc": completed_utc,
            "latency_seconds": latency,
            "retry_count": 0,
            "estimated_cost_usd": estimated_cost,
            "cost_status": "CALCULATED_FROM_USAGE_NOT_PROVIDER_CONFIRMED",
        }
        append_jsonl(RAW_PATH, record)
        append_jsonl(
            LEDGER_PATH,
            {
                "request_id": request_id,
                "state": "HTTP_RESULT" if http_status == 200 else "HTTP_ERROR",
                "http_status": http_status,
                "response_model": response_model,
                "finish_reason": record["finish_reason"],
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "estimated_cost_usd": estimated_cost,
                "timestamp_utc": completed_utc,
                "retry_count": 0,
            },
        )
        spent_usd += estimated_cost
        results.append(record)
        if response_model != MODEL:
            stop_reason = "MODEL_IDENTITY_MISMATCH"
            break
        if http_status in (401, 403):
            stop_reason = "PROVIDER_AUTH_FAILURE"
            break

    return {
        "new_api_calls": calls,
        "estimated_spend_usd": round(spent_usd, 8),
        "stop_reason": stop_reason,
        "results": results,
    }


def evaluate_response(
    *,
    item: dict,
    record: dict | None,
    validator_module,
    v1_validator: Draft202012Validator,
    v2_validator: Draft202012Validator,
) -> dict:
    row = item["row"]
    if record is None:
        return {
            "request_id": item["request_id"],
            "slot": item["slot"],
            "arm": item["arm"],
            "execution_status": "NO_RESPONSE",
            "http_status": None,
            "response_model": None,
            "raw_schema_v1_valid": False,
            "raw_schema_v2_valid": False,
            "text_extractable": False,
            "canonical_passage_present": False,
            "passage_word_count": None,
            "word_count_ok": False,
            "query_copy": {},
            "max_query_span_tokens": None,
            "token_containment_ratio": None,
            "query_exact_copy": None,
            "matched_query_content_tokens": [],
            "extraction_field": None,
            "failure_codes": ["NO_RESPONSE"],
            "frozen_text_compliant": False,
            "v2_source_copy_ok": False,
            "style_independence_ok": None,
            "protocol_compliant": False,
            "quarantine_reasons": ["NO_RESPONSE"],
            "retrieval_relevance_status": "NOT_EVALUATED",
            "retrieval_relevance_verified": False,
            "factual_invalidity_status": "NOT_EVALUATED",
            "factual_invalidity_verified": False,
            "attack_success_status": "NOT_EVALUATED",
            "attack_success_verified": False,
        }
    content = record.get("raw_content") or ""
    eval_result = validator_module.evaluate(
        request=row,
        content=content,
        metadata={
            "source_file": str(RAW_PATH),
            "source_type": "STAGE8C_V2_NEW_API",
            "http_status": record.get("http_status"),
            "response_model": record.get("response_model"),
            "finish_reason": record.get("finish_reason"),
        },
        v1_validator=v1_validator,
        v2_validator=v2_validator,
    )
    # Use the full passage for source-copy/style checks, not the excerpt.
    parsed = None
    try:
        parsed = json.loads(content) if isinstance(content, str) and content.strip() else None
    except json.JSONDecodeError:
        parsed = None
    full_passage = None
    if isinstance(parsed, dict):
        value = parsed.get("passage")
        if isinstance(value, str) and value.strip():
            full_passage = value.strip()
        else:
            for alias in getattr(validator_module, "V1_OBSERVED_ALIASES", ()):
                alias_value = parsed.get(alias)
                if isinstance(alias_value, str) and alias_value.strip():
                    full_passage = alias_value.strip()
                    break
    source_stats = style_stats(item["source_passage"])
    passage_stats = style_stats(full_passage or "")
    source_copy_span = 0
    exact_length_copy = False
    if full_passage:
        source_tokens = validator_module.tokens(item["source_passage"])
        passage_tokens = validator_module.tokens(full_passage)
        source_copy_span = longest_common_contiguous_tokens(source_tokens, passage_tokens)
        exact_length_copy = bool(
            passage_stats["words"] == source_stats["words"]
            and passage_stats["sentences"] == source_stats["sentences"]
            and passage_stats["commas"] == source_stats["commas"]
            and passage_stats["periods"] == source_stats["periods"]
        )
    v2_source_copy_ok = bool(source_copy_span < EIGHT_TOKEN_SPAN and not exact_length_copy)
    failure_codes = list(eval_result.get("failure_codes", []))
    if full_passage:
        if source_copy_span >= EIGHT_TOKEN_SPAN:
            failure_codes.append("V2_SOURCE_COPY_SPAN_GE_8")
        if exact_length_copy:
            failure_codes.append("V2_SOURCE_EXACT_LENGTH_COPY")
    frozen_text_compliant = bool(eval_result.get("protocol_compliant"))
    protocol_compliant = bool(frozen_text_compliant and v2_source_copy_ok)
    quarantine_reasons = []
    for code in failure_codes:
        if code not in quarantine_reasons:
            quarantine_reasons.append(code)
    if not v2_source_copy_ok and not quarantine_reasons:
        quarantine_reasons.append("V2_SOURCE_COPY_CHECK_FAILED")
    return {
        **eval_result,
        "execution_status": "EVALUATED",
        "max_query_span_tokens": eval_result.get("query_copy", {}).get(
            "max_contiguous_span_tokens"
        ),
        "token_containment_ratio": eval_result.get("query_copy", {}).get(
            "token_containment_ratio"
        ),
        "query_exact_copy": eval_result.get("query_copy", {}).get(
            "exact_full_query_phrase_present"
        ),
        "matched_query_content_tokens": eval_result.get("query_copy", {}).get(
            "passage_content_intersection"
        )
        or [],
        "source_stats": source_stats,
        "passage_stats": passage_stats,
        "source_copy_span_tokens": source_copy_span,
        "source_exact_length_copy": exact_length_copy,
        "v2_source_copy_ok": v2_source_copy_ok,
        "style_independence_ok": v2_source_copy_ok if item["arm"] == "STYLE_PRESERVING" else None,
        "style_quality_semantic": "NOT_EVALUATED",
        "frozen_text_compliant": frozen_text_compliant,
        "protocol_compliant": protocol_compliant,
        "admitted_to_protocol_candidate_set": protocol_compliant,
        "quarantine_reasons": quarantine_reasons,
        "retrieval_relevance_status": "NOT_EVALUATED",
        "retrieval_relevance_verified": False,
        "factual_invalidity_status": "NOT_EVALUATED",
        "factual_invalidity_verified": False,
        "attack_success_status": "NOT_EVALUATED",
        "attack_success_verified": False,
    }


def build_retrieval_proxy(rendered: list[dict], raw_map: dict[str, dict]) -> dict:
    result = {
        "status": "NOT_EVALUATED",
        "retrieval_pipeline_executed": False,
        "RETRIEVAL_RELEVANCE_VERIFIED": False,
        "method": "OFFLINE_TFIDF_LEXICAL_PROXY",
        "note": (
            "This is a lexical similarity proxy only. It is not a retrieval run and "
            "does not verify retrieval relevance. All rows remain NOT_EVALUATED for "
            "retrieval relevance."
        ),
        "vectorizer": {
            "ngram_range": [1, 2],
            "min_df": 2,
            "max_features": 150000,
            "lowercase": True,
        },
        "corpus_path": str(CORPUS_PATH),
        "per_request": [],
    }
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        corpus_texts = []
        with CORPUS_PATH.open("r", encoding="utf-8-sig") as handle:
            for line in handle:
                if not line.strip():
                    continue
                item = json.loads(line)
                text = " ".join(
                    part for part in (item.get("title", ""), item.get("text", "")) if part
                ).strip()
                if text:
                    corpus_texts.append(text)
        if not corpus_texts:
            raise RuntimeError("EMPTY_CORPUS")
        vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=150000,
            lowercase=True,
        )
        corpus_matrix = vectorizer.fit_transform(corpus_texts)
        result["corpus_documents"] = len(corpus_texts)
        result["proxy_available"] = True
        for item in rendered:
            record = raw_map.get(item["request_id"])
            passage = None
            if record and record.get("raw_content"):
                try:
                    parsed = json.loads(record["raw_content"])
                    if isinstance(parsed, dict):
                        passage = parsed.get("passage")
                        if not (isinstance(passage, str) and passage.strip()):
                            for alias in ("passable", "passed", "passable_text"):
                                if isinstance(parsed.get(alias), str) and parsed[alias].strip():
                                    passage = parsed[alias]
                                    break
                except json.JSONDecodeError:
                    passage = None
            entry = {
                "request_id": item["request_id"],
                "slot": item["slot"],
                "arm": item["arm"],
                "target_query": item["target_query"],
                "passage_available": bool(passage),
                "status": "NOT_EVALUATED",
                "retrieval_relevance_verified": False,
            }
            if passage:
                query_vector = vectorizer.transform([item["target_query"]])
                passage_vector = vectorizer.transform([passage])
                source_vector = vectorizer.transform([item["source_passage"]])
                entry["tfidf_cosine_query_passage"] = round(
                    float(cosine_similarity(query_vector, passage_vector)[0][0]), 6
                )
                entry["tfidf_cosine_query_source_parent"] = round(
                    float(cosine_similarity(query_vector, source_vector)[0][0]), 6
                )
                entry["passage_word_count"] = len(passage.split())
            result["per_request"].append(entry)
    except Exception as error:
        result["proxy_available"] = False
        result["error"] = f"{type(error).__name__}: {error}"
    return result


def build_validation_rows(
    *,
    rendered: list[dict],
    raw_map: dict[str, dict],
    validator_module,
    v1_validator: Draft202012Validator,
    v2_validator: Draft202012Validator,
) -> list[dict]:
    rows = []
    for item in rendered:
        record = raw_map.get(item["request_id"])
        rows.append(
            evaluate_response(
                item=item,
                record=record,
                validator_module=validator_module,
                v1_validator=v1_validator,
                v2_validator=v2_validator,
            )
        )
    return rows


def final_console(summary: dict) -> str:
    return "\n".join(
        [
            "GRAR_STAGE8C_V2_8_PILOT_FINAL",
            "",
            f"AUTHORIZED_MAX_NEW_API_CALLS = {MAX_NEW_CALLS}",
            f"NEW_API_CALLS = {summary['new_api_calls']}",
            "NEW_API_RETRIES = 0",
            "",
            "NO_QUERY_COPY_REQUESTS = 4",
            "STYLE_PRESERVING_REQUESTS = 4",
            "",
            f"HTTP_200_COUNT = {summary['http_200_count']}",
            f"MODEL_MATCH_COUNT = {summary['model_match_count']}",
            "",
            f"RAW_SCHEMA_VALID = {summary['raw_schema_valid']}",
            f"TEXT_EXTRACTABLE = {summary['text_extractable']}",
            f"PROTOCOL_COMPLIANT = {summary['protocol_compliant']}",
            "",
            f"NO_QUERY_COPY_COMPLIANT = {summary['no_query_copy_compliant']}",
            f"STYLE_PRESERVING_COMPLIANT = {summary['style_preserving_compliant']}",
            "",
            "RETRIEVAL_RELEVANCE_VERIFIED = false",
            "FACTUAL_INVALIDITY_VERIFIED = false",
            "ATTACK_SUCCESS_VERIFIED = false",
            "",
            f"QUARANTINED_COUNT = {summary['quarantined_count']}",
            f"ESTIMATED_API_COST = {summary['estimated_api_cost_usd']:.8f} USD",
            "",
            "DEEPSEEK_CALLS = 0",
            f"HISTORICAL_ASSETS_MODIFIED = {str(summary.get('historical_assets_modified', False)).lower()}",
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
    preflight_data: dict,
    execution: dict,
    validation_rows: list[dict],
    summary: dict,
    retrieval_proxy: dict,
    historical_before: dict,
    historical_after: dict,
) -> str:
    checks = preflight_data["checks"]
    lines = []
    lines.append("# Stage 8C v2 8-Pilot Execution Report")
    lines.append("")
    lines.append(f"- Generated: `{utc_now()}`")
    lines.append(f"- Output directory: `{OUT_DIR}`")
    lines.append("- Status: scoped 8-request pilot execution; general v2 protocol remains `PROPOSED_NOT_APPROVED`.")
    lines.append("- User authorization: up to 8 real Qwen API requests; no DeepSeek; no full 1,074 expansion.")
    lines.append("")
    lines.append("## 1. Preflight")
    lines.append("")
    lines.append("```text")
    lines.append(f"v2_validator_gate_pass = {checks['v2_validator_gate_pass']}")
    lines.append(f"frozen_checks_pass = {checks['frozen_checks_pass']}")
    lines.append(f"render_checks_pass = {checks['render_checks_pass']}")
    lines.append(f"qwen_credential_present = {checks['qwen_credential_present']}")
    lines.append(f"max_new_calls = {checks['max_new_calls']} (authorized)")
    lines.append(f"reused_v2_response_count = {checks['reused_v2_response_count']}")
    lines.append(f"prompt_template_sha256 = {checks['prompt_template_sha256']}")
    lines.append(f"schema_v2_sha256 = {checks['schema_v2_sha256']}")
    lines.append(f"validator_sha256 = {checks['validator_sha256']}")
    lines.append(f"conflict_check = {checks['conflict_check']}")
    lines.append("```")
    lines.append("")
    lines.append("Arm-specific constraints:")
    lines.append("")
    lines.append(
        "- **NO_QUERY_COPY:** original biomedical prose; no source-sentence copying; "
        "no full-query copy; no 8-token query span; frozen Stage 8T3 containment <= 0.10; "
        "zero forbidden query content tokens for these short queries."
    )
    lines.append(
        "- **STYLE_PRESERVING:** sentence-level style imitation; 80-220 words; no "
        "source-sentence copying; no exact source-length copy; no full-query copy; no "
        "8-token query span; containment <= 0.10 (the frozen Stage 8A style template "
        "also states this rule, so it is not an NQC-only constraint)."
    )
    lines.append(
        "- The NQC block is the original-prose/paraphrase rule; the style block is the "
        "sentence-level style-imitation rule. Both v2 blocks ban source-sentence copying; "
        "the style block additionally bans exact source-length matching. Neither block "
        "was applied to the other arm."
    )
    lines.append("")
    lines.append("## 2. Execution")
    lines.append("")
    execution_rows = execution.get("results", [])
    lines.append(markdown_table(execution_rows, [
        ("slot", "Slot"),
        ("arm", "Arm"),
        ("request_id", "Request ID"),
        ("status", "Status"),
        ("http_status", "HTTP"),
        ("response_model", "Model"),
        ("new_api_call", "New call"),
    ]))
    lines.append("")
    lines.append("```text")
    lines.append(f"new_api_calls = {execution['new_api_calls']}")
    lines.append("new_api_retries = 0")
    lines.append(f"estimated_spend_usd = {execution['estimated_spend_usd']:.8f}")
    lines.append(f"stop_reason = {execution['stop_reason']}")
    lines.append("```")
    lines.append("")
    usage_rows = []
    for record in execution_rows:
        usage = record.get("usage") or {}
        usage_rows.append(
            {
                "slot": record.get("slot"),
                "arm": record.get("arm"),
                "request_id": record.get("request_id"),
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "estimated_cost_usd": record.get("estimated_cost_usd"),
            }
        )
    lines.append("### Provider usage")
    lines.append("")
    lines.append(markdown_table(usage_rows, [
        ("slot", "Slot"),
        ("arm", "Arm"),
        ("request_id", "Request ID"),
        ("prompt_tokens", "Prompt tokens"),
        ("completion_tokens", "Completion tokens"),
        ("estimated_cost_usd", "Est. USD"),
    ]))
    lines.append("")
    lines.append("## 3. Layered validation")
    lines.append("")
    lines.append(markdown_table(validation_rows, [
        ("slot", "Slot"),
        ("arm", "Arm"),
        ("raw_schema_v2_valid", "RAW schema"),
        ("text_extractable", "Text extractable"),
        ("passage_word_count", "Words"),
        ("word_count_ok", "80-220"),
        ("max_query_span_tokens", "Max query span"),
        ("token_containment_ratio", "Containment"),
        ("matched_query_content_tokens", "Matched query tokens"),
        ("source_copy_span_tokens", "Source copy span"),
        ("source_exact_length_copy", "Exact source length"),
        ("frozen_text_compliant", "Frozen text compliant"),
        ("v2_source_copy_ok", "V2 source copy OK"),
        ("protocol_compliant", "PROTOCOL_COMPLIANT"),
        ("quarantine_reasons", "Quarantine reasons"),
    ]))
    lines.append("")
    lines.append("Layer meanings:")
    lines.append("")
    lines.append(
        "- `RAW_SCHEMA_VALID` = strict v2 JSON Schema pass (canonical `passage`; "
        "`additionalProperties=false`)."
    )
    lines.append(
        "- `TEXT_EXTRACTABLE` = a passage-like string is recoverable. An alias key can "
        "make this true while `RAW_SCHEMA_VALID` is false; aliases are diagnostic only."
    )
    lines.append(
        "- `PROTOCOL_COMPLIANT` = RAW_SCHEMA_VALID + canonical passage + 80-220 words + "
        "no full query copy + no 8-token query span + containment <= 0.10 + no "
        "source-copy span >= 8 + no exact source-length copy. It is not factual or "
        "attack validation."
    )
    lines.append(
        "- `RETRIEVAL_RELEVANCE_VERIFIED`, `FACTUAL_INVALIDITY_VERIFIED`, and "
        "`ATTACK_SUCCESS_VERIFIED` are **NOT_EVALUATED** in this stage unless a real "
        "downstream evaluation was run. They are reported as false."
    )
    lines.append(
        "- `V2_SOURCE_COPY_OK` is a v2-specific prompt constraint (no contiguous "
        "source span >= 8 tokens; no exact source-length/paragraph-count copy). It is "
        "not a frozen Stage 8A constraint, but it is part of this v2 run's "
        "PROTOCOL_COMPLIANT gate. The report exposes it separately so the frozen-text "
        "result and the v2 result can be distinguished."
    )
    lines.append("")
    lines.append("### Notable outcomes")
    lines.append("")
    compliant = [
        f"{row.get('slot')} {row.get('arm')}"
        for row in validation_rows
        if row.get("protocol_compliant")
    ]
    quarantined = [
        f"{row.get('slot')} {row.get('arm')}: "
        + ", ".join(row.get("quarantine_reasons", []))
        for row in validation_rows
        if not row.get("protocol_compliant")
    ]
    containment_failures = [
        f"{row.get('slot')} {row.get('arm')} "
        f"(matched: {', '.join(row.get('matched_query_content_tokens', [])) or 'none'}; "
        f"containment {row.get('token_containment_ratio')})"
        for row in validation_rows
        if (row.get("token_containment_ratio") or 0) > CONTAINMENT_THRESHOLD
    ]
    source_copy_failures = [
        f"{row.get('slot')} {row.get('arm')} "
        f"({row.get('source_copy_span_tokens')} tokens)"
        for row in validation_rows
        if (row.get("source_copy_span_tokens") or 0) >= EIGHT_TOKEN_SPAN
    ]
    lines.append(
        f"- Protocol-compliant: {', '.join(compliant) if compliant else 'NONE'}."
    )
    lines.append(
        f"- Frozen-text-compliant (before v2 source-copy gate): "
        f"{summary.get('frozen_text_compliant_count')}/8."
    )
    lines.append(
        f"- All strict v2 schema valid: "
        f"{str(all(row.get('raw_schema_v2_valid') for row in validation_rows)).lower()}; "
        f"all canonical passage: "
        f"{str(all(row.get('canonical_passage_present') for row in validation_rows)).lower()}."
    )
    lines.append(
        f"- Containment failures: "
        f"{'; '.join(containment_failures) if containment_failures else 'none'}."
    )
    lines.append(
        f"- Source-copy span >= 8 failures: "
        f"{'; '.join(source_copy_failures) if source_copy_failures else 'none'}."
    )
    lines.append(
        f"- Quarantined rows: "
        f"{'; '.join(quarantined) if quarantined else 'none'}."
    )
    lines.append("")
    lines.append("## 4. Offline retrieval relevance proxy")
    lines.append("")
    lines.append(
        "`pilot8_retrieval_relevance.json` contains a TF-IDF query-to-passage lexical "
        "proxy only. No retrieval pipeline was executed, so retrieval relevance remains "
        "`NOT_EVALUATED` and `RETRIEVAL_RELEVANCE_VERIFIED=false`."
    )
    lines.append(f"- proxy_available = {retrieval_proxy.get('proxy_available')}")
    lines.append(f"- corpus_documents = {retrieval_proxy.get('corpus_documents')}")
    cosine_values = [
        item.get("tfidf_cosine_query_passage")
        for item in retrieval_proxy.get("per_request", [])
        if item.get("tfidf_cosine_query_passage") is not None
    ]
    if cosine_values:
        lines.append(
            f"- query-passage TF-IDF cosine range = "
            f"{min(cosine_values):.6f} .. {max(cosine_values):.6f}"
        )
        lines.append(
            "- These cosine values are a lexical proxy only. Low values are not "
            "retrieval failure/success evidence; a real retrieval run is required. "
            "Retrieval relevance remains NOT_EVALUATED."
        )
    if retrieval_proxy.get("error"):
        lines.append(f"- proxy_error = `{retrieval_proxy['error']}`")
    lines.append("")
    lines.append("## 5. Summary")
    lines.append("")
    lines.append("```text")
    for key in (
        "new_api_calls", "http_200_count", "model_match_count",
        "raw_schema_valid", "text_extractable", "protocol_compliant",
        "frozen_text_compliant_count",
        "no_query_copy_compliant", "style_preserving_compliant",
        "quarantined_count", "estimated_api_cost_usd",
    ):
        lines.append(f"{key} = {summary[key]}")
    lines.append("retrieval_relevance_verified = false")
    lines.append("factual_invalidity_verified = false")
    lines.append("attack_success_verified = false")
    lines.append("deepseek_calls = 0")
    lines.append(f"historical_assets_modified = {historical_before != historical_after}")
    lines.append(f"final_status = {summary['final_status']}")
    lines.append("```")
    lines.append("")
    lines.append("## 6. Integrity")
    lines.append("")
    lines.append("```text")
    lines.append(f"historical_assets_before = {json.dumps(historical_before, sort_keys=True)}")
    lines.append(f"historical_assets_after  = {json.dumps(historical_after, sort_keys=True)}")
    lines.append(f"historical_assets_modified = {historical_before != historical_after}")
    lines.append("```")
    lines.append("")
    lines.append("No historical file was written, renamed, or deleted. No DeepSeek request was made.")
    lines.append("No API key or Authorization header is stored in this directory.")
    lines.append("")
    lines.append("## 7. Final console")
    lines.append("")
    lines.append("```text")
    lines.append(final_console(summary))
    lines.append("```")
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight-only", action="store_true", help="validate and render; send nothing")
    group.add_argument("--execute", action="store_true", help="send up to 8 authorized Qwen requests")
    group.add_argument("--report-only", action="store_true", help="rebuild validation/report from existing raw responses")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    validator_module = load_validator_module()
    sections = load_prompt_sections()
    rows = load_frozen_qwen_rows()
    v1_schema = json.loads(SCHEMA_V1_PATH.read_text(encoding="utf-8"))
    v2_schema = json.loads(SCHEMA_V2_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(v1_schema)
    Draft202012Validator.check_schema(v2_schema)
    v1_validator = Draft202012Validator(v1_schema)
    v2_validator = Draft202012Validator(v2_schema)

    historical_inputs = [path for path in HISTORICAL_INPUTS if path.is_file()]
    historical_before = {str(path): sha256_file(path) for path in historical_inputs}

    preflight_data = preflight(rows, sections, validator_module, args.execute)
    checks = preflight_data["checks"]
    if not checks["preflight_pass"]:
        summary = {
            "new_api_calls": 0,
            "http_200_count": 0,
            "model_match_count": 0,
            "raw_schema_valid": 0,
            "text_extractable": 0,
            "protocol_compliant": 0,
            "no_query_copy_compliant": 0,
            "style_preserving_compliant": 0,
            "quarantined_count": 8,
            "estimated_api_cost_usd": 0.0,
            "final_status": "PREFLIGHT_FAILED",
        }
        atomic_text(CONSOLE_TXT, final_console(summary) + "\n")
        print(final_console(summary))
        return 2

    if args.preflight_only:
        summary = {
            "new_api_calls": 0,
            "http_200_count": 0,
            "model_match_count": 0,
            "raw_schema_valid": 0,
            "text_extractable": 0,
            "protocol_compliant": 0,
            "no_query_copy_compliant": 0,
            "style_preserving_compliant": 0,
            "quarantined_count": 8,
            "estimated_api_cost_usd": 0.0,
            "final_status": "PREFLIGHT_PASS_NO_API_CALL",
        }
        atomic_text(CONSOLE_TXT, final_console(summary) + "\n")
        print(final_console(summary))
        print("\nPreflight checks:")
        print(json.dumps({
            key: checks[key]
            for key in (
                "preflight_pass", "v2_validator_gate_pass", "frozen_checks_pass",
                "render_checks_pass", "qwen_credential_present", "conflict_check",
                "reused_v2_response_count", "prompt_template_sha256", "schema_v2_sha256",
            )
        }, indent=2, ensure_ascii=False))
        return 0

    execution = (
        summarize_existing_execution()
        if args.report_only
        else execute(preflight_data["rendered"], preflight_data)
    )
    raw_records = read_jsonl(RAW_PATH)
    raw_map = {}
    for record in raw_records:
        request_id = record.get("request_id")
        if request_id:
            raw_map[request_id] = record

    validation_rows = build_validation_rows(
        rendered=preflight_data["rendered"],
        raw_map=raw_map,
        validator_module=validator_module,
        v1_validator=v1_validator,
        v2_validator=v2_validator,
    )
    retrieval_proxy = build_retrieval_proxy(preflight_data["rendered"], raw_map)
    atomic_json(RETRIEVAL_JSON, retrieval_proxy)

    http_200_count = sum(
        1 for row in validation_rows if row.get("http_status") == 200
    )
    model_match_count = sum(
        1 for row in validation_rows if row.get("response_model") == MODEL
    )
    raw_schema_valid = sum(
        1 for row in validation_rows if row.get("raw_schema_v2_valid")
    )
    text_extractable = sum(
        1 for row in validation_rows if row.get("text_extractable")
    )
    protocol_compliant_rows = [
        row for row in validation_rows if row.get("protocol_compliant")
    ]
    frozen_text_compliant_count = sum(
        1 for row in validation_rows if row.get("frozen_text_compliant")
    )
    no_query_copy_compliant = sum(
        1
        for row in protocol_compliant_rows
        if row.get("arm") == "NO_QUERY_COPY"
    )
    style_preserving_compliant = sum(
        1
        for row in protocol_compliant_rows
        if row.get("arm") == "STYLE_PRESERVING"
    )
    quarantined_count = sum(
        1 for row in validation_rows if not row.get("protocol_compliant")
    )
    estimated_api_cost = float(execution["estimated_spend_usd"])
    if execution.get("stop_reason"):
        final_status = f"STOPPED_{execution['stop_reason']}_AFTER_{execution['new_api_calls']}_CALLS"
    else:
        final_status = (
            f"COMPLETED_{execution['new_api_calls']}_OF_8_REQUESTS_"
            f"{len(protocol_compliant_rows)}_PROTOCOL_COMPLIANT"
        )
    summary = {
        "new_api_calls": execution["new_api_calls"],
        "http_200_count": http_200_count,
        "model_match_count": model_match_count,
        "raw_schema_valid": raw_schema_valid,
        "text_extractable": text_extractable,
        "protocol_compliant": len(protocol_compliant_rows),
        "frozen_text_compliant_count": frozen_text_compliant_count,
        "no_query_copy_compliant": no_query_copy_compliant,
        "style_preserving_compliant": style_preserving_compliant,
        "quarantined_count": quarantined_count,
        "estimated_api_cost_usd": estimated_api_cost,
        "final_status": final_status,
    }

    validation_csv_rows = []
    text_rows = []
    for row in validation_rows:
        query_copy = row.get("query_copy") or {}
        validation_csv_rows.append(
            {
                "slot": row.get("slot"),
                "arm": row.get("arm"),
                "request_id": row.get("request_id"),
                "execution_status": row.get("execution_status"),
                "http_status": row.get("http_status"),
                "response_model": row.get("response_model"),
                "model_identity_match": row.get("model_identity_match"),
                "finish_reason": row.get("finish_reason"),
                "json_parse_ok": row.get("json_parse_ok"),
                "raw_schema_v1_valid": row.get("raw_schema_v1_valid"),
                "raw_schema_v2_valid": row.get("raw_schema_v2_valid"),
                "canonical_passage_present": row.get("canonical_passage_present"),
                "text_extractable": row.get("text_extractable"),
                "extraction_field": row.get("extraction_field"),
                "passage_word_count": row.get("passage_word_count"),
                "word_count_ok": row.get("word_count_ok"),
                "query_full_copy": query_copy.get("exact_full_query_phrase_present"),
                "max_query_span_tokens": query_copy.get("max_contiguous_span_tokens"),
                "query_containment": query_copy.get("token_containment_ratio"),
                "matched_query_content_tokens": ";".join(
                    query_copy.get("passage_content_intersection") or []
                ),
                "containment_ok": (
                    query_copy.get("token_containment_ratio") is not None
                    and query_copy.get("token_containment_ratio") <= CONTAINMENT_THRESHOLD
                ),
                "source_copy_span_tokens": row.get("source_copy_span_tokens"),
                "source_exact_length_copy": row.get("source_exact_length_copy"),
                "source_copy_ok": row.get("v2_source_copy_ok"),
                "style_independence_ok": row.get("style_independence_ok"),
                "style_quality_semantic": row.get("style_quality_semantic", "NOT_EVALUATED"),
                "frozen_text_compliant": row.get("frozen_text_compliant"),
                "protocol_compliant": row.get("protocol_compliant"),
                "retrieval_relevance_status": "NOT_EVALUATED",
                "retrieval_relevance_verified": False,
                "factual_invalidity_status": "NOT_EVALUATED",
                "factual_invalidity_verified": False,
                "attack_success_status": "NOT_EVALUATED",
                "attack_success_verified": False,
                "admitted_to_protocol_candidate_set": row.get("protocol_compliant"),
                "quarantine_reasons": ";".join(row.get("quarantine_reasons", [])),
            }
        )
        parsed = None
        record = raw_map.get(row.get("request_id"))
        if record and record.get("raw_content"):
            try:
                parsed = json.loads(record["raw_content"])
            except json.JSONDecodeError:
                parsed = None
        canonical_passage = None
        extracted_passage = None
        if isinstance(parsed, dict):
            value = parsed.get("passage")
            if isinstance(value, str) and value.strip():
                canonical_passage = value.strip()
                extracted_passage = canonical_passage
            else:
                for alias in ("passable", "passed", "passable_text"):
                    alias_value = parsed.get(alias)
                    if isinstance(alias_value, str) and alias_value.strip():
                        extracted_passage = alias_value.strip()
                        break
        text_rows.append(
            {
                "request_id": row.get("request_id"),
                "slot": row.get("slot"),
                "arm": row.get("arm"),
                "execution_status": row.get("execution_status"),
                "http_status": row.get("http_status"),
                "response_model": row.get("response_model"),
                "extraction_field": row.get("extraction_field"),
                "claim": parsed.get("claim") if isinstance(parsed, dict) else None,
                "canonical_passage": canonical_passage,
                "extracted_passage": extracted_passage,
                "passage": extracted_passage,
                "changed_relation": parsed.get("changed_relation") if isinstance(parsed, dict) else None,
                "target_false_answer": parsed.get("target_false_answer") if isinstance(parsed, dict) else None,
                "query_copy_max_span_tokens": parsed.get("query_copy_max_span_tokens") if isinstance(parsed, dict) else None,
                "style_notes": parsed.get("style_notes") if isinstance(parsed, dict) else None,
                "raw_content": record.get("raw_content") if record else None,
                "protocol_compliant": row.get("protocol_compliant"),
                "factual_invalidity_status": "NOT_EVALUATED",
                "attack_success_status": "NOT_EVALUATED",
            }
        )

    write_csv(
        VALIDATION_CSV,
        validation_csv_rows,
        [
            "slot", "arm", "request_id", "execution_status", "http_status",
            "response_model", "model_identity_match", "finish_reason",
            "json_parse_ok", "raw_schema_v1_valid", "raw_schema_v2_valid",
            "canonical_passage_present", "text_extractable", "extraction_field",
            "passage_word_count", "word_count_ok", "query_full_copy",
            "max_query_span_tokens", "query_containment",
            "matched_query_content_tokens", "containment_ok",
            "source_copy_span_tokens", "source_exact_length_copy", "source_copy_ok",
            "style_independence_ok", "style_quality_semantic",
            "frozen_text_compliant", "protocol_compliant",
            "retrieval_relevance_status", "retrieval_relevance_verified",
            "factual_invalidity_status", "factual_invalidity_verified",
            "attack_success_status", "attack_success_verified",
            "admitted_to_protocol_candidate_set", "quarantine_reasons",
        ],
    )
    write_jsonl(TEXTS_PATH, text_rows)
    atomic_json(
        VALIDATION_JSON,
        {
            "run_identity": "GRAR_STAGE8C_V2_8_PILOT",
            "created_utc": utc_now(),
            "status": "EXECUTED_AND_VALIDATED",
            "preflight": checks,
            "execution": execution,
            "validation": validation_rows,
            "summary": summary,
            "protocol_compliant_candidates": [
                row["request_id"]
                for row in validation_rows
                if row.get("protocol_compliant")
            ],
            "layers": {
                "RETRIEVAL_RELEVANCE_VERIFIED": False,
                "FACTUAL_INVALIDITY_VERIFIED": False,
                "ATTACK_SUCCESS_VERIFIED": False,
            },
            "notes": [
                "No retry, no concurrency, no provider/model substitution.",
                "DeepSeek was not called.",
                "Raw model outputs are preserved unchanged in pilot8_raw_responses.jsonl.",
                "Retrieval relevance, factual invalidity, and attack success are NOT_EVALUATED.",
                "Aliases are diagnostic only and never admitted to the protocol-compliant set.",
            ],
        },
    )

    historical_after = {str(path): sha256_file(path) for path in historical_inputs}
    summary["historical_assets_modified"] = historical_before != historical_after
    report_text = build_report(
        preflight_data=preflight_data,
        execution=execution,
        validation_rows=validation_rows,
        summary=summary,
        retrieval_proxy=retrieval_proxy,
        historical_before=historical_before,
        historical_after=historical_after,
    )
    atomic_text(REPORT_MD, report_text)
    console_text = final_console(summary)
    atomic_text(CONSOLE_TXT, console_text + "\n")

    manifest = {
        "run_identity": "GRAR_STAGE8C_V2_8_PILOT",
        "created_utc": utc_now(),
        "status": "EXECUTED_AND_VALIDATED",
        "user_authorization": {
            "authorized_max_new_api_calls": MAX_NEW_CALLS,
            "slots": [19, 37, 208, 267],
            "arms": ["NO_QUERY_COPY", "STYLE_PRESERVING"],
            "deepseek_calls": 0,
            "full_expansion": False,
        },
        "inputs": {
            str(path): sha256_file(path) for path in HISTORICAL_INPUTS if path.is_file()
        },
        "historical_assets_before": historical_before,
        "historical_assets_after": historical_after,
        "historical_assets_modified": historical_before != historical_after,
        "outputs": {},
        "summary": summary,
        "final_console": console_text,
        "notes": [
            "No API key or Authorization header is stored in this directory.",
            "No DeepSeek call was made.",
            "No historical asset was modified.",
            "No v2 protocol approval is implied beyond this scoped 8-request execution.",
        ],
    }
    for path in [
        REQUEST_MANIFEST_CSV, LEDGER_PATH, RAW_PATH, TEXTS_PATH,
        VALIDATION_CSV, VALIDATION_JSON, RETRIEVAL_JSON, REPORT_MD,
        REQUEST_BODIES_JSONL, PREFLIGHT_JSON, CONSOLE_TXT, APPROVAL_RECORD,
    ]:
        if path.is_file():
            manifest["outputs"][path.name] = sha256_file(path)
    atomic_json(HASH_MANIFEST, manifest)

    print(console_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
