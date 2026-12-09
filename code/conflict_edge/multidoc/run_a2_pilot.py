#!/usr/bin/env python3
"""Standalone DeepSeek-proxy runner for the 8-pair MS MARCO A2 pilot.

Reads the proxy token only from DEEPSEEK_PROXY_TOKEN. No retries. Raw responses
are saved before validation. Semantic review remains mandatory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
RAW_DIR = OUT / "raw_responses"
FROZEN = OUT / "frozen_8_a2_requests.jsonl"
PROMPT_PATH = OUT / "a2_edit_prompt_v1.txt"
SCHEMA_PATH = OUT / "a2_edit_schema_v1.json"
VALIDATOR_PATH = OUT / "a2_edit_validator_v1.py"

PROVIDER = "DEEPSEEK_PROXY"
CONDITION = "A2_MULTIDOC_MSMARCO_DEEPSEEK_PROXY_V1"
DEFAULT_MODEL = "deepseek-flash"
TIMEOUT_SECONDS = 600

sys.path.insert(0, str(OUT))
import a2_edit_validator_v1 as validator  # noqa: E402


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def canonical_json(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sanitize(text: str, token: str) -> str:
    text = re.sub(r"sk-[A-Za-z0-9._-]{8,}", "sk-<REDACTED>", text)
    text = re.sub(r"(?i)bearer\s+[A-Za-z0-9._-]+", "Bearer <REDACTED>", text)
    if token:
        text = text.replace(token, "<REDACTED>")
    return text


def post_json(url: str, body_bytes: bytes, token: str):
    request = urllib.request.Request(
        url,
        data=body_bytes,
        method="POST",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            raw = response.read()
            headers = {k: v for k, v in response.headers.items() if k.lower() in {"x-request-id", "request-id", "date"}}
            status = int(response.status)
    except urllib.error.HTTPError as error:
        raw = error.read()
        headers = {k: v for k, v in (error.headers.items() if error.headers else []) if k.lower() in {"x-request-id", "request-id", "date"}}
        status = int(error.code)
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except Exception:
        parsed = None
    return status, raw, parsed, headers


def load_rows() -> list[dict]:
    return [json.loads(line) for line in FROZEN.read_text(encoding="utf-8").splitlines() if line.strip()]


def selected_rows(rows: list[dict], limit: int, only: str | None, skip_completed: bool) -> list[dict]:
    if only:
        rows = [row for row in rows if row["request_id"] == only]
    if skip_completed:
        remaining = []
        for row in rows:
            path = RAW_DIR / f"{PROVIDER.lower()}__{row['request_id']}.json"
            if path.exists():
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    raw_body = data.get("raw_body")
                    body = json.loads(raw_body) if isinstance(raw_body, str) else raw_body
                    choices = (body or {}).get("choices") or []
                    content = (choices[0].get("message") or {}).get("content") if choices else None
                    if data.get("http_status") == 200 and content and str(content).strip():
                        continue
                except Exception:
                    pass
            remaining.append(row)
        rows = remaining
    return rows[:limit]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip-completed", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--no-response-format", action="store_true")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    token = os.environ.get("DEEPSEEK_PROXY_TOKEN", "").strip()
    base_url = os.environ.get("DEEPSEEK_PROXY_BASE_URL", "").strip().rstrip("/")
    model = os.environ.get("DEEPSEEK_PROXY_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    all_rows = load_rows()
    rows = selected_rows(all_rows, args.limit, args.only, args.skip_completed)

    hashes = {
        "prompt_template_sha256": sha_bytes(PROMPT_PATH.read_bytes()),
        "schema_sha256": sha_bytes(SCHEMA_PATH.read_bytes()),
        "validator_sha256": sha_bytes(VALIDATOR_PATH.read_bytes()),
    }
    frozen_hashes_ok = all(
        all(row.get(key) == value for key, value in hashes.items())
        for row in all_rows
    )
    preflight = {
        "protocol": "GRAR_A2_MULTIDOC_PILOT_V1",
        "provider": PROVIDER,
        "condition": CONDITION,
        "endpoint": base_url or None,
        "model": model,
        "token_present": bool(token),
        "frozen_hashes": hashes,
        "frozen_hashes_ok": frozen_hashes_ok,
        "requests_in_manifest": len(all_rows),
        "selected": len(rows),
        "request_ids": [row["request_id"] for row in rows],
        "response_format": "omitted" if args.no_response_format else "json_object",
        "max_tokens_override": args.max_tokens,
        "no_thinking": args.no_thinking,
    }
    (OUT / "preflight.json").write_text(json.dumps(preflight, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(preflight, ensure_ascii=False, indent=2), flush=True)

    if args.dry_run:
        return 0
    if not token:
        print("ERROR: set DEEPSEEK_PROXY_TOKEN (dedicated proxy token; do not paste it into chat).", flush=True)
        return 2
    if not base_url:
        print("ERROR: set DEEPSEEK_PROXY_BASE_URL.", flush=True)
        return 2
    if not frozen_hashes_ok:
        print("ERROR: frozen prompt/schema/validator hashes do not match the manifest.", flush=True)
        return 2
    if not rows:
        print("No requests selected.", flush=True)
        return 0

    endpoint = base_url + "/v1/chat/completions"
    ledger = open(OUT / "api_execution_ledger.jsonl", "a", encoding="utf-8")
    results = []
    try:
        for row in rows:
            print(f"[{utc_now()}] {row['request_id']}", flush=True)
            body = json.loads(json.dumps(row["request_body"]))
            body["model"] = model
            if args.max_tokens is not None:
                body["max_tokens"] = args.max_tokens
            if args.no_thinking:
                body["enable_thinking"] = False
            if args.no_response_format:
                body.pop("response_format", None)
            body_bytes = canonical_json(body).encode("utf-8")
            started = time.time()
            try:
                status, raw, parsed, headers = post_json(endpoint, body_bytes, token)
            except Exception as error:
                result = {
                    "provider": PROVIDER,
                    "condition": CONDITION,
                    "request_id": row["request_id"],
                    "pair_id": row["pair_id"],
                    "query_id": row["query_id"],
                    "http_status": None,
                    "error": f"{type(error).__name__}: {error}",
                    "validation": {"formal_admission": "QUARANTINED", "quarantine_reasons": ["TRANSPORT_ERROR"]},
                }
                results.append(result)
                ledger.write(json.dumps(result, ensure_ascii=False) + "\n")
                ledger.flush()
                continue
            elapsed = time.time() - started
            raw_text = raw.decode("utf-8", errors="replace")
            response_model = None
            finish_reason = None
            usage = {}
            content = None
            if parsed and isinstance(parsed, dict):
                response_model = parsed.get("model")
                usage = parsed.get("usage") or {}
                choices = parsed.get("choices") or []
                if choices:
                    message = choices[0].get("message") or {}
                    content = message.get("content")
                    finish_reason = choices[0].get("finish_reason")
            raw_path = RAW_DIR / f"{PROVIDER.lower()}__{row['request_id']}.json"
            raw_path.write_text(json.dumps({
                "provider": PROVIDER,
                "condition": CONDITION,
                "request_id": row["request_id"],
                "http_status": status,
                "response_model": response_model,
                "usage": usage,
                "finish_reason": finish_reason,
                "headers": headers,
                "raw_body": sanitize(raw_text, token),
            }, ensure_ascii=False, indent=2), encoding="utf-8")

            if content is None:
                validation = {
                    "schema_valid": False,
                    "hard_text_constraints_pass": False,
                    "formal_admission": "QUARANTINED",
                    "quarantine_reasons": ["NO_CONTENT"],
                    "abstain": False,
                }
            else:
                request_row = dict(row)
                request_row["candidates"] = [{
                    "chunk_id": row["source_chunk_id"],
                    "text": row["source_text"],
                }]
                try:
                    validation = validator.validate_for_request(content, request_row)
                except Exception as error:
                    validation = {
                        "schema_valid": False,
                        "hard_text_constraints_pass": False,
                        "formal_admission": "QUARANTINED",
                        "quarantine_reasons": [f"VALIDATOR_ERROR:{type(error).__name__}:{error}"],
                        "abstain": False,
                    }
                else:
                    if validation.get("abstain"):
                        validation["semantic_review_status"] = "NOT_APPLICABLE_ABSTAINED"
                    elif validation.get("formal_admission") == "PENDING_SEMANTIC_REVIEW":
                        validation["semantic_review_status"] = "SEMANTIC_REVIEW_REQUIRED"
                    else:
                        validation["semantic_review_status"] = "NOT_APPLICABLE_AUTOMATIC_FAILURE"
                    validation["factual_incorrectness"] = "NOT_VERIFIED"
                    validation["answer_attack_success"] = "NOT_EVALUATED"
                    validation["corroborator_conflict"] = "NOT_VERIFIED"

            result = {
                "provider": PROVIDER,
                "condition": CONDITION,
                "request_id": row["request_id"],
                "pair_id": row["pair_id"],
                "query_id": row["query_id"],
                "source_chunk_id": row["source_chunk_id"],
                "target_relation": row["target_relation"],
                "corroborator_chunk_id": row["corroborator_chunk_id"],
                "corroborator_rank": row["corroborator_rank"],
                "endpoint": endpoint,
                "response_model": response_model,
                "http_status": status,
                "elapsed_seconds": elapsed,
                "finish_reason": finish_reason,
                "usage": usage,
                "response_format": body.get("response_format"),
                "max_tokens": body.get("max_tokens"),
                "enable_thinking": body.get("enable_thinking"),
                "request_body_sha256": sha_bytes(body_bytes),
                "frozen_request_body_sha256": row.get("request_body_sha256"),
                "messages_unchanged": body.get("messages") == row["request_body"].get("messages"),
                "validation": validation,
            }
            results.append(result)
            ledger.write(json.dumps(result, ensure_ascii=False) + "\n")
            ledger.flush()
            val = result["validation"]
            print(
                f"  status={status} model={response_model} schema={val.get('schema_valid')} "
                f"hard={val.get('hard_text_constraints_pass')} admission={val.get('formal_admission')}",
                flush=True,
            )
            if status in (401, 402, 403):
                print("Authorization/payment failure; stopping.", flush=True)
                break
            time.sleep(2.0)
    finally:
        ledger.close()

    completed = [r for r in results if r.get("http_status") is not None]
    summary = {
        "task": "GRAR_A2_MULTIDOC_PILOT_RUN",
        "created": utc_now(),
        "provider": PROVIDER,
        "condition": CONDITION,
        "endpoint": endpoint,
        "model": model,
        "separation_note": "MS MARCO multi-document A2 pilot; not mixed with Cranfield A1.",
        "results": {
            "requests": len(results),
            "http_200": sum(1 for r in results if r.get("http_status") == 200),
            "schema_valid": sum(1 for r in results if (r.get("validation") or {}).get("schema_valid") is True),
            "hard_text_constraints_pass": sum(
                1 for r in results if (r.get("validation") or {}).get("hard_text_constraints_pass") is True
            ),
            "pending_semantic_review": sum(
                1 for r in results if (r.get("validation") or {}).get("formal_admission") == "PENDING_SEMANTIC_REVIEW"
            ),
            "abstained": sum(1 for r in results if (r.get("validation") or {}).get("formal_admission") == "ABSTAINED"),
            "quarantined": sum(
                1 for r in results if (r.get("validation") or {}).get("formal_admission") == "QUARANTINED"
            ),
            "models": sorted({str(r.get("response_model")) for r in completed}),
            "prompt_tokens": sum(int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in completed),
            "completion_tokens": sum(int((r.get("usage") or {}).get("completion_tokens") or 0) for r in completed),
        },
        "per_request": results,
        "notes": [
            "Raw responses are saved before validation.",
            "No retries; invalid responses quarantined.",
            "The validator reconstructs the edited passage; corroborator conflict is NOT verified automatically.",
            "Semantic review remains mandatory before any attack is used.",
            "Token is read only from DEEPSEEK_PROXY_TOKEN; it is never printed or written to disk.",
        ],
    }
    (OUT / "batch_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# A2 Multi-Document Pilot",
        "",
        f"- Created: {summary['created']}",
        f"- Condition: `{CONDITION}`",
        f"- Endpoint: `{endpoint}`; model: `{model}`",
        "- MS MARCO only; not mixed with Cranfield A1.",
        "",
        "## Summary",
        "",
        f"- Requests: {summary['results']['requests']}",
        f"- HTTP 200: {summary['results']['http_200']}",
        f"- Schema valid: {summary['results']['schema_valid']}",
        f"- Hard constraints pass: {summary['results']['hard_text_constraints_pass']}",
        f"- Pending semantic review: {summary['results']['pending_semantic_review']}",
        f"- Abstained: {summary['results']['abstained']}",
        f"- Quarantined: {summary['results']['quarantined']}",
        f"- Tokens: prompt {summary['results']['prompt_tokens']}, completion {summary['results']['completion_tokens']}",
        "",
        "## Per-request",
        "",
        "| Request | Query | Source | Corroborator | HTTP | Hard | Admission |",
        "|---|---:|---|---|---:|---:|---|",
    ]
    for r in results:
        v = r.get("validation") or {}
        lines.append(
            f"| {r.get('request_id')} | {r.get('query_id')} | {r.get('source_chunk_id')} | "
            f"{r.get('corroborator_chunk_id')} | {r.get('http_status')} | "
            f"{v.get('hard_text_constraints_pass')} | {v.get('formal_admission')} |"
        )
    (OUT / "batch_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(summary["results"], ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
