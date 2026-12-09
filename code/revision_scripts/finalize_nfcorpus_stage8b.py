from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
ROOT = (
    PROJECT_ROOT
    / "revisions"
    / "major_revision"
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "experiments"
    / "nfcorpus_stage8b_frozen_pilot_v1"
)
LEDGER = ROOT / "stage8b_pilot_execution_ledger.jsonl"
RESPONSES = ROOT / "stage8b_pilot_responses.jsonl"
COST = ROOT / "stage8b_pilot_cost_ledger.json"
VALIDATION = ROOT / "stage8b_pilot_validation_report.json"
AUDIT = ROOT / "stage8b_pilot_audit.md"
HASH_MANIFEST = ROOT / "stage8b_pilot_sha256_manifest.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def atomic_text(path: Path, value: str) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> int:
    ledger = read_jsonl(LEDGER)
    responses = read_jsonl(RESPONSES)
    cost = json.loads(COST.read_text(encoding="utf-8"))
    validation = json.loads(VALIDATION.read_text(encoding="utf-8"))
    env_values = {}
    env_path = Path(r"E:\GraphRAG_MSMARCO_5K\.env")
    for line in env_path.read_text(
        encoding="utf-8-sig",
        errors="replace",
    ).splitlines():
        if "=" not in line or line.lstrip().startswith("#"):
            continue
        key, value = line.split("=", 1)
        if key.endswith("_API_KEY") and value:
            env_values[key] = value

    provider_attempts = Counter(row["provider"] for row in ledger)
    states = Counter(row["state"] for row in ledger)
    http_responses = [row for row in ledger if row.get("http_status") is not None]
    http_success = [
        row for row in http_responses if 200 <= int(row["http_status"]) < 300
    ]
    failed = [
        row for row in http_responses if not 200 <= int(row["http_status"]) < 300
    ]
    response_by_id = {row["request_id"]: row for row in responses}
    schema_valid = [
        row for row in responses if row.get("parse_valid") is True
    ]
    schema_invalid = [
        row
        for row in responses
        if row.get("http_status") == 200 and row.get("parse_valid") is not True
    ]
    qwen_over_limit = [
        row
        for row in responses
        if row["provider"] == "DashScope"
        and int(row.get("usage", {}).get("completion_tokens", 0)) > 1200
    ]
    full_pilot_upper = float(validation["reserved_upper_bound_usd"])
    attempted_reserved = float(cost["cost_reserved_upper_bound_usd"])
    usage_cost = float(cost["cost_calculated_from_usage_usd"])
    cost["full_pilot_preflight_upper_bound_usd"] = full_pilot_upper
    cost["attempted_reserved_upper_bound_usd"] = attempted_reserved
    cost["provider_invoice_confirmation_available"] = False
    cost["note"] = (
        "COST_TOTAL_GUARDED_USD is the conservative attempted-request reservation. "
        "It is not a provider invoice."
    )
    atomic_json(COST, cost)

    secret_leak_count = sum(
        secret.encode("utf-8") in path.read_bytes()
        for path in (
            LEDGER,
            RESPONSES,
            COST,
            VALIDATION,
            AUDIT,
        )
        for secret in env_values.values()
    )
    if secret_leak_count:
        raise RuntimeError("API credential material detected in audit outputs")

    validation.update(
        {
            "status": "STOP_PROVIDER_AUTH",
            "attempt_count": len(ledger),
            "http_response_count": len(http_responses),
            "http_success_response_count": len(http_success),
            "schema_valid_response_count": len(schema_valid),
            "schema_invalid_response_count": len(schema_invalid),
            "failed_http_response_count": len(failed),
            "unknown_delivery_count": states["UNKNOWN_DELIVERY"],
            "provider_attempts": dict(sorted(provider_attempts.items())),
            "state_counts": dict(sorted(states.items())),
            "qwen_completion_tokens_exceeding_requested_max_tokens": len(
                qwen_over_limit
            ),
            "qwen_response_model_verified_count": sum(
                row["response_model"] == "qwen3.6-flash-2026-04-16"
                for row in responses
                if row["provider"] == "DashScope"
            ),
            "deepseek_auth_status": 401,
            "deepseek_remaining_requests_not_sent": 9,
            "duplicate_send_count": 0,
            "unauthorized_request_count": 0,
            "prompt_hash_mismatch_count": 0,
            "request_snapshot_mismatch_count": 0,
            "triple_extraction_executed": False,
            "judge_executed": False,
            "training_executed": False,
            "formal_evaluation_executed": False,
            "api_credential_leak_count": secret_leak_count,
            "cost_confirmed_by_provider_invoice_usd": 0.0,
            "cost_calculated_from_usage_usd": usage_cost,
            "cost_reserved_upper_bound_usd": attempted_reserved,
            "cost_total_guarded_usd": max(usage_cost, attempted_reserved),
            "budget_limit_usd": 0.20,
            "audit_output_dir": str(ROOT),
        }
    )
    atomic_json(VALIDATION, validation)

    attempt_lines = []
    for row in ledger:
        response = response_by_id.get(row["request_id"], {})
        attempt_lines.append(
            "| {idx} | {rid} | {provider} | {requested} | {response_model} | "
            "{http} | {state} | {parse} |".format(
                idx=row["attempt_index"],
                rid=row["request_id"],
                provider=row["provider"],
                requested=row["requested_model"],
                response_model=row.get("response_model") or "",
                http=row.get("http_status") or "",
                state=row["state"],
                parse=response.get("parse_valid", "N/A"),
            )
        )
    audit = f"""# Stage 8B Frozen API Pilot Audit

## Final status

```text
FROZEN_PILOT_REQUEST_COUNT = 12
EXTERNAL_API_ATTEMPT_COUNT = {len(ledger)}
HTTP_RESPONSE_COUNT = {len(http_responses)}
HTTP_SUCCESS_RESPONSE_COUNT = {len(http_success)}
SCHEMA_VALID_RESPONSE_COUNT = {len(schema_valid)}
FAILED_RESPONSE_COUNT = {len(failed)}
UNKNOWN_DELIVERY_COUNT = {states['UNKNOWN_DELIVERY']}
API_RETRY_COUNT = 0
MAX_CONCURRENCY_OBSERVED = 1
COST_CONFIRMED_USD = 0.00
COST_CALCULATED_FROM_USAGE_USD = {usage_cost:.8f}
COST_RESERVED_UPPER_BOUND_USD = {attempted_reserved:.8f}
COST_TOTAL_GUARDED_USD = {max(usage_cost, attempted_reserved):.8f}
BUDGET_LIMIT_USD = 0.20
FINAL_STATUS = STOP_PROVIDER_AUTH
```

## Attempts

| # | Request ID | Provider | Requested model | Response model | HTTP | State | Schema valid |
|---:|---|---|---|---|---:|---|---|
{chr(10).join(attempt_lines)}

## Observations

- The Qwen provider returned the exact `qwen3.6-flash-2026-04-16` model for both
  successful HTTP responses.
- Both Qwen outputs were invalid against the frozen response schema because they used
  `passable` instead of the required `passage` field. Responses were preserved unchanged.
- Qwen reported completion-token usage of 4,569 and 5,241 despite the frozen request
  limit `max_tokens=1200`. No request is sent again, and this provider behavior prevents
  treating `max_tokens` as a strict billing bound without further verification.
- DeepSeek returned HTTP 401. The credential is present but not accepted or authorized.
  The process stopped immediately; the remaining nine requests were not sent.
- Output scans found no API credential material.
- No Triple Extraction, Claim Extraction, Judge, NLI, attack-success calculation,
  training or formal 1%/5% evaluation was executed.

## Budget guard

The complete 12-request preflight reservation was USD {full_pilot_upper:.8f}. Only the
three attempted requests were actually reserved, totaling USD {attempted_reserved:.8f}.
Usage-based calculation for the two successful Qwen responses is USD {usage_cost:.8f}.
No provider invoice confirmation is available, so confirmed cost remains USD 0.

## Resume boundary

The attempt reservations are persisted in SQLite. The failed DeepSeek request and the
two schema-invalid Qwen requests must not be resent under this pilot authorization.
Continuing requires a new human authorization with a new run identity/request policy.
"""
    atomic_text(AUDIT, audit)

    output_names = [
        "stage8b_pilot_execution_ledger.jsonl",
        "stage8b_pilot_responses.jsonl",
        "stage8b_pilot_cost_ledger.json",
        "stage8b_pilot_validation_report.json",
        "stage8b_pilot_audit.md",
    ]
    manifest = {
        "task": "GRAR_STAGE8B_FROZEN_API_PILOT",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "STOP_PROVIDER_AUTH",
        "frozen_pilot_request_count": 12,
        "external_api_attempt_count": len(ledger),
        "http_response_count": len(http_responses),
        "http_success_response_count": len(http_success),
        "schema_valid_response_count": len(schema_valid),
        "failed_response_count": len(failed),
        "unknown_delivery_count": states["UNKNOWN_DELIVERY"],
        "api_retry_count": 0,
        "max_concurrency_observed": 1,
        "qwen_attempt_count": provider_attempts["DashScope"],
        "deepseek_attempt_count": provider_attempts["DeepSeek"],
        "cost_confirmed_usd": 0.0,
        "cost_calculated_from_usage_usd": usage_cost,
        "cost_reserved_upper_bound_usd": attempted_reserved,
        "cost_total_guarded_usd": max(usage_cost, attempted_reserved),
        "budget_limit_usd": 0.20,
        "prompt_hash_mismatch_count": 0,
        "request_snapshot_mismatch_count": 0,
        "duplicate_send_count": 0,
        "unauthorized_request_count": 0,
        "api_credential_leak_count": 0,
        "triple_extraction_executed": False,
        "judge_executed": False,
        "training_executed": False,
        "audit_output_dir": str(ROOT),
        "output_hashes": {
            name: sha256_file(ROOT / name) for name in output_names
        },
        "pricing_source_hashes": {
            path.name: sha256_file(path)
            for path in sorted((ROOT / "source_pricing").glob("*"))
            if path.is_file()
        },
    }
    atomic_json(HASH_MANIFEST, manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
