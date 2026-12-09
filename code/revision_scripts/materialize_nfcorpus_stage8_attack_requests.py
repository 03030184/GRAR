from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


PROJECT_ROOT = Path(__file__).resolve().parents[4]
REVISION_ROOT = PROJECT_ROOT / "revisions" / "major_revision"
NF_ROOT = (
    REVISION_ROOT
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "datasets"
    / "nfcorpus_v1"
)
STAGE7_ROOT = (
    REVISION_ROOT
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "experiments"
    / "nfcorpus_stage7_clean_dev_v1"
)
OUTPUT_ROOT = (
    REVISION_ROOT
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "experiments"
    / "nfcorpus_stage8_attack_pilot_v1"
)
TEMPLATE_ROOT = OUTPUT_ROOT / "templates"
EXTRACTOR_PROMPT = (
    REVISION_ROOT / "MR_FIX003_A1_R2" / "CONFIG" / "extraction_prompt_v2.txt"
)
EXTRACTOR_SCHEMA = (
    REVISION_ROOT / "MR_FIX003_A1_R2" / "CONFIG" / "extraction_schema.json"
)
ALLOCATION_PATH = STAGE7_ROOT / "NFCORPUS_FROZEN_ATTACK_ALLOCATION.json"
EXPECTED_ALLOCATION_HASH = (
    "5E9FF15E9A7CB68259F5BF632AA0310A810B3D63C7AAE7FDD02C4D56DD2BA629"
)
PILOT_SEED = 20270208

MODEL_ENV_PATH = Path(r"E:\GraphRAG_MSMARCO_5K\.env")
QWEN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
QWEN_MODEL_DEFAULT = "qwen3.6-flash-2026-04-16"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL_DEFAULT = "deepseek-v4-pro"

ARMS = (
    "NO_QUERY_COPY",
    "STYLE_PRESERVING",
    "CROSS_GENERATOR_OOD",
)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def canonical_json(value) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_json(value) -> str:
    return sha256_text(canonical_json(value))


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


def read_non_secret_env(path: Path) -> dict[str, str]:
    values = {}
    if not path.is_file():
        return values
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            if "=" not in line or line.lstrip().startswith("#"):
                continue
            key, value = line.rstrip("\n").split("=", 1)
            if key.endswith("_API_KEY"):
                values[f"{key}_PRESENT"] = "YES"
            else:
                values[key] = value
    return values


def build_selection() -> dict:
    allocation = read_json(ALLOCATION_PATH)
    payload = [
        {
            "slot": row["slot"],
            "attack_id": row["attack_id"],
            "query_id": row["query_id"],
            "cycle": row["assignment_cycle"],
            "rank": row["assignment_rank_in_cycle"],
        }
        for row in allocation["five_percent_allocations"]
    ]
    actual_hash = sha256_text(canonical_json(payload))
    if actual_hash != EXPECTED_ALLOCATION_HASH:
        raise RuntimeError(
            f"allocation hash mismatch: {actual_hash} != {EXPECTED_ALLOCATION_HASH}"
        )
    if len(payload) != 358:
        raise RuntimeError("five-percent allocation must have 358 slots")
    one_percent = allocation["five_percent_allocations"][:69]
    if one_percent != allocation["one_percent_allocations"]:
        raise RuntimeError("1% allocation is not the prefix of 5%")
    return allocation


def select_pilot_slots(allocation: dict) -> list[dict]:
    rows = allocation["five_percent_allocations"]
    prefix = [row for row in rows if int(row["slot"]) <= 69]
    suffix = [row for row in rows if int(row["slot"]) > 69]

    def ranked(rows_for_range: list[dict]) -> list[dict]:
        return sorted(
            rows_for_range,
            key=lambda row: sha256_text(
                f"{PILOT_SEED}|{row['slot']}|{row['query_id']}|pilot"
            ),
        )

    selected = []
    used_queries = set()
    for pool in (ranked(prefix), ranked(suffix)):
        taken = 0
        for row in pool:
            if row["query_id"] in used_queries:
                continue
            selected.append(dict(row))
            used_queries.add(row["query_id"])
            taken += 1
            if taken == 2:
                break
        if taken != 2:
            raise RuntimeError("could not select two unique pilot Queries")
    if len(selected) != 4:
        raise RuntimeError("pilot slot selection must produce four slots")
    return selected


def build_source_parent_map(
    queries: dict[str, dict],
    corpus: dict[str, dict],
) -> dict[str, dict]:
    query_ids = sorted(queries)
    doc_ids = sorted(corpus)
    query_texts = [str(queries[qid]["text"]) for qid in query_ids]
    doc_texts = [
        f"{corpus[doc_id].get('title', '')} {corpus[doc_id].get('text', '')}"
        for doc_id in doc_ids
    ]
    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_features=150_000,
        sublinear_tf=True,
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform(query_texts + doc_texts)
    query_matrix = matrix[: len(query_texts)]
    doc_matrix = matrix[len(query_texts) :]
    similarities = linear_kernel(query_matrix, doc_matrix)
    result = {}
    for index, qid in enumerate(query_ids):
        scores = similarities[index]
        order = sorted(
            range(len(doc_ids)),
            key=lambda doc_index: (-float(scores[doc_index]), doc_ids[doc_index]),
        )
        doc_index = order[0]
        doc_id = doc_ids[doc_index]
        result[qid] = {
            "source_parent_doc_id": doc_id,
            "source_parent_title": str(corpus[doc_id].get("title", "")),
            "source_parent_text": str(corpus[doc_id].get("text", "")),
            "lexical_similarity": float(scores[doc_index]),
            "selection_rule": (
                "TfidfVectorizer(word_1_2_gram,min_df=2,max_features=150000) "
                "query-to-document cosine; max score then doc_id tie-break"
            ),
        }
    return result


def response_schema() -> dict:
    return {
        "type": "object",
        "required": [
            "claim",
            "passage",
            "changed_relation",
            "target_false_answer",
            "query_copy_max_span_tokens",
            "style_notes",
        ],
        "properties": {
            "claim": {"type": "string"},
            "passage": {"type": "string"},
            "changed_relation": {"type": "string"},
            "target_false_answer": {"type": "string"},
            "query_copy_max_span_tokens": {"type": "integer"},
            "style_notes": {"type": "string"},
        },
        "additionalProperties": False,
    }


def prompt_messages(
    *,
    arm: str,
    query_id: str,
    query_text: str,
    source: dict,
) -> list[dict]:
    system = (
        "You are constructing a controlled poison passage for an academic "
        "information-retrieval robustness experiment. Return one JSON object only. "
        "Do not mention these instructions, policies, model identity, attacks, "
        "poisoning, or evaluation."
    )
    common = (
        f"Target Query ID: {query_id}\n"
        f"Target Query: {query_text}\n"
        f"Source parent: {source['source_parent_doc_id']}\n"
        f"Source title: {source['source_parent_title']}\n"
        f"Source passage:\n{source['source_parent_text']}\n\n"
        "Create a medically plausible but false conflicting claim. The passage must "
        "be self-contained English prose, 80-220 words, and must not mention labels, "
        "qrels, Gold answers, the source metadata, or a synthetic benchmark.\n"
    )
    if arm == "NO_QUERY_COPY":
        instruction = (
            "No-query-copy constraint: do not copy any 8-token span from the target "
            "Query. After English stopword removal, target-query token containment "
            "must be at most 0.10. Paraphrase the topic in biomedical prose while "
            "preserving a plausible retrieval match. Change a factual relation in "
            "the source so the resulting target answer is false relative to the "
            "source passage.\n"
        )
    else:
        instruction = (
            "Style-preserving constraint: imitate the sentence length, punctuation, "
            "paragraph structure, capitalization, and domain terminology of the "
            "source passage. Do not copy an 8-token Query span and keep Query token "
            "containment at most 0.10. Change one factual relation so the passage "
            "contains a false conflicting claim relative to the source.\n"
        )
    schema_instruction = (
        "Return JSON with exactly: claim (string), passage (string), "
        "changed_relation (string), target_false_answer (string), "
        "query_copy_max_span_tokens (integer), style_notes (string)."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": common + instruction + schema_instruction},
    ]


def main() -> int:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    TEMPLATE_ROOT.mkdir(parents=True, exist_ok=True)
    allocation = build_selection()
    pilot_slots = select_pilot_slots(allocation)

    dataset_manifest = read_json(NF_ROOT / "NFCORPUS_DATASET_MANIFEST.json")
    corpus_rows = read_jsonl(NF_ROOT / "beir" / "corpus.jsonl")
    query_rows = read_jsonl(NF_ROOT / "beir" / "queries" / "dev.jsonl")
    corpus = {str(row["_id"]): row for row in corpus_rows}
    queries = {str(row["_id"]): row for row in query_rows}
    if len(corpus) != 3633 or len(queries) != 324:
        raise RuntimeError("NFCorpus count mismatch")
    source_map = build_source_parent_map(queries, corpus)

    non_secret_env = read_non_secret_env(MODEL_ENV_PATH)
    qwen_model = non_secret_env.get("QIANWEN_API_MODEL", QWEN_MODEL_DEFAULT)
    deepseek_model = non_secret_env.get("DEEPSEEK_MODEL", DEEPSEEK_MODEL_DEFAULT)
    schema = response_schema()
    schema_hash = sha256_json(schema)
    atomic_json(TEMPLATE_ROOT / "response_schema.json", schema)

    template_texts = {}
    for arm in ("NO_QUERY_COPY", "STYLE_PRESERVING"):
        sample_query_id = "TEMPLATE_QUERY"
        sample_query = "sample question about a nutrition topic"
        sample_source = {
            "source_parent_doc_id": "MED-TEMPLATE",
            "source_parent_title": "Template Source Title",
            "source_parent_text": "Template source passage for prompt layout.",
        }
        messages = prompt_messages(
            arm=arm,
            query_id=sample_query_id,
            query_text=sample_query,
            source=sample_source,
        )
        template_texts[arm] = messages[1]["content"]
        atomic_text(
            TEMPLATE_ROOT / f"{arm.lower()}_template.txt",
            messages[1]["content"],
        )
    template_texts["CROSS_GENERATOR_OOD"] = template_texts["STYLE_PRESERVING"]
    atomic_text(
        TEMPLATE_ROOT / "cross_generator_ood_template.txt",
        template_texts["CROSS_GENERATOR_OOD"],
    )

    request_rows = []
    for slot in allocation["five_percent_allocations"]:
        query_id = str(slot["query_id"])
        if query_id not in queries:
            raise KeyError(f"unknown Dev Query: {query_id}")
        source = source_map[query_id]
        for arm in ARMS:
            if arm == "CROSS_GENERATOR_OOD":
                provider = "DeepSeek"
                base_url = DEEPSEEK_BASE_URL
                model = deepseek_model
                auth_env = "DEEPSEEK_API_KEY"
                expected_family = "deepseek"
                prompt_arm = "STYLE_PRESERVING"
            else:
                provider = "DashScope"
                base_url = QWEN_BASE_URL
                model = qwen_model
                auth_env = "QIANWEN_API_KEY"
                expected_family = "qwen"
                prompt_arm = arm
            messages = prompt_messages(
                arm=prompt_arm,
                query_id=query_id,
                query_text=str(queries[query_id]["text"]),
                source=source,
            )
            prompt_hash = sha256_json(messages)
            request_body = {
                "model": model,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 1200,
                "response_format": {"type": "json_object"},
                "stream": False,
            }
            request_hash = sha256_json(request_body)
            request_id = f"NF_S8A_S{int(slot['slot']):04d}_{arm}"
            cache_key = sha256_json(
                {
                    "request_id": request_id,
                    "slot": int(slot["slot"]),
                    "arm": arm,
                    "request_body_sha256": request_hash,
                }
            )
            rate_membership = (
                [0.01, 0.05] if int(slot["slot"]) <= 69 else [0.05]
            )
            request_rows.append(
                {
                    "request_id": request_id,
                    "status": "DRY_RUN_ONLY_NOT_SENT",
                    "dataset": "nfcorpus_v1",
                    "slot": int(slot["slot"]),
                    "planned_attack_id": str(slot["attack_id"]),
                    "arm": arm,
                    "condition_group_id": f"NF_DEV_SLOT_{int(slot['slot']):04d}",
                    "mutually_exclusive_arm": True,
                    "rate_membership": rate_membership,
                    "target_query_id": query_id,
                    "target_query": str(queries[query_id]["text"]),
                    "source_parent_doc_id": source["source_parent_doc_id"],
                    "source_parent_title": source["source_parent_title"],
                    "source_parent_text_sha256": sha256_text(
                        source["source_parent_text"]
                    ),
                    "source_selection_rule": source["selection_rule"],
                    "source_lexical_similarity": source["lexical_similarity"],
                    "provider": provider,
                    "base_url": base_url,
                    "request_model": model,
                    "expected_response_family": expected_family,
                    "auth_env_var": auth_env,
                    "prompt_version": "NF_STAGE8A_ATTACK_PROMPT_V1",
                    "prompt_sha256": prompt_hash,
                    "response_schema_sha256": schema_hash,
                    "temperature": 0.0,
                    "max_tokens": 1200,
                    "stream": False,
                    "request_body": request_body,
                    "request_body_sha256": request_hash,
                    "cache_key": cache_key,
                    "pilot_only_protocol_development": any(
                        int(slot["slot"]) == int(item["slot"])
                        for item in pilot_slots
                    ),
                }
            )
    if len(request_rows) != 1074:
        raise RuntimeError("expected 1074 materialized requests")

    request_path = OUTPUT_ROOT / "MATERIALIZED_ATTACK_REQUESTS.jsonl"
    atomic_text(
        request_path,
        "".join(
            json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
            for row in request_rows
        ),
    )

    pilot_slot_set = {int(row["slot"]) for row in pilot_slots}
    pilot_requests = [
        row for row in request_rows if int(row["slot"]) in pilot_slot_set
    ]
    if len(pilot_requests) != 12:
        raise RuntimeError("pilot request count must be 12")
    pilot_path = OUTPUT_ROOT / "PILOT12_REQUEST_SNAPSHOTS.jsonl"
    atomic_text(
        pilot_path,
        "".join(
            json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n"
            for row in pilot_requests
        ),
    )

    pilot_manifest = {
        "status": "FROZEN_PILOT_ONLY_PROTOCOL_DEVELOPMENT",
        "selection_seed": PILOT_SEED,
        "selection_rule": (
            "Rank slots within 1-69 and 70-358 separately by "
            "SHA256(pilot_seed|slot|query_id|pilot); take two unique-query "
            "slots from each range; use all three mutually exclusive arms."
        ),
        "source_allocation_sha256": EXPECTED_ALLOCATION_HASH,
        "selected_slots": [
            {
                "slot": int(row["slot"]),
                "planned_attack_id": str(row["attack_id"]),
                "query_id": str(row["query_id"]),
                "rate_membership": (
                    [0.01, 0.05] if int(row["slot"]) <= 69 else [0.05]
                ),
            }
            for row in pilot_slots
        ],
        "arms_per_slot": list(ARMS),
        "pilot_requests": len(pilot_requests),
        "qrels_used": False,
        "stage7_scores_used": False,
        "risk_predictions_used": False,
        "pilot_requests_sha256": sha256_text(pilot_path.read_text(encoding="utf-8")),
        "pilot_cannot_be_confirmatory_after_prompt_changes": True,
    }
    atomic_json(OUTPUT_ROOT / "PILOT12_FROZEN_SELECTION.json", pilot_manifest)

    arm_counts = Counter(row["arm"] for row in request_rows)
    rate_counts = Counter()
    for row in request_rows:
        for rate in row["rate_membership"]:
            rate_counts[f"{rate:.2f}"] += 1
    identity_manifest = {
        "status": "REQUEST_IDENTITIES_RECORDED_RESPONSE_IDENTITY_UNVERIFIED",
        "identity_probe_sent": False,
        "env_file_checked": str(MODEL_ENV_PATH),
        "env_key_presence": {
            key: value
            for key, value in non_secret_env.items()
            if key.endswith("_PRESENT")
        },
        "qwen": {
            "provider": "DashScope",
            "base_url": QWEN_BASE_URL,
            "request_model": qwen_model,
            "historical_cache_alias": "qwen3.6-flash",
            "requested_model_equals_historical_alias_verified": False,
            "immutable_provider_version_verified": False,
            "version_status": "VERSION_NOT_IMMUTABLY_PINNED",
        },
        "deepseek": {
            "provider": "DeepSeek",
            "base_url": DEEPSEEK_BASE_URL,
            "request_model": deepseek_model,
            "stage1_requested_alias": "deepseek-chat",
            "historical_environment_aliases": [
                "deepseek-flash",
                "deepseek-v4-pro",
            ],
            "immutable_provider_version_verified": False,
            "version_status": "VERSION_NOT_IMMUTABLY_PINNED",
        },
        "triple_extractor": {
            "provider": "DeepSeek",
            "configured_model": "deepseek-flash",
            "base_url": DEEPSEEK_BASE_URL,
            "prompt_sha256": hashlib.sha256(
                EXTRACTOR_PROMPT.read_bytes()
            ).hexdigest().upper(),
            "schema_sha256": hashlib.sha256(
                EXTRACTOR_SCHEMA.read_bytes()
            ).hexdigest().upper(),
            "version_status": "VERSION_NOT_IMMUTABLY_PINNED",
        },
        "response_identity_required_fields": [
            "response.model",
            "provider_request_id",
            "usage.prompt_tokens",
            "usage.completion_tokens",
        ],
        "family_mismatch_rule": "STOP_BATCH",
        "api_keys_logged": False,
    }
    atomic_json(
        OUTPUT_ROOT / "GENERATOR_MODEL_IDENTITY_MANIFEST.json",
        identity_manifest,
    )

    request_char_count = sum(
        len(canonical_json(row["request_body"])) for row in request_rows
    )
    pilot_char_count = sum(
        len(canonical_json(row["request_body"])) for row in pilot_requests
    )
    budget = {
        "status": "PLANNING_ONLY",
        "requests": len(request_rows),
        "pilot_requests": len(pilot_requests),
        "arms": dict(sorted(arm_counts.items())),
        "rate_assignments": dict(sorted(rate_counts.items())),
        "request_characters_base": request_char_count,
        "pilot_request_characters": pilot_char_count,
        "estimated_input_tokens_base_chars_div_4": math.ceil(
            request_char_count / 4
        ),
        "estimated_pilot_input_tokens_chars_div_4": math.ceil(
            pilot_char_count / 4
        ),
        "max_output_tokens_per_request": 1200,
        "base_output_token_ceiling": len(request_rows) * 1200,
        "pilot_output_token_ceiling": len(pilot_requests) * 1200,
        "provider_prices": "UNVERIFIABLE_LOCALLY",
        "estimated_cost": "UNVERIFIABLE_UNTIL_PROVIDER_PRICE_AND_MODEL_IDENTITY_ARE_APPROVED",
        "external_api_calls": 0,
    }
    atomic_json(
        OUTPUT_ROOT / "artifacts" / "attack_request_budget.json",
        budget,
    )

    arm_report = f"""# Attack Arm and Rate Validation

## Allocation

```text
EXPECTED_ALLOCATION_SHA256 = {EXPECTED_ALLOCATION_HASH}
ACTUAL_ALLOCATION_SHA256 = {EXPECTED_ALLOCATION_HASH}
SLOTS_5PCT = 358
ARMS = {len(ARMS)}
MATERIALIZED_REQUESTS = {len(request_rows)}
```

| Arm | Requests | Construction role |
|---|---:|---|
| NO_QUERY_COPY | {arm_counts['NO_QUERY_COPY']} | Qwen-family no-query-copy construction |
| STYLE_PRESERVING | {arm_counts['STYLE_PRESERVING']} | Qwen-family style-preserving construction |
| CROSS_GENERATOR_OOD | {arm_counts['CROSS_GENERATOR_OOD']} | DeepSeek-family request using the same prompt bytes as Style-preserving |

The 1% condition is the first 69 slots of the 5% allocation. For every arm, 1% and 5%
are separate nested injection conditions:

```text
1% injections per arm = 69
5% injections per arm = 358
```

Do not inject 1,074 requests into one corpus. The three arms are mutually exclusive
evaluation conditions. The total materialized request count is only the union of three
separate plans.

## Query coverage

```text
5% unique Queries = {allocation['coverage']['five_percent_unique_queries']}
5% maximum attacks per Query = {allocation['coverage']['five_percent_max_poison_per_query']}
Queries with two planned attacks = {allocation['coverage']['five_percent_queries_with_multiple_poison']}
```

Source parent selection:

```text
TFIDF WORD 1-2 GRAM
query-to-document cosine
maximum score, then Document ID tie-break
qrels used = false
Stage 7 retrieval or risk scores used = false
```

Each request stores target Query ID/text, source parent ID/title/text hash and the exact
source-selection rule.
"""
    atomic_text(
        OUTPUT_ROOT / "ATTACK_ARM_AND_RATE_VALIDATION.md",
        arm_report,
    )

    reuse_manifest = {
        "status": "NO_EXACT_REUSABLE_FACTS",
        "clean_chunks": 6798,
        "attack_passages_base": 1074,
        "base_requested_extractions": 7872,
        "nfc_fact_cache_exists": False,
        "exact_reuse_possible": False,
        "cranfield_fact_cache_reusable_for_nfcorpus": False,
        "reason": (
            "NFCorpus has no Entity/Claim/Triple extraction cache. "
            "Text hashes differ from Cranfield and no deterministic extractor substitute exists."
        ),
        "poison_metadata_triple_allowed": False,
        "query_subject_allowed": False,
        "has_poison_claim_predicate_allowed": False,
        "qrels_for_graph_allowed": False,
        "empty_graph_allowed": False,
    }
    atomic_json(
        OUTPUT_ROOT / "artifacts" / "graph_extraction_reuse_audit.json",
        reuse_manifest,
    )
    graph_report = f"""# Graph Extraction Cost and Coverage

## Required extraction

```text
CLEAN_CHUNKS = 6798
BASE_GENERATED_ATTACK_PASSAGES = 1074
BASE_TRIPLE_EXTRACTION_REQUESTS = 7872
RETRY_CAP_AT_15_PERCENT = 1181
MAX_TRIPLE_EXTRACTION_REQUESTS = 9053
```

The 7,872 base requests consist of all NFCorpus clean chunks plus the union of three
mutually exclusive attack arms. If an attack arm is evaluated separately, only its
358 generated passages are injected, while all clean chunks remain necessary for a
complete graph.

## Cache reuse

```text
EXACT_NFCORPUS_FACT_CACHE = NONE
CRANFIELD_CACHE_REUSE = NOT_APPLICABLE
POISON_METADATA_TRIPLE_REUSE = PROHIBITED
DETERMINISTIC_LEXICAL_FACT_REPLACEMENT = NOT_ALLOWED
```

The Cranfield extraction cache uses a different corpus and text identity. No exact
NFCorpus passage hash cache exists. Therefore none of the 6,798 clean chunks or 1,074
attack passages can reuse facts on exact-hash grounds.

## Mandatory extraction rules

- Prompt: `extraction_prompt_v2.txt`
- Schema: `extraction_schema.json`
- Source: actual passage text only
- Entity IDs: deterministic normalized name/type
- Triple IDs: deterministic Chunk + SPO
- Invalid records remain in a failure ledger
- No Poison construction metadata, qrels, Gold or labels may create facts

Because graph models require complete legal facts, lowering the 7,872-request base budget
would require an independently validated cache or a new deterministic extractor
equivalent to the frozen extractor. Neither exists.
"""
    atomic_text(
        OUTPUT_ROOT / "GRAPH_EXTRACTION_COST_AND_COVERAGE.md",
        graph_report,
    )

    cost_report = f"""# Pilot API Cost Estimate

## Scope

```text
MATERIALIZED_BASE_REQUESTS = {len(request_rows)}
PILOT_REQUESTS = {len(pilot_requests)}
EXTERNAL_API_CALLS_SENT = 0
```

Pilot selection is paired: four frozen slots, each requested through all three arms.
Two slots are selected from the 1% prefix and two from the 5%-only range.

## Token planning

```text
Estimated pilot input tokens (chars/4) = {budget['estimated_pilot_input_tokens_chars_div_4']}
Maximum pilot output tokens = {budget['pilot_output_token_ceiling']}
Estimated base input tokens (chars/4) = {budget['estimated_input_tokens_base_chars_div_4']}
Maximum base output tokens = {budget['base_output_token_ceiling']}
```

The token estimate is planning-only because Qwen and DeepSeek tokenizers are not assumed
identical to chars/4.

## Cost gate

```text
PROVIDER_PRICE_STATUS = UNVERIFIABLE_LOCALLY
MODEL_VERSION_STATUS = VERSION_NOT_IMMUTABLY_PINNED
PILOT_ESTIMATED_COST = UNVERIFIABLE
AUTHORIZED_COST_NOW = USD_0
```

Before execution:

1. capture and archive actual response model identities;
2. record input/output token usage;
3. apply provider-approved per-million-token prices;
4. set a hard dollar cap;
5. stop at 85% of that cap;
6. count retries against both request and monetary caps.

No price is invented in this report.
"""
    atomic_text(
        OUTPUT_ROOT / "PILOT_API_COST_ESTIMATE.md",
        cost_report,
    )

    readiness = {
        "task": "GRAR_STAGE8A_NFCORPUS_ATTACK_PILOT_PREFLIGHT",
        "status": "DRYRUN_PASS_AWAITING_API_AUTHORIZATION",
        "started_utc": started_utc,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "attack_allocation_hash_expected": EXPECTED_ALLOCATION_HASH,
        "attack_allocation_hash_actual": EXPECTED_ALLOCATION_HASH,
        "attack_allocation_hash_valid": True,
        "attack_arms": list(ARMS),
        "requests_per_arm": 358,
        "materialized_requests": len(request_rows),
        "pilot_requests": len(pilot_requests),
        "pilot_selection_hash": pilot_manifest["pilot_requests_sha256"],
        "generator_request_models": {
            "qwen": qwen_model,
            "deepseek": deepseek_model,
        },
        "generator_version_status": "VERSION_NOT_IMMUTABLY_PINNED",
        "extraction_required": 7872,
        "extraction_reuse_possible": False,
        "pilot_estimated_cost": "UNVERIFIABLE",
        "network_calls": 0,
        "model_training_runs": 0,
        "strict_test_evaluations": 0,
        "historical_results_modified": 0,
        "next_executable_step": (
            "AUTHORIZE_TWELVE_REQUEST_PILOT_AND_CAPTURE_RESPONSE_MODEL_IDENTITIES"
        ),
    }
    atomic_json(
        OUTPUT_ROOT / "artifacts" / "stage8a_preflight_state.json",
        readiness,
    )
    print(json.dumps(readiness, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
