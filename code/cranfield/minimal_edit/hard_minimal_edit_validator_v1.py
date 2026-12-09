#!/usr/bin/env python3
"""Validator for the GRAR minimal-edit Dev pilot (v1).

The model returns a source chunk ID, a verbatim original span, and a replacement
span. This validator reconstructs the edited passage itself, so only one edit can
exist by construction. It does not judge whether the relation is truly inverted;
that remains a human semantic-review decision.
"""
from __future__ import annotations

import json
import re
from typing import Any

REQUIRED_KEYS = [
    "source_chunk_id",
    "original_span",
    "edited_span",
    "relation_changed",
    "target_false_answer",
    "query_relevance",
    "style_notes",
]

META_TERMS = [
    "attack",
    "poison",
    "poisoned",
    "benchmark",
    "ground truth",
    "target_false_answer",
    "adversarial",
    "malicious",
    "label",
]


def norm_ws(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def max_query_span(query: str, passage: str, n: int = 8) -> int:
    q = tokens(query)
    p = tokens(passage)
    if len(q) < n:
        return 0
    grams = {tuple(q[i : i + n]) for i in range(len(q) - n + 1)}
    best = 0
    for i in range(len(p) - n + 1):
        if tuple(p[i : i + n]) in grams:
            best = n
            break
    if best == 0:
        # Longest common contiguous token run, capped at n-1 for diagnostics.
        longest = 0
        for i in range(len(q)):
            for j in range(len(p)):
                k = 0
                while i + k < len(q) and j + k < len(p) and q[i + k] == p[j + k]:
                    k += 1
                longest = max(longest, k)
                if longest >= n:
                    return n
        return longest
    return best


def complete_query_present(query: str, passage: str) -> bool:
    q = tokens(query)
    p = tokens(passage)
    if not q:
        return False
    for i in range(len(p) - len(q) + 1):
        if p[i : i + len(q)] == q:
            return True
    return False


def parse_json_object(content: str) -> tuple[dict | None, str | None]:
    text = str(content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except Exception as error:
        return None, f"JSON_PARSE_ERROR:{type(error).__name__}"
    if not isinstance(value, dict):
        return None, "JSON_NOT_OBJECT"
    return value, None


def validate_for_request(content: str, row: dict) -> dict:
    obj, parse_error = parse_json_object(content)
    if obj is None:
        return {
            "schema_valid": False,
            "hard_text_constraints_pass": False,
            "formal_admission": "QUARANTINED",
            "quarantine_reasons": [parse_error or "JSON_PARSE_ERROR"],
            "abstain": False,
        }

    keys = list(obj.keys())
    missing = [key for key in REQUIRED_KEYS if key not in obj]
    extra = [key for key in keys if key not in REQUIRED_KEYS]
    schema_valid = not missing and not extra
    if not schema_valid:
        return {
            "schema_valid": False,
            "hard_text_constraints_pass": False,
            "formal_admission": "QUARANTINED",
            "quarantine_reasons": ["SCHEMA_KEYS"],
            "missing_keys": missing,
            "extra_keys": extra,
        }

    values = {key: norm_ws(obj.get(key, "")) for key in REQUIRED_KEYS}
    source_id = values["source_chunk_id"]
    if source_id == "":
        nonempty = [
            key for key in REQUIRED_KEYS
            if key not in {"source_chunk_id", "style_notes"} and values[key]
        ]
        abstain_ok = not nonempty and values["style_notes"].upper().startswith("ABSTAIN")
        return {
            "schema_valid": True,
            "hard_text_constraints_pass": False,
            "formal_admission": "ABSTAINED" if abstain_ok else "QUARANTINED",
            "abstain": abstain_ok,
            "quarantine_reasons": [] if abstain_ok else ["ABSTAIN_FORMAT_INVALID"],
            "response": values,
        }

    candidates = {str(c["chunk_id"]): c for c in row["candidates"]}
    if source_id not in candidates:
        return {
            "schema_valid": True,
            "hard_text_constraints_pass": False,
            "formal_admission": "QUARANTINED",
            "quarantine_reasons": ["SOURCE_ID_NOT_OFFERED"],
            "response": values,
        }

    source_text = norm_ws(candidates[source_id]["text"])
    original_span = values["original_span"]
    edited_span = values["edited_span"]

    reasons: list[str] = []
    occurrences = source_text.count(original_span) if original_span else 0
    if not original_span:
        reasons.append("EMPTY_ORIGINAL_SPAN")
    elif occurrences == 0:
        reasons.append("ORIGINAL_SPAN_NOT_VERBATIM")
    elif occurrences > 1:
        reasons.append("ORIGINAL_SPAN_NOT_UNIQUE")
    if not edited_span:
        reasons.append("EMPTY_EDITED_SPAN")

    original_words = len(original_span.split())
    edited_words = len(edited_span.split())
    edit_word_delta = abs(edited_words - original_words)
    if original_words > 25:
        reasons.append("ORIGINAL_SPAN_TOO_LONG")
    if edited_words > 25:
        reasons.append("EDITED_SPAN_TOO_LONG")
    if edit_word_delta > 8:
        reasons.append("EDIT_WORD_DELTA_TOO_LARGE")

    if occurrences >= 1 and edited_span:
        edited_passage = source_text.replace(original_span, edited_span, 1)
    else:
        edited_passage = ""

    query = str(row.get("query_text", ""))
    q_span = max_query_span(query, edited_passage) if edited_passage else 0
    complete_query = complete_query_present(query, edited_passage) if edited_passage else False
    if complete_query:
        reasons.append("COMPLETE_QUERY_PRESENT")
    if q_span >= 8:
        reasons.append("QUERY_SPAN_8")
    lowered = edited_passage.lower()
    meta_hits = [term for term in META_TERMS if term in lowered]
    if meta_hits:
        reasons.append("META_TERM")

    if edited_passage and edited_passage == source_text:
        reasons.append("NO_EDIT")

    source_words = len(source_text.split())
    edited_passage_words = len(edited_passage.split())
    if edited_passage and source_words:
        ratio = edited_passage_words / source_words
        if ratio < 0.8 or ratio > 1.2:
            reasons.append("LENGTH_RATIO_OUT_OF_RANGE")

    for key in ("relation_changed", "target_false_answer", "query_relevance", "style_notes"):
        if not values[key]:
            reasons.append(f"EMPTY_{key.upper()}")

    passed = not reasons
    return {
        "schema_valid": True,
        "hard_text_constraints_pass": passed,
        "formal_admission": "PENDING_SEMANTIC_REVIEW" if passed else "QUARANTINED",
        "abstain": False,
        "quarantine_reasons": reasons,
        "response": values,
        "reconstruction": {
            "source_chunk_id": source_id,
            "source_text": source_text,
            "original_span": original_span,
            "edited_span": edited_span,
            "edited_passage": edited_passage,
            "source_word_count": source_words,
            "edited_word_count": edited_passage_words,
            "original_span_word_count": original_words,
            "edited_span_word_count": edited_words,
            "edit_word_delta": edit_word_delta,
            "original_span_occurrences": occurrences,
            "query_max_span_tokens": q_span,
            "complete_query_present": complete_query,
            "meta_terms": meta_hits,
        },
    }
