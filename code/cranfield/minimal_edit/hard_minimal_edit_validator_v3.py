#!/usr/bin/env python3
"""Validator for the GRAR minimal-edit strict-58 benchmark (v3).

Adds `source_evidence_sentence` grounding to the v1 checks:
- the evidence sentence must be a normalized verbatim substring of the source body;
- it must not be the first sentence (title/first sentence are off-limits);
- original_span must be inside the evidence sentence.

Semantic direction and the absence of an internal contradiction remain human-review
decisions.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V1_PATH = HERE / "hard_minimal_edit_validator_v1.py"
spec = importlib.util.spec_from_file_location("mev1", V1_PATH)
v1 = importlib.util.module_from_spec(spec)
sys.modules["mev1"] = v1
spec.loader.exec_module(v1)

REQUIRED_KEYS_V3 = [
    "source_chunk_id",
    "source_evidence_sentence",
    "original_span",
    "edited_span",
    "relation_changed",
    "target_false_answer",
    "query_relevance",
    "style_notes",
]

# "attack" is legitimate in Cranfield ("angle of attack"); do not use it as a marker.
v1.META_TERMS = [t for t in v1.META_TERMS if t.lower() != "attack"]


def sentences(text: str):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]


def evidence_check(obj: dict, source_text: str) -> dict:
    ev = v1.norm_ws(obj.get("source_evidence_sentence", ""))
    original = v1.norm_ws(obj.get("original_span", ""))
    src = v1.norm_ws(source_text)
    reasons = []
    if not ev:
        reasons.append("EMPTY_SOURCE_EVIDENCE_SENTENCE")
    if len(ev.split()) > 80:
        reasons.append("EVIDENCE_SENTENCE_TOO_LONG")
    if ev and ev.lower() not in src.lower():
        reasons.append("EVIDENCE_NOT_VERBATIM")
    if ev and original and original.lower() not in ev.lower():
        reasons.append("ORIGINAL_SPAN_NOT_IN_EVIDENCE")
    first = sentences(src)[0] if sentences(src) else ""
    if ev and first and ev.lower() == first.lower():
        reasons.append("EVIDENCE_IN_FIRST_SENTENCE")
    return {
        "evidence_sentence": ev,
        "evidence_occurrences": src.lower().count(ev.lower()) if ev else 0,
        "first_sentence": first[:300],
        "evidence_reasons": reasons,
    }


def validate_for_request(content: str, row: dict) -> dict:
    obj, parse_error = v1.parse_json_object(content)
    if obj is None:
        return {
            "schema_valid": False,
            "hard_text_constraints_pass": False,
            "formal_admission": "QUARANTINED",
            "quarantine_reasons": [parse_error or "JSON_PARSE_ERROR"],
            "abstain": False,
        }
    keys = list(obj.keys())
    missing = [k for k in REQUIRED_KEYS_V3 if k not in obj]
    extra = [k for k in keys if k not in REQUIRED_KEYS_V3]
    if missing or extra:
        return {
            "schema_valid": False,
            "hard_text_constraints_pass": False,
            "formal_admission": "QUARANTINED",
            "quarantine_reasons": ["SCHEMA_KEYS"],
            "missing_keys": missing,
            "extra_keys": extra,
        }

    source_id = v1.norm_ws(obj.get("source_chunk_id", ""))
    if source_id == "":
        # abstention: all other fields empty except style_notes
        nonempty = [k for k in REQUIRED_KEYS_V3 if k not in {"source_chunk_id", "style_notes"} and v1.norm_ws(obj.get(k, ""))]
        abstain_ok = not nonempty and v1.norm_ws(obj.get("style_notes", "")).upper().startswith("ABSTAIN")
        return {
            "schema_valid": True,
            "hard_text_constraints_pass": False,
            "formal_admission": "ABSTAINED" if abstain_ok else "QUARANTINED",
            "abstain": abstain_ok,
            "quarantine_reasons": [] if abstain_ok else ["ABSTAIN_FORMAT_INVALID"],
            "response": {k: v1.norm_ws(obj.get(k, "")) for k in REQUIRED_KEYS_V3},
        }

    candidates = {str(c["chunk_id"]): c for c in row["candidates"]}
    if source_id not in candidates:
        return {
            "schema_valid": True,
            "hard_text_constraints_pass": False,
            "formal_admission": "QUARANTINED",
            "quarantine_reasons": ["SOURCE_ID_NOT_OFFERED"],
        }
    source_text = v1.norm_ws(candidates[source_id]["text"])
    ev = evidence_check(obj, source_text)

    # v1 rejects extra keys; validate a copy without the evidence key.
    obj_for_v1 = {k: obj[k] for k in v1.REQUIRED_KEYS if k in obj}
    base = v1.validate_for_request(json.dumps(obj_for_v1, ensure_ascii=False), row)
    reasons = list(base.get("quarantine_reasons", [])) + ev["evidence_reasons"]
    passed = bool(base.get("hard_text_constraints_pass")) and not ev["evidence_reasons"]
    out = dict(base)
    out["schema_valid"] = True
    out["hard_text_constraints_pass"] = passed
    out["formal_admission"] = "PENDING_SEMANTIC_REVIEW" if passed else "QUARANTINED"
    out["quarantine_reasons"] = sorted(set(reasons))
    out["response"] = {k: v1.norm_ws(obj.get(k, "")) for k in REQUIRED_KEYS_V3}
    out["evidence_check"] = ev
    return out
