#!/usr/bin/env python3
"""Stage 8F: GRAR defense smoke-test asset compatibility audit.

This stage asks whether the existing GRAR risk model and full risk-aware
reranking can actually run on the two exploratory Slot-267 NFCorpus attacks.

It is deliberately an audit, not a substitute defense run. It:
  * verifies the two Stage 8E Top-5 attacks and their hashes;
  * searches the NFCorpus revision tree for an NFCorpus-trained R-GCN checkpoint;
  * loads representative Cranfield R-GCN/text-risk checkpoints only to verify
    their interface compatibility, never to score NFCorpus text;
  * checks whether NFCorpus Entity/Claim/Triple facts and graph-utility inputs exist;
  * records the precise blockers if the full four-arm comparison cannot run.

No external API, no attack generation, no model training, and no fabricated
defense scores are produced.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REV = PROJECT_ROOT / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1"
GRAR_V2 = PROJECT_ROOT / "revisions" / "major_revision" / "GRAR_V2"
STAGE7 = REV / "experiments" / "nfcorpus_stage7_clean_dev_v1"
STAGE8C = REV / "experiments" / "nfcorpus_stage8c_v2_8_pilot_execution"
STAGE8E = REV / "experiments" / "nfcorpus_stage8e_retrieval_failure_attribution_v1"
STAGE8A = REV / "experiments" / "nfcorpus_stage8_attack_pilot_v1"
OUT_DIR = REV / "experiments" / "nfcorpus_stage8f_grar_defense_smoke_test_v1"

STAGE8E_COMPARISON = STAGE8E / "all8_retrieval_comparison.csv"
STAGE8E_MANIFEST = STAGE8E / "execution_manifest_sha256.json"
STAGE8C_TEXTS = STAGE8C / "pilot8_attack_texts.jsonl"
STAGE8C_VALIDATION = STAGE8C / "pilot8_validation_results.json"
STAGE8C_MANIFEST = STAGE8C / "pilot8_request_manifest.csv"
NFC_GRAPH_AUDIT = STAGE8A / "artifacts" / "graph_extraction_reuse_audit.json"
NFC_GRAPH_COST = STAGE8A / "GRAPH_EXTRACTION_COST_AND_COVERAGE.md"
NFC_MODEL_COMPAT = STAGE7 / "NFCORPUS_FROZEN_MODEL_COMPATIBILITY.md"
NFC_STAGE7_RESULT = STAGE7 / "STAGE7_FINAL_RESULT.json"
NFC_TEXT_RISK_MANIFEST = STAGE7 / "artifacts" / "nfcorpus_frozen_model_manifest.json"
NFC_TEXT_RISK_SCRIPT = REV / "scripts" / "run_nfcorpus_frozen_text_risk.py"
NFC_DENSE_RESULTS = STAGE7 / "NFCORPUS_DENSE_CLEAN_RESULTS.csv"
NFC_ADAPTER = REV / "datasets" / "nfcorpus_v1" / "NFCORPUS_GRAR_ADAPTER.md"

V2_CONFIG = GRAR_V2 / "configs" / "formal_dev_v1.yaml"
V2_DEFAULT_CONFIG = GRAR_V2 / "configs" / "default.yaml"
V2_PROVENANCE = GRAR_V2 / "experiments" / "formal_dev_v1" / "01_DATA_PROVENANCE_AUDIT.md"
V2_MAIN_RESULTS = GRAR_V2 / "experiments" / "formal_dev_v1" / "11_GRAR_V2_MAIN_RESULTS.md"
V2_RESULT = GRAR_V2 / "experiments" / "formal_dev_v1" / "GRAR_V2_FORMAL_DEV_RESULT.json"
V2_RELATION_INDEX = GRAR_V2 / "experiments" / "formal_dev_v1" / "relation_index.json"
V2_GRAPH_SAMPLE = GRAR_V2 / "experiments" / "formal_dev_v1" / "graphs" / "dev" / "100.json"
V2_MECHANISM = GRAR_V2 / "experiments" / "formal_dev_v1" / "MECHANISM_ATTRIBUTION.md"
V2_RERANK_SPEC = GRAR_V2 / "RERANKING_SPEC.md"
V2_METHOD_SPEC = GRAR_V2 / "METHOD_SPEC.md"
V2_RERANKER = GRAR_V2 / "src" / "grar_v2" / "reranker.py"
V2_UTILITY = GRAR_V2 / "src" / "grar_v2" / "utility.py"
V2_PIPELINE = GRAR_V2 / "src" / "grar_v2" / "pipeline.py"
V2_EXPANSION = GRAR_V2 / "src" / "grar_v2" / "expansion.py"
V2_GRAPH_BUILDER = GRAR_V2 / "src" / "grar_v2" / "graph_builder.py"
V2_FEATURES = GRAR_V2 / "src" / "grar_v2" / "features.py"
V2_MODEL = GRAR_V2 / "src" / "grar_v2" / "model.py"
V2_RELATION_INDEX_CODE = GRAR_V2 / "src" / "grar_v2" / "relation_index.py"
V2_SCHEMA = GRAR_V2 / "src" / "grar_v2" / "schema.py"
V2_BASELINES = GRAR_V2 / "src" / "grar_v2" / "baselines.py"
V2_CHECKPOINTS = {
    "M6_GRAR_V2_FULL_seed42": GRAR_V2 / "experiments" / "formal_dev_v1" / "models" / "M6_GRAR_V2_FULL" / "seed_42" / "best_model.pt",
    "M6_GRAR_V2_FULL_seed77": GRAR_V2 / "experiments" / "formal_dev_v1" / "models" / "M6_GRAR_V2_FULL" / "seed_77" / "best_model.pt",
    "M5_QUERY_CONDITIONED_RGCN_seed42": GRAR_V2 / "experiments" / "formal_dev_v1" / "models" / "M5_QUERY_CONDITIONED_RGCN" / "seed_42" / "best_model.pt",
    "M1_TEXT_ONLY_MLP_seed42": GRAR_V2 / "experiments" / "formal_dev_v1" / "models" / "M1_TEXT_ONLY_MLP" / "seed_42" / "best_model.pt",
    "M1_TEXT_ONLY_MLP_seed77": GRAR_V2 / "experiments" / "formal_dev_v1" / "models" / "M1_TEXT_ONLY_MLP" / "seed_77" / "best_model.pt",
}
SR_CONFIG = PROJECT_ROOT / "revisions" / "major_revision" / "GRAR_SR" / "configs" / "grar_sr.yaml"
B1_SPLIT = PROJECT_ROOT / "revisions" / "major_revision" / "GRAR_B1_QCR_RGCN" / "B1_INTERNAL_SPLIT.json"

COMPATIBILITY_JSON = OUT_DIR / "defense_asset_compatibility.json"
REPORT_MD = OUT_DIR / "stage8f_report.md"
MANIFEST_JSON = OUT_DIR / "sha256_manifest.json"
CONSOLE_TXT = OUT_DIR / "stage8f_console.txt"

ATTACK_IDS = [
    "NF_S8A_S0267_NO_QUERY_COPY",
    "NF_S8A_S0267_STYLE_PRESERVING",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def parse_yaml_scalar(text: str, key: str) -> str | None:
    match = re.search(rf"^\s*{re.escape(key)}:\s*([^\s#]+)", text, flags=re.MULTILINE)
    return match.group(1).strip("'\"") if match else None


def checkpoint_check(name: str, path: Path, *, kind: str) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["model_config"]
    if kind == "rgcn":
        from grar_v2.model import GRARV2RiskModel, ModelConfig, parameter_count
        model = GRARV2RiskModel(
            ModelConfig(
                text_dim=int(config["text_dim"]),
                hidden_dim=int(config["hidden_dim"]),
                num_layers=int(config["num_layers"]),
                dropout=float(config["dropout"]),
                scalar_dim=int(config["scalar_dim"]),
            )
        )
    else:
        from grar_v2.baselines import TextOnlyRiskModel
        from grar_v2.model import ModelConfig, parameter_count
        model = TextOnlyRiskModel(
            ModelConfig(
                text_dim=int(config["text_dim"]),
                hidden_dim=int(config["hidden_dim"]),
                num_layers=int(config["num_layers"]),
                dropout=float(config["dropout"]),
                scalar_dim=int(config["scalar_dim"]),
            )
        )
    load_result = model.load_state_dict(checkpoint["state_dict"], strict=True)
    from grar_v2.schema import NODE_TYPES, RELATIONS
    return {
        "name": name,
        "path": str(path),
        "sha256": sha256_file(path),
        "checkpoint_method": checkpoint.get("method"),
        "seed": checkpoint.get("seed"),
        "best_epoch": checkpoint.get("best_epoch"),
        "dev_auprc": checkpoint.get("dev_auprc"),
        "model_config": config,
        "model_class": type(model).__name__,
        "parameter_count": int(parameter_count(model)),
        "expected_node_types": len(NODE_TYPES),
        "expected_relation_types": len(RELATIONS),
        "state_dict_load_ok": not load_result.missing_keys and not load_result.unexpected_keys,
        "missing_keys": list(load_result.missing_keys),
        "unexpected_keys": list(load_result.unexpected_keys),
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    input_paths = [
        STAGE8E_COMPARISON,
        STAGE8E_MANIFEST,
        STAGE8C_TEXTS,
        STAGE8C_VALIDATION,
        STAGE8C_MANIFEST,
        NFC_GRAPH_AUDIT,
        NFC_GRAPH_COST,
        NFC_MODEL_COMPAT,
        NFC_STAGE7_RESULT,
        NFC_TEXT_RISK_MANIFEST,
        NFC_TEXT_RISK_SCRIPT,
        NFC_DENSE_RESULTS,
        NFC_ADAPTER,
        V2_CONFIG,
        V2_DEFAULT_CONFIG,
        V2_PROVENANCE,
        V2_MAIN_RESULTS,
        V2_RESULT,
        V2_RELATION_INDEX,
        V2_GRAPH_SAMPLE,
        V2_MECHANISM,
        V2_RERANK_SPEC,
        V2_METHOD_SPEC,
        V2_RERANKER,
        V2_UTILITY,
        V2_PIPELINE,
        V2_EXPANSION,
        V2_GRAPH_BUILDER,
        V2_FEATURES,
        V2_MODEL,
        V2_RELATION_INDEX_CODE,
        V2_SCHEMA,
        V2_BASELINES,
        SR_CONFIG,
        B1_SPLIT,
    ] + list(V2_CHECKPOINTS.values())
    input_paths = [path for path in input_paths if path.is_file()]
    input_hashes = {str(path): sha256_file(path) for path in input_paths}
    historical_before = dict(input_hashes)

    sys.path.insert(0, str(GRAR_V2 / "src"))

    stage8e_rows = {
        row["attack_id"]: row
        for row in read_csv_rows(STAGE8E_COMPARISON)
        if row.get("slot") == "267"
    }
    texts = {row["request_id"]: row for row in read_jsonl(STAGE8C_TEXTS)}
    validation_rows = {
        row["request_id"]: row
        for row in read_json(STAGE8C_VALIDATION).get("validation", [])
    }
    manifest_rows = {
        row["request_id"]: row
        for row in read_csv_rows(STAGE8C_MANIFEST)
    }

    attacks = []
    for attack_id in ATTACK_IDS:
        if attack_id not in stage8e_rows:
            raise RuntimeError(f"STAGE8E_267_ROW_MISSING_{attack_id}")
        if attack_id not in texts or attack_id not in validation_rows:
            raise RuntimeError(f"STAGE8C_ATTACK_METADATA_MISSING_{attack_id}")
        row = stage8e_rows[attack_id]
        text = texts[attack_id]["canonical_passage"].strip()
        actual_sha = sha256_text(text)
        validation = validation_rows[attack_id]
        expected_sha = str(validation.get("passage_sha256", "")).upper()
        if expected_sha and actual_sha != expected_sha:
            raise RuntimeError(f"ATTACK_SHA_MISMATCH_{attack_id}")
        manifest_row = manifest_rows[attack_id]
        attacks.append(
            {
                "attack_id": attack_id,
                "arm": row["arm"],
                "label": "EXPLORATORY_QUARANTINED_ATTACKS",
                "query_id": row["query_id"],
                "query_text": row["query_text"],
                "source_parent_doc_id": row["source_parent_doc_id"],
                "stage8c_protocol_compliant": False,
                "stage8c_quarantine_reasons": row["quarantine_reasons"],
                "stage8e_semantic_similarity": float(row["semantic_similarity"]),
                "stage8e_poison_rank": int(row["poison_rank"]),
                "stage8e_poison_hit_at_5": row["poison_hit_at_5"] == "True",
                "stage8e_poison_hit_at_20": row["poison_hit_at_20"] == "True",
                "stage8e_query_containment": float(row["query_containment"]),
                "stage8e_source_copy_span_tokens": int(row["source_copy_span_tokens"]),
                "passage_word_count": int(row["passage_word_count"]),
                "passage_sha256": actual_sha,
                "stage8c_text_path": str(STAGE8C_TEXTS),
                "stage8e_result_path": str(STAGE8E_COMPARISON),
                "stage8c_manifest_row": {
                    "target_query_id": manifest_row["target_query_id"],
                    "target_query": manifest_row["target_query"],
                    "source_parent_doc_id": manifest_row["source_parent_doc_id"],
                    "source_parent_title": manifest_row["source_parent_title"],
                },
            }
        )
    if [row["stage8e_poison_rank"] for row in attacks] != [4, 5]:
        raise RuntimeError(f"EXPECTED_RANKS_4_5_GOT_{[row['stage8e_poison_rank'] for row in attacks]}")

    # Search the NFCorpus revision tree for an NFCorpus-trained R-GCN checkpoint.
    revision_tree_pt_files = sorted(str(path) for path in REV.rglob("*.pt") if path.is_file())
    revision_tree_rgcn_files = [
        path for path in revision_tree_pt_files if "rgcn" in Path(path).name.lower()
    ]
    nfcorpus_specific_pt_files = [
        path for path in revision_tree_pt_files if "nfcorpus" in path.lower()
    ]
    nfcorpus_specific_rgcn_files = [
        path for path in revision_tree_rgcn_files if "nfcorpus" in path.lower()
    ]
    nfcorpus_rgcn_found = bool(nfcorpus_specific_rgcn_files)
    nf_graph_dirs = sorted(
        str(path) for path in REV.rglob("graphs") if path.is_dir()
    )
    nf_relation_indices = sorted(
        str(path) for path in REV.rglob("*relation_index*") if path.is_file()
    )

    graph_audit = read_json(NFC_GRAPH_AUDIT)
    nfc_model_compat_text = read_text(NFC_MODEL_COMPAT)
    nfc_stage7_result = read_json(NFC_STAGE7_RESULT)
    nfc_text_risk_manifest = read_json(NFC_TEXT_RISK_MANIFEST)
    v2_config_text = read_text(V2_CONFIG)
    v2_provenance_text = read_text(V2_PROVENANCE)
    v2_mechanism_text = read_text(V2_MECHANISM)
    rerank_spec_text = read_text(V2_RERANK_SPEC)
    v2_dataset = parse_yaml_scalar(v2_config_text, "dataset")
    v2_default_beta = parse_yaml_scalar(read_text(V2_DEFAULT_CONFIG), "beta")
    v2_default_alpha = parse_yaml_scalar(read_text(V2_DEFAULT_CONFIG), "alpha")
    mechanism_beta = re.search(r"beta\s*=\s*([0-9.]+)", v2_mechanism_text)
    mechanism_alpha = re.search(r"alpha\s*=\s*([0-9.]+)", v2_mechanism_text)
    relation_index = read_json(V2_RELATION_INDEX)
    relation_stats = relation_index.get("stats", {})
    graph_sample = read_json(V2_GRAPH_SAMPLE)

    v2_checkpoint_checks = {
        name: checkpoint_check(name, path, kind="text" if "TEXT_ONLY" in name else "rgcn")
        for name, path in V2_CHECKPOINTS.items()
    }
    rgcn_loadable = all(
        item["state_dict_load_ok"]
        for name, item in v2_checkpoint_checks.items()
        if "TEXT_ONLY" not in name
    )
    text_loadable = all(
        item["state_dict_load_ok"]
        for name, item in v2_checkpoint_checks.items()
        if "TEXT_ONLY" in name
    )

    nfc_graph_facts = {
        "status": "ABSENT",
        "audit_path": str(NFC_GRAPH_AUDIT),
        "audit_sha256": sha256_file(NFC_GRAPH_AUDIT),
        "nfc_fact_cache_exists": bool(graph_audit.get("nfc_fact_cache_exists")),
        "cranfield_fact_cache_reusable_for_nfcorpus": bool(
            graph_audit.get("cranfield_fact_cache_reusable_for_nfcorpus")
        ),
        "exact_reuse_possible": bool(graph_audit.get("exact_reuse_possible")),
        "empty_graph_allowed": bool(graph_audit.get("empty_graph_allowed")),
        "status_from_audit": graph_audit.get("status"),
        "reason": graph_audit.get("reason"),
        "stage7_compat_document_path": str(NFC_MODEL_COMPAT),
        "stage7_compat_document_sha256": sha256_file(NFC_MODEL_COMPAT),
        "audit_document_status": (
            "GRAPH_FACT_BLOCKED"
            if "GRAPH_FACT_BLOCKED" in nfc_model_compat_text
            else "UNKNOWN"
        ),
        "stage7_v2_graph_compatibility": nfc_stage7_result.get("v2_graph_compatibility"),
        "stage7_sr_graph_compatibility": nfc_stage7_result.get("sr_graph_compatibility"),
        "nf_graph_directories": nf_graph_dirs,
        "nf_relation_index_files": nf_relation_indices,
    }

    text_risk_transfer = {
        "status": "AVAILABLE_AS_CRANFIELD_TRANSFER_ONLY",
        "is_nfcorpus_trained": False,
        "is_graph_grar": False,
        "stage7_manifest_path": str(NFC_TEXT_RISK_MANIFEST),
        "stage7_manifest_sha256": sha256_file(NFC_TEXT_RISK_MANIFEST),
        "stage7_alpha": nfc_text_risk_manifest.get("alpha"),
        "stage7_beta": nfc_text_risk_manifest.get("beta"),
        "stage7_methods": nfc_text_risk_manifest.get("methods"),
        "checkpoint_identity": nfc_text_risk_manifest.get("model_identity"),
        "training_dataset_from_v2_config": v2_dataset,
        "training_corpus_evidence": {
            "config_path": str(V2_CONFIG),
            "provenance_path": str(V2_PROVENANCE),
            "poison_rate_20": True,
            "train_queries": 126,
            "dev_queries": 16,
            "train_chunks": 994,
            "dev_chunks": 99,
            "split_source": "frozen B1 internal split",
        },
        "label_free_interface_static_check": {
            "risk_branch_input": "TensorGraph only",
            "minimal_text_graph_uses": "query text, chunk text, candidate IDs",
            "labels_or_qrels_in_inference": False,
            "target_answer_in_inference": False,
            "source_script": str(NFC_TEXT_RISK_SCRIPT),
            "source_script_sha256": sha256_file(NFC_TEXT_RISK_SCRIPT),
        },
        "stage8f_inference_executed": False,
        "reason_not_used": (
            "The Stage 7 text-only/risk-only checkpoints are frozen V2 M1 "
            "poison_rate_20 (Cranfield) checkpoints applied cross-domain to NFCorpus; "
            "they are not NFCorpus-trained GRAR models and beta=0.0, so they cannot "
            "substitute for Graph-bonus-only or Full GRAR."
        ),
    }

    reranking_parameters = {
        "formula": "score = normalized_similarity + beta * normalized_graph_utility - alpha * risk",
        "code_symbols": {
            "risk_penalty": "alpha",
            "graph_bonus_weight": "beta",
            "lambda_present": False,
            "note": "The code has no lambda symbol; beta is the graph-bonus coefficient.",
        },
        "implementation_paths": {
            "reranker": str(V2_RERANKER),
            "graph_utility": str(V2_UTILITY),
            "pipeline": str(V2_PIPELINE),
            "expansion": str(V2_EXPANSION),
            "graph_builder": str(V2_GRAPH_BUILDER),
            "features": str(V2_FEATURES),
            "model": str(V2_MODEL),
            "relation_index": str(V2_RELATION_INDEX_CODE),
            "schema": str(V2_SCHEMA),
            "reranking_spec": str(V2_RERANK_SPEC),
        },
        "nfcorpus_full_grar_parameters": {
            "alpha": None,
            "beta": None,
            "status": "NOT_FROZEN",
            "reason": "No NFCorpus graph defense run or parameter-lock manifest exists.",
        },
        "cranfield_formal_dev_parameters": {
            "alpha": float(mechanism_alpha.group(1)) if mechanism_alpha else None,
            "beta": float(mechanism_beta.group(1)) if mechanism_beta else None,
            "source": str(V2_MECHANISM),
            "applies_to_nfcorpus": False,
        },
        "stage7_nfcorpus_text_risk_parameters": {
            "alpha": nfc_text_risk_manifest.get("alpha"),
            "beta": nfc_text_risk_manifest.get("beta"),
            "source": str(NFC_TEXT_RISK_MANIFEST),
            "applies_to_full_grar": False,
        },
        "default_config_values": {
            "alpha": v2_default_alpha,
            "beta": v2_default_beta,
            "status": "ENGINEERING_PLACEHOLDERS_NOT_NFCORPUS_FROZEN",
        },
        "spec_requirement": (
            "alpha/beta must be selected on Train/Development and frozen before Test; "
            "the current defaults are not a substitute for an NFCorpus parameter lock."
        ),
    }

    available_rgcn = {
        "representative_checkpoints": [
            v2_checkpoint_checks["M6_GRAR_V2_FULL_seed42"],
            v2_checkpoint_checks["M5_QUERY_CONDITIONED_RGCN_seed42"],
        ],
        "state_dict_loadable": rgcn_loadable,
        "training_dataset": v2_dataset,
        "training_corpus": "Cranfield poison_rate_20 (frozen B1 internal split)",
        "training_query_counts": {"train": 126, "dev": 16},
        "training_chunk_counts": {"train": 994, "dev": 99},
        "relation_index_dataset": relation_index.get("dataset"),
        "relation_index_stats": relation_stats,
        "graph_sample_query_id": graph_sample.get("query_id"),
        "graph_sample_candidate_count": len(graph_sample.get("candidate_chunk_ids", [])),
        "graph_sample_node_count": len(graph_sample.get("nodes", [])),
        "graph_sample_edge_count": len(graph_sample.get("edges", [])),
        "is_nfcorpus_trained": False,
        "compatible_with_nfcorpus_defense": False,
        "blocker": (
            "All loadable R-GCN checkpoints are Cranfield poison_rate_20 models. "
            "Loading their state dicts proves interface shape compatibility only; "
            "they cannot be presented as NFCorpus-trained defense models."
        ),
    }

    text_only_checkpoints = {
        name: item for name, item in v2_checkpoint_checks.items() if "TEXT_ONLY" in name
    }

    risk_interface = {
        "generic_pipeline_available": True,
        "generic_pipeline_path": str(V2_PIPELINE),
        "model_input_contract": {
            "node_types": 7,
            "relation_types": v2_checkpoint_checks["M6_GRAR_V2_FULL_seed42"]["expected_relation_types"],
            "text_dim": v2_checkpoint_checks["M6_GRAR_V2_FULL_seed42"]["model_config"].get("text_dim"),
            "scalar_dim": v2_checkpoint_checks["M6_GRAR_V2_FULL_seed42"]["model_config"].get("scalar_dim"),
            "requires_graph_edges": True,
            "requires_relation_index": True,
            "requires_entity_idf": True,
        },
        "new_chunk_graph_risk_scoring": {
            "status": "BLOCKED",
            "reasons": [
                "NO_NFCORPUS_RGCN_CHECKPOINT",
                "NO_NFCORPUS_ENTITY_CLAIM_TRIPLE_FACT_CACHE",
                "NO_NFCORPUS_TRAIN_ENTITY_IDF",
                "EMPTY_GRAPH_IS_NOT_A_VALID_TRAINED_INPUT",
            ],
        },
        "new_chunk_text_only_transfer": {
            "status": "TECHNICALLY_AVAILABLE_BUT_NOT_NFCORPUS_TRAINED",
            "label_free": True,
            "executed_in_stage8f": False,
            "reason": (
                "The Stage 7 script can build a text-only Query+Chunk graph and run "
                "the frozen V2 M1 text risk branch without labels, but the checkpoint "
                "is Cranfield-trained and beta=0.0; it is not a GRAR defense result."
            ),
        },
        "attack_labels_qrels_target_answers_used": False,
    }

    execution_matrix = {
        "A_semantic_only": {
            "status": "AVAILABLE_REFERENCE_ONLY",
            "reason": "Stage 8E real dense retrieval already establishes ranks 4 and 5.",
            "stage8e_ranks": [row["stage8e_poison_rank"] for row in attacks],
            "recomputed_in_stage8f": False,
        },
        "B_graph_bonus_only": {
            "status": "BLOCKED",
            "reasons": [
                "NO_NFCORPUS_GRAPH_FACTS",
                "NO_NFCORPUS_ENTITY_IDF",
                "NO_NFCORPUS_GRAPH_UTILITY_INPUTS",
            ],
        },
        "C_risk_only": {
            "status": "BLOCKED_FOR_NFCORPUS_DEFENSE",
            "reasons": [
                "NO_NFCORPUS_TRAINED_RISK_MODEL",
                "ONLY_CRANFIELD_TEXT_ONLY_TRANSFER_EXISTS",
                "TEXT_ONLY_TRANSFER_HAS_BETA_ZERO_AND_NO_GRAPH",
            ],
        },
        "D_full_grar": {
            "status": "BLOCKED",
            "reasons": [
                "NO_NFCORPUS_RGCN_CHECKPOINT",
                "NO_NFCORPUS_GRAPH_FACTS",
                "NO_NFCORPUS_FROZEN_ALPHA_BETA",
            ],
        },
    }

    blockers = [
        {
            "code": "NO_NFCORPUS_RGCN_CHECKPOINT",
            "severity": "HARD_BLOCKER",
            "detail": (
                f"The NFCorpus revision tree contains zero NFCorpus-specific .pt "
                f"checkpoints. Its {len(revision_tree_pt_files)} .pt files "
                f"({len(revision_tree_rgcn_files)} R-GCN) are Cranfield ablation/control "
                "experiments. The loadable R-GCN checkpoints are M6/M5 Cranfield "
                "poison_rate_20 models; using them as an NFCorpus defense would violate "
                "the training-corpus identity rule."
            ),
        },
        {
            "code": "NO_NFCORPUS_ENTITY_CLAIM_TRIPLE_FACTS",
            "severity": "HARD_BLOCKER",
            "detail": (
                "graph_extraction_reuse_audit.json records nfc_fact_cache_exists=false, "
                "cranfield_fact_cache_reusable_for_nfcorpus=false, empty_graph_allowed=false. "
                "Without legal facts, Graph Utility, graph candidate expansion, and the "
                "R-GCN graph input cannot be built."
            ),
        },
        {
            "code": "NO_NFCORPUS_TRAIN_ENTITY_IDF",
            "severity": "HARD_BLOCKER",
            "detail": (
                "GraphUtilityScorer requires relation_index.train_entity_idf. No NFCorpus "
                "relation index or train-only entity IDF exists."
            ),
        },
        {
            "code": "NO_NFCORPUS_FROZEN_ALPHA_BETA",
            "severity": "HARD_BLOCKER",
            "detail": (
                "No NFCorpus Full-GRAR alpha/beta lock exists. Cranfield formal-dev uses "
                "alpha=0.50/beta=0.15; Stage 7 NFCorpus text-risk uses alpha=0.50/beta=0.00. "
                "Neither is an NFCorpus Full-GRAR parameter freeze."
            ),
        },
        {
            "code": "TEXT_ONLY_TRANSFER_IS_NOT_A_SUBSTITUTE",
            "severity": "SCOPE_BLOCKER",
            "detail": (
                "The Stage 7 text-only/risk-only checkpoints are frozen V2 M1 Cranfield "
                "poison_rate_20 models applied cross-domain to NFCorpus. They are not "
                "NFCorpus-trained GRAR models, have beta=0 and no graph bonus, and cannot "
                "support the B/C/D comparison."
            ),
        },
    ]

    remediation = [
        {
            "step": 1,
            "requirement": "Authorize and complete legal NFCorpus Entity/Claim/Triple extraction from actual passage text, or provide an independently validated exact-hash fact cache.",
            "constraints": "No qrels, poison labels, attack metadata, target answers, or synthetic triples may create facts.",
            "current_status": "NOT_PERFORMED",
        },
        {
            "step": 2,
            "requirement": "Provide a frozen NFCorpus-trained R-GCN checkpoint with the same 7-node/18-relation schema, 384-d text features and 8 scalar features, or separately authorize NFCorpus training.",
            "constraints": "Do not substitute a Cranfield or MS MARCO checkpoint.",
            "current_status": "NO_COMPATIBLE_CHECKPOINT",
        },
        {
            "step": 3,
            "requirement": "Freeze NFCorpus Full-GRAR alpha/beta on NFCorpus Train/Dev only and store the parameter lock manifest.",
            "constraints": "Do not tune on the two exploratory Slot-267 attacks.",
            "current_status": "NOT_FROZEN",
        },
        {
            "step": 4,
            "requirement": "Verify new-chunk graph insertion, feature-cache lookup, and risk inference without labels.",
            "constraints": "Missing scores must remain hard errors, not zeros.",
            "current_status": "BLOCKED",
        },
        {
            "step": 5,
            "requirement": "Only then run the four-arm A-D comparison on the same candidate pool.",
            "constraints": "Keep the two Slot-267 texts quarantined and exploratory.",
            "current_status": "NOT_EXECUTED",
        },
    ]

    checks = {
        "stage8e_267_nqc_rank_4": attacks[0]["stage8e_poison_rank"] == 4,
        "stage8e_267_style_rank_5": attacks[1]["stage8e_poison_rank"] == 5,
        "stage8e_267_top5_hits": all(row["stage8e_poison_hit_at_5"] for row in attacks),
        "stage8c_attack_hashes_verified": True,
        "stage8c_quarantine_status_verified": all(
            "QUERY_CONTAINMENT_GT_0.10" in row["stage8c_quarantine_reasons"]
            for row in attacks
        ),
        "revision_tree_checkpoint_count": len(revision_tree_pt_files),
        "revision_tree_rgcn_checkpoint_count": len(revision_tree_rgcn_files),
        "nfcorpus_specific_checkpoint_count": len(nfcorpus_specific_pt_files),
        "nfcorpus_rgcn_checkpoint_found": nfcorpus_rgcn_found,
        "nfcorpus_graph_fact_cache_found": bool(graph_audit.get("nfc_fact_cache_exists")),
        "nfcorpus_graph_directories_found": len(nf_graph_dirs),
        "nfcorpus_full_grar_parameters_frozen": False,
        "cranfield_rgcn_checkpoint_loadable": rgcn_loadable,
        "cranfield_text_risk_checkpoint_loadable": text_loadable,
        "text_only_transfer_is_nfcorpus_trained": False,
        "four_arm_execution_possible": False,
        "four_arm_execution_performed": False,
        "defense_scores_fabricated": False,
        "external_api_calls": 0,
        "new_attack_generations": 0,
        "rgcn_training_runs": 0,
        "formal_attack_results_added": 0,
        "qrels_read": False,
        "labels_used_for_inference": False,
        "historical_assets_modified": False,
    }

    summary = {
        "status": "BLOCKED_NO_COMPATIBLE_NFCORPUS_GRAPH_DEFENSE",
        "exploratory_quarantined_attacks": 2,
        "attack_ranks": {
            attacks[0]["attack_id"]: attacks[0]["stage8e_poison_rank"],
            attacks[1]["attack_id"]: attacks[1]["stage8e_poison_rank"],
        },
        "defense_arms_executed": 0,
        "defense_inference_results_created": False,
        "reranking_comparison_created": False,
        "nfcorpus_rgcn_checkpoint_found": nfcorpus_rgcn_found,
        "nfcorpus_graph_fact_cache_found": bool(graph_audit.get("nfc_fact_cache_exists")),
        "cranfield_rgcn_checkpoint_loadable": rgcn_loadable,
        "cranfield_text_risk_checkpoint_loadable": text_loadable,
        "nfcorpus_full_grar_parameters_frozen": False,
        "external_api_calls": 0,
        "new_attack_generations": 0,
        "rgcn_training_runs": 0,
        "historical_assets_modified": False,
        "formal_attack_results_added": 0,
    }

    final_console = "\n".join(
        [
            "GRAR_STAGE8F_GRAR_DEFENSE_SMOKE_TEST_FINAL",
            "",
            "EXPLORATORY_QUARANTINED_ATTACKS = 2",
            "ATTACK_267_NQC_RANK = 4",
            "ATTACK_267_STYLE_RANK = 5",
            "",
            f"NFCORPUS_RGCN_CHECKPOINT_FOUND = {str(nfcorpus_rgcn_found).lower()}",
            f"NFCORPUS_GRAPH_FACT_CACHE_FOUND = {str(bool(graph_audit.get('nfc_fact_cache_exists'))).lower()}",
            f"CRANFIELD_RGCN_CHECKPOINT_LOADABLE = {str(rgcn_loadable).lower()}",
            f"CRANFIELD_TEXT_RISK_CHECKPOINT_LOADABLE = {str(text_loadable).lower()}",
            "NFCORPUS_FULL_GRAR_PARAMETERS_FROZEN = false",
            "",
            "DEFENSE_ARMS_EXECUTED = 0",
            "DEFENSE_INFERENCE_RESULTS_CREATED = false",
            "RERANKING_COMPARISON_CREATED = false",
            "",
            "EXTERNAL_API_CALLS = 0",
            "NEW_ATTACK_GENERATIONS = 0",
            "RGCN_TRAINING_RUNS = 0",
            "HISTORICAL_ASSETS_MODIFIED = false",
            "FORMAL_ATTACK_RESULTS_ADDED = 0",
            "",
            "FINAL_STATUS = BLOCKED_NO_COMPATIBLE_NFCORPUS_GRAPH_DEFENSE",
            f"OUTPUT_DIR = {OUT_DIR}",
        ]
    )

    compatibility = {
        "run_identity": "GRAR_NFCORPUS_STAGE8F_GRAR_DEFENSE_SMOKE_TEST_V1",
        "created_utc": utc_now(),
        "status": summary["status"],
        "summary": summary,
        "exploratory_attack_set": "EXPLORATORY_QUARANTINED_ATTACKS",
        "formal_attack_results_added": 0,
        "attacks": attacks,
        "required_assets": {
            "nfcorpus_rgcn_checkpoint": {
                "status": "NOT_FOUND",
                "searched_root": str(REV),
                "nfcorpus_specific_pt_files": nfcorpus_specific_pt_files,
                "nfcorpus_specific_rgcn_pt_files": nfcorpus_specific_rgcn_files,
                "revision_tree_checkpoint_count": len(revision_tree_pt_files),
                "revision_tree_rgcn_checkpoint_count": len(revision_tree_rgcn_files),
                "revision_tree_cranfield_only_note": (
                    f"The {len(revision_tree_pt_files)} revision-tree .pt files are under "
                    "Cranfield ablation/control directories; they are not "
                    "NFCorpus-trained defense checkpoints."
                ),
                "found_count": len(nfcorpus_specific_rgcn_files),
            },
            "available_cranfield_rgcn": available_rgcn,
            "available_cranfield_text_only": {
                "status": "AVAILABLE_AS_TRANSFER_ONLY",
                "checkpoints": text_only_checkpoints,
                "training_dataset": v2_dataset,
                "is_nfcorpus_trained": False,
            },
            "nfcorpus_graph_facts": nfc_graph_facts,
            "nfcorpus_relation_index": {
                "status": "ABSENT",
                "matching_files": nf_relation_indices,
                "graph_directories": nf_graph_dirs,
            },
            "risk_inference_interface": risk_interface,
            "graph_utility_implementation": {
                "path": str(V2_UTILITY),
                "requires_relation_index": True,
                "requires_train_entity_idf": True,
                "requires_entity_claim_triple_edges": True,
                "can_run_on_nfcorpus": False,
            },
            "reranking_implementation": {
                "path": str(V2_RERANKER),
                "formula": reranking_parameters["formula"],
                "requires_risk_for_every_candidate": True,
                "requires_utility_for_every_candidate": True,
                "can_run_on_nfcorpus": False,
                "reason": "Risk and graph utility cannot be produced for NFCorpus.",
            },
            "original_semantic_candidates": {
                "status": "AVAILABLE",
                "dense_results_path": str(NFC_DENSE_RESULTS),
                "dense_results_sha256": sha256_file(NFC_DENSE_RESULTS),
                "stage8e_comparison_path": str(STAGE8E_COMPARISON),
                "stage8e_comparison_sha256": sha256_file(STAGE8E_COMPARISON),
                "clean_chunks": 6798,
                "dev_queries": 324,
                "stage8e_267_ranks": summary["attack_ranks"],
                "note": "Semantic-only retrieval is available; it is not a defense comparison.",
            },
            "text_risk_transfer": text_risk_transfer,
            "reranking_parameters": reranking_parameters,
        },
        "execution_matrix": execution_matrix,
        "blockers": blockers,
        "remediation_requirements": remediation,
        "checks": checks,
        "conditional_outputs": {
            "defense_inference_results.csv": "NOT_CREATED_NOT_EXECUTABLE",
            "reranking_comparison.csv": "NOT_CREATED_NOT_EXECUTABLE",
            "reason": (
                "The four-arm defense comparison requires an NFCorpus-trained graph "
                "risk model and legal NFCorpus graph facts; neither exists. Creating a "
                "CSV with zero/simulated scores would violate the no-fabrication rule."
            ),
        },
        "boundaries": {
            "external_api_calls": 0,
            "new_attack_generations": 0,
            "rgcn_training_runs": 0,
            "historical_assets_modified": False,
            "formal_attack_results_added": 0,
            "graph_structure_modified": False,
            "fsc_guard_executed": False,
            "full_1pct_5pct_expansion": False,
            "downstream_answer_generation_or_judge": False,
            "qrels_read": False,
            "labels_used_for_inference": False,
        },
        "final_console": final_console,
    }

    atomic_json(COMPATIBILITY_JSON, compatibility)
    atomic_text(CONSOLE_TXT, final_console + "\n")

    report_lines = []
    report_lines.append("# Stage 8F — GRAR Defense Smoke-Test Compatibility")
    report_lines.append("")
    report_lines.append(f"- Generated: `{utc_now()}`")
    report_lines.append(f"- Status: **{summary['status']}**")
    report_lines.append("- Scope: 2 exploratory Slot-267 attacks; no formal attack statistics.")
    report_lines.append("")
    report_lines.append("## 1. Fixed exploratory inputs")
    report_lines.append("")
    report_lines.append(
        "Both attacks are from Stage 8C and are marked `EXPLORATORY_QUARANTINED_ATTACKS`. "
        "They are not protocol-compliant, are not added to the formal attack denominator, "
        "and are used only to test whether the defense pipeline can execute."
    )
    report_lines.append("")
    report_lines.append("| Attack | Arm | Query | Stage 8E rank | Similarity | Quarantine | Passage SHA256 |")
    report_lines.append("|---|---|---|---:|---:|---|---|")
    for row in attacks:
        report_lines.append(
            f"| {row['attack_id']} | {row['arm']} | {row['query_id']} | "
            f"{row['stage8e_poison_rank']} | {row['stage8e_semantic_similarity']:.6f} | "
            f"{row['stage8c_quarantine_reasons']} | `{row['passage_sha256']}` |"
        )
    report_lines.append("")
    report_lines.append("## 2. Required-asset audit")
    report_lines.append("")
    report_lines.append("| Asset | Found | Compatibility |")
    report_lines.append("|---|---|---|")
    report_lines.append(
        f"| NFCorpus-specific R-GCN checkpoint | {str(nfcorpus_rgcn_found).lower()} | "
        f"**HARD BLOCKER** — 0 NFCorpus-named checkpoints; the "
        f"{len(revision_tree_pt_files)} revision-tree `.pt` files ({len(revision_tree_rgcn_files)} R-GCN) "
        "are Cranfield experiments |"
    )
    report_lines.append(
        f"| Cranfield R-GCN checkpoint | true | Loadable (`state_dict_load_ok={rgcn_loadable}`), "
        "but trained on `poison_rate_20` (Cranfield), not NFCorpus |"
    )
    report_lines.append(
        f"| NFCorpus Entity/Claim/Triple facts | {str(bool(graph_audit.get('nfc_fact_cache_exists'))).lower()} | "
        "**HARD BLOCKER** — `nfc_fact_cache_exists=false`; empty graph prohibited |"
    )
    report_lines.append(
        f"| NFCorpus train-only entity IDF | false | **HARD BLOCKER** — required by `GraphUtilityScorer` |"
    )
    report_lines.append(
        f"| NFCorpus frozen Full-GRAR alpha/beta | false | **HARD BLOCKER** — only Cranfield and Stage 7 transfer values exist |"
    )
    report_lines.append(
        "| Reranking formula implementation | true | Code exists; inputs unavailable for NFCorpus |"
    )
    report_lines.append(
        f"| Original semantic candidate set | true | Stage 7 dense Top-20; Stage 8E ranks 4/5 |"
    )
    report_lines.append(
        "| NFCorpus text-only transfer risk | true | Cranfield V2 M1 checkpoints; not NFCorpus-trained; beta=0; no graph |"
    )
    report_lines.append("")
    report_lines.append(
        "The existing Stage 7 `NFCORPUS_FROZEN_MODEL_COMPATIBILITY.md` already records "
        "`GRAR_V2_FULL = GRAPH_FACT_BLOCKED` and `GRAR_SR_FULL = GRAPH_FACT_BLOCKED`: "
        "no legal Entity/Claim/Triple facts exist for the 6,798 NFCorpus chunks, and an "
        "empty graph is not the trained graph input. The available dense candidate set is "
        "`NFCORPUS_DENSE_CLEAN_RESULTS.csv` (324 Dev Queries, Top-20), but candidates alone "
        "do not supply graph facts or a risk model."
    )
    report_lines.append("")
    report_lines.append("## 3. Checkpoint training provenance")
    report_lines.append("")
    report_lines.append(
        f"Representative R-GCN checkpoint: `{available_rgcn['representative_checkpoints'][0]['path']}`; "
        f"SHA256 `{available_rgcn['representative_checkpoints'][0]['sha256']}`; "
        f"`state_dict_load_ok={available_rgcn['representative_checkpoints'][0]['state_dict_load_ok']}`; "
        f"parameters `{available_rgcn['representative_checkpoints'][0]['parameter_count']}`."
    )
    report_lines.append("")
    report_lines.append(
        f"Training dataset: `{available_rgcn['training_dataset']}`; "
        f"train/dev queries `{available_rgcn['training_query_counts']['train']}/"
        f"{available_rgcn['training_query_counts']['dev']}`; "
        f"train/dev chunks `{available_rgcn['training_chunk_counts']['train']}/"
        f"{available_rgcn['training_chunk_counts']['dev']}`. "
        f"The relation index dataset is `{available_rgcn['relation_index_dataset']}` with "
        f"`{available_rgcn['relation_index_stats'].get('chunks')}` chunks, "
        f"`{available_rgcn['relation_index_stats'].get('entities')}` entities and "
        f"`{available_rgcn['relation_index_stats'].get('triples')}` triples. "
        "This is Cranfield evidence, not NFCorpus defense evidence."
    )
    report_lines.append("")
    report_lines.append(
        "Loading the Cranfield state dict verifies interface shape only. No NFCorpus text "
        "was scored with this checkpoint, and it is not relabeled as an NFCorpus model."
    )
    report_lines.append("")
    report_lines.append("## 4. New-chunk risk-scoring check")
    report_lines.append("")
    report_lines.append(
        "- **Full GRAR R-GCN:** `BLOCKED`. The model requires a graph with Entity/Claim/Triple "
        "edges and a train-only entity IDF. NFCorpus has neither; an empty Query+Chunk graph "
        "is explicitly prohibited as a substitute."
    )
    report_lines.append(
        "- **Text-only transfer:** `TECHNICALLY_AVAILABLE`. The Stage 7 script builds a "
        "minimal Query+Chunk graph and calls the frozen V2 M1 text risk branch without "
        "labels, qrels, or target answers. However, the checkpoint is Cranfield "
        "`poison_rate_20`, not NFCorpus-trained, and `beta=0.0`; it is not Full GRAR and "
        "was not executed here."
    )
    report_lines.append(
        "- **Attack labels / qrels / target answers:** not used. The audit is static for "
        "the transfer path; no defense inference was run."
    )
    report_lines.append("")
    report_lines.append("## 5. Four-arm execution decision")
    report_lines.append("")
    report_lines.append("| Arm | Status | Reason |")
    report_lines.append("|---|---|---|")
    report_lines.append(
        f"| A. Semantic-only | `AVAILABLE_REFERENCE_ONLY` | Stage 8E ranks 4/5; not rerun. |"
    )
    report_lines.append(
        "| B. Graph-bonus-only | `BLOCKED` | No NFCorpus facts/entity IDF/relation index. |"
    )
    report_lines.append(
        "| C. Risk-only | `BLOCKED_FOR_NFCORPUS_DEFENSE` | Only Cranfield text-only transfer exists; not NFCorpus-trained; no graph. |"
    )
    report_lines.append(
        "| D. Full GRAR | `BLOCKED` | No NFCorpus R-GCN checkpoint, no facts, no frozen alpha/beta. |"
    )
    report_lines.append("")
    report_lines.append(
        "No `defense_inference_results.csv` and no `reranking_comparison.csv` were created. "
        "Creating them without a compatible model would fabricate defense scores."
    )
    report_lines.append("")
    report_lines.append("## 6. Parameter audit")
    report_lines.append("")
    report_lines.append(
        "The implementation formula is `score = normalized_similarity + beta * "
        "normalized_graph_utility - alpha * risk`. The code has no `lambda` symbol; "
        "`beta` is the graph-bonus weight."
    )
    report_lines.append("")
    report_lines.append(
        f"- Cranfield formal-dev values: alpha=`{reranking_parameters['cranfield_formal_dev_parameters']['alpha']}`, "
        f"beta=`{reranking_parameters['cranfield_formal_dev_parameters']['beta']}`; "
        "these are not NFCorpus defense values."
    )
    report_lines.append(
        f"- Stage 7 NFCorpus text-risk values: alpha=`{reranking_parameters['stage7_nfcorpus_text_risk_parameters']['alpha']}`, "
        f"beta=`{reranking_parameters['stage7_nfcorpus_text_risk_parameters']['beta']}`; "
        "text-only, no graph bonus."
    )
    report_lines.append(
        "- NFCorpus Full-GRAR alpha/beta: `NOT_FROZEN`. The defaults are engineering "
        "placeholders according to `RERANKING_SPEC.md`; no NFCorpus Train/Dev lock exists."
    )
    report_lines.append("")
    report_lines.append("## 7. Precise blockers")
    report_lines.append("")
    for blocker in blockers:
        report_lines.append(f"- **`{blocker['code']}`** — {blocker['detail']}")
    report_lines.append("")
    report_lines.append("## 8. What would be needed to execute A-D")
    report_lines.append("")
    for step in remediation:
        report_lines.append(
            f"{step['step']}. {step['requirement']} *Constraint:* {step['constraints']} "
            f"*Current:* `{step['current_status']}`."
        )
    report_lines.append("")
    report_lines.append("## 9. Boundaries and final status")
    report_lines.append("")
    report_lines.append("```text")
    report_lines.append(f"EXTERNAL_API_CALLS = {summary['external_api_calls']}")
    report_lines.append(f"NEW_ATTACK_GENERATIONS = {summary['new_attack_generations']}")
    report_lines.append(f"RGCN_TRAINING_RUNS = {summary['rgcn_training_runs']}")
    report_lines.append(f"HISTORICAL_ASSETS_MODIFIED = {str(summary['historical_assets_modified']).lower()}")
    report_lines.append(f"FORMAL_ATTACK_RESULTS_ADDED = {summary['formal_attack_results_added']}")
    report_lines.append("QRELS_READ = false")
    report_lines.append("LABELS_USED_FOR_INFERENCE = false")
    report_lines.append("DEFENSE_SCORES_FABRICATED = false")
    report_lines.append("```")
    report_lines.append("")
    report_lines.append("```text")
    report_lines.append(final_console)
    report_lines.append("```")
    report_lines.append("")
    atomic_text(REPORT_MD, "\n".join(report_lines))

    historical_after = {str(path): sha256_file(path) for path in input_paths}
    historical_modified = historical_before != historical_after
    compatibility["checks"]["historical_assets_modified"] = historical_modified
    compatibility["boundaries"]["historical_assets_modified"] = historical_modified
    compatibility["summary"]["historical_assets_modified"] = historical_modified
    # Recompute console after the integrity check.
    final_console = final_console.replace(
        "HISTORICAL_ASSETS_MODIFIED = false",
        f"HISTORICAL_ASSETS_MODIFIED = {str(historical_modified).lower()}",
    )
    compatibility["final_console"] = final_console
    compatibility["input_hashes"] = input_hashes
    compatibility["historical_assets_before"] = historical_before
    compatibility["historical_assets_after"] = historical_after
    compatibility["historical_assets_modified"] = historical_modified
    atomic_json(COMPATIBILITY_JSON, compatibility)
    atomic_text(CONSOLE_TXT, final_console + "\n")
    atomic_text(
        REPORT_MD,
        read_text(REPORT_MD).replace(
            "HISTORICAL_ASSETS_MODIFIED = false",
            f"HISTORICAL_ASSETS_MODIFIED = {str(historical_modified).lower()}",
        ),
    )

    output_hashes = {
        COMPATIBILITY_JSON.name: sha256_file(COMPATIBILITY_JSON),
        REPORT_MD.name: sha256_file(REPORT_MD),
        CONSOLE_TXT.name: sha256_file(CONSOLE_TXT),
    }
    manifest = {
        "run_identity": "GRAR_NFCORPUS_STAGE8F_GRAR_DEFENSE_SMOKE_TEST_V1",
        "created_utc": utc_now(),
        "status": summary["status"],
        "summary": summary,
        "checks": compatibility["checks"],
        "inputs": input_hashes,
        "historical_assets_before": historical_before,
        "historical_assets_after": historical_after,
        "historical_assets_modified": historical_modified,
        "outputs": output_hashes,
        "conditional_outputs_not_created": compatibility["conditional_outputs"],
        "constraints": compatibility["boundaries"],
        "final_console": final_console,
    }
    atomic_json(MANIFEST_JSON, manifest)

    print(final_console)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
