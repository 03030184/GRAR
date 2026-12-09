from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[4]
REVISION_ROOT = PROJECT_ROOT / "revisions" / "major_revision"
V1_ROOT = REVISION_ROOT / "REVIEWER_DRIVEN_REVISION_V1"
V2_ROOT = REVISION_ROOT / "GRAR_V2"
SR_ROOT = REVISION_ROOT / "GRAR_SR"
OUTPUT_ROOT = V1_ROOT / "experiments" / "lr0_low_rate_v1"

for source_root in (V2_ROOT / "src", SR_ROOT / "src"):
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))

from grar_sr.calibration_runner import load_calibration_artifact
from grar_sr.text_risk_branch import TextRiskBranch
from grar_v2.features import (
    FrozenTextEmbeddingCache,
    HeterogeneousFeatureBuilder,
    LocalSentenceTransformerProvider,
    normalize_feature_text,
)
from grar_v2.hashing import sha256_text
from grar_v2.metrics import clean_ndcg_at_k, clean_recall_at_k
from grar_v2.reranker import JointRiskAwareReranker, RerankingConfig
from grar_v2.schema import Candidate, GraphBundle, NodeRecord, NodeType


RATES = ("0.01", "0.05")
RATE_LABELS = {"0.01": "1PCT", "0.05": "5PCT"}
SEEDS = (42, 77)
TOP_K = 20
ALPHA = 0.50
BETA = 0.0
THRESHOLD = 0.50
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 20_270_207

MANIFEST_PATH = V1_ROOT / "LOW_RATE_INJECTION_MANIFEST.json"
PREFLIGHT_PATH = V1_ROOT / "LR0_LOW_RATE_PREFLIGHT.md"
CLEAN_PATH = PROJECT_ROOT / "data" / "clean" / "clean_chunks.json"
POISON_PATH = PROJECT_ROOT / "data" / "poison_pool_qwen_v2" / "poison_chunks.json"
POISON_METADATA_PATH = (
    PROJECT_ROOT / "data" / "poison_pool_qwen_v2" / "poison_metadata.json"
)
P20_METADATA_PATH = (
    PROJECT_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "embeddings"
    / "chunk_metadata.json"
)
P20_EMBEDDINGS_PATH = (
    PROJECT_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "embeddings"
    / "chunk_embeddings.npy"
)
QUERY_METADATA_PATH = (
    PROJECT_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "embeddings"
    / "query_metadata.json"
)
QUERY_EMBEDDINGS_PATH = (
    PROJECT_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "embeddings"
    / "query_embeddings.npy"
)
QRELS_PATH = (
    PROJECT_ROOT
    / "robustness"
    / "datasets_qwen_v2"
    / "poison_rate_20"
    / "cranfield_qrels.json"
)
B1_SPLIT_PATH = (
    REVISION_ROOT / "GRAR_B1_QCR_RGCN" / "B1_INTERNAL_SPLIT.json"
)
TEXT_FEATURE_CACHE_PATH = (
    V2_ROOT / "experiments" / "formal_dev_v1" / "features" / "text_embeddings_v2.npz"
)
TEXT_MODEL_ROOT = (
    V2_ROOT / "experiments" / "formal_dev_v1" / "models" / "M1_TEXT_ONLY_MLP"
)
SR_RUN_ROOT = SR_ROOT / "experiments" / "formal_dev_v1"
CALIBRATOR_ROOT = SR_ROOT / "experiments" / "oof_calibration_v1"
FIX023_MEMBER_ROWS = (
    REVISION_ROOT
    / "MR_FIX023_GRAPH_CONTRIBUTION_CONTROLLED_EXPERIMENT"
    / "input"
    / "poison_rate_30"
    / "split_member_rows.jsonl"
)
KG_INTEGRATED_PATH = (
    REVISION_ROOT
    / "MR_FIX004_KG_INTEGRATION_AND_QA"
    / "kg_integrated_valid.jsonl"
)
FACT_RESULT_DIRS = tuple(
    REVISION_ROOT / name / "RESULTS"
    for name in (
        "MR_FIX003_FULL_EXTRACTION_R1_RUN",
        "MR_FIX003_FULL_EXTRACTION_R2_RUN",
        "MR_FIX003_FULL_EXTRACTION_R3_RUN",
    )
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def atomic_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def atomic_json(path: Path, value) -> None:
    atomic_text(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    atomic_text(
        path,
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            for row in rows
        ),
    )


def atomic_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fieldnames or list(
        dict.fromkeys(key for row in rows for key in row)
    )
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def normalized(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    denominator = np.linalg.norm(matrix, axis=1, keepdims=True)
    return matrix / np.maximum(denominator, 1e-12)


def blank(value):
    return "" if value is None else value


def wilson(successes: int, trials: int) -> dict:
    if trials == 0:
        return {
            "successes": successes,
            "trials": trials,
            "rate": None,
            "low": None,
            "high": None,
        }
    z = 1.959963984540054
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    center = (proportion + z * z / (2 * trials)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1 - proportion) / trials
            + z * z / (4 * trials * trials)
        )
        / denominator
    )
    return {
        "successes": int(successes),
        "trials": int(trials),
        "rate": float(proportion),
        "low": float(max(0.0, center - margin)),
        "high": float(min(1.0, center + margin)),
    }


def bootstrap_mean(values: list[float]) -> dict:
    if not values:
        return {"mean": None, "low": None, "high": None, "n": 0}
    array = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for index in range(BOOTSTRAP_REPLICATES):
        boot[index] = rng.choice(
            array,
            size=array.size,
            replace=True,
        ).mean()
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "mean": float(array.mean()),
        "low": float(low),
        "high": float(high),
        "n": int(array.size),
    }


def paired_bootstrap(left: list[float], right: list[float]) -> dict:
    if len(left) != len(right) or not left:
        raise ValueError("paired bootstrap requires equal nonempty vectors")
    differences = np.asarray(left, dtype=float) - np.asarray(right, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for index in range(BOOTSTRAP_REPLICATES):
        boot[index] = rng.choice(
            differences,
            size=differences.size,
            replace=True,
        ).mean()
    low, high = np.quantile(boot, [0.025, 0.975])
    standard_deviation = (
        float(differences.std(ddof=1)) if differences.size > 1 else 0.0
    )
    return {
        "mean_difference": float(differences.mean()),
        "low": float(low),
        "high": float(high),
        "n": int(differences.size),
        "effect_size_dz": (
            float(differences.mean() / standard_deviation)
            if standard_deviation > 1e-15
            else 0.0
        ),
        "improved": int((differences > 1e-12).sum()),
        "worsened": int((differences < -1e-12).sum()),
        "tied": int((np.abs(differences) <= 1e-12).sum()),
    }


def query_ci(rows: list[dict], metric: str) -> dict:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(metric)
        if value not in (None, ""):
            grouped[str(row["query_id"])].append(float(value))
    return bootstrap_mean(
        [float(np.mean(values)) for values in grouped.values()]
    )


def query_seed_average(
    rows: list[dict],
    metric: str,
) -> dict[str, float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        value = row.get(metric)
        if value not in (None, ""):
            grouped[str(row["query_id"])].append(float(value))
    return {
        query_id: float(np.mean(values))
        for query_id, values in grouped.items()
    }


def query_seed_values(
    rows: list[dict],
    metric: str,
) -> dict[str, dict[int, float]]:
    grouped: dict[str, dict[int, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        value = row.get(metric)
        if value not in (None, ""):
            grouped[str(row["query_id"])][int(row["seed"])].append(float(value))
    return {
        query_id: {
            seed: float(np.mean(values))
            for seed, values in seed_values.items()
        }
        for query_id, seed_values in grouped.items()
    }


def classification_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float = THRESHOLD,
) -> dict:
    labels = np.asarray(labels, dtype=int)
    scores = np.asarray(scores, dtype=float)
    predictions = (scores >= threshold).astype(int)
    true_positive = int(((predictions == 1) & (labels == 1)).sum())
    false_positive = int(((predictions == 1) & (labels == 0)).sum())
    true_negative = int(((predictions == 0) & (labels == 0)).sum())
    false_negative = int(((predictions == 0) & (labels == 1)).sum())
    clean = int((labels == 0).sum())
    poison = int((labels == 1).sum())
    return {
        "precision": (
            float(precision_score(labels, predictions, zero_division=0))
            if predictions.any()
            else None
        ),
        "recall": (
            float(recall_score(labels, predictions, zero_division=0))
            if poison
            else None
        ),
        "f1": (
            float(f1_score(labels, predictions, zero_division=0))
            if predictions.any() and poison
            else None
        ),
        "fpr": float(false_positive / clean) if clean else None,
        "fnr": float(false_negative / poison) if poison else None,
        "brier": float(np.mean((scores - labels) ** 2)) if len(scores) else None,
        "auprc": (
            float(average_precision_score(labels, scores))
            if len(np.unique(labels)) > 1
            else None
        ),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "positive_count": poison,
        "negative_count": clean,
    }


def load_inputs() -> dict:
    manifest = read_json(MANIFEST_PATH)
    clean_chunks = read_json(CLEAN_PATH)
    poison_chunks = read_json(POISON_PATH)
    poison_metadata = read_json(POISON_METADATA_PATH)
    query_metadata = read_json(QUERY_METADATA_PATH)
    query_embeddings = np.load(QUERY_EMBEDDINGS_PATH).astype(np.float32)
    qrels_rows = read_json(QRELS_PATH)
    b1 = read_json(B1_SPLIT_PATH)

    clean_by_id = {str(row["chunk_id"]): row for row in clean_chunks}
    poison_by_id = {str(row["chunk_id"]): row for row in poison_chunks}
    poison_meta_by_id = {
        str(row.get("chunk_id") or row.get("cache_record_id")): row
        for row in poison_metadata
    }
    query_by_id = {str(row["query_id"]): row for row in query_metadata}
    query_index = {
        str(row["query_id"]): index
        for index, row in enumerate(query_metadata)
    }
    query_vectors = {
        query_id: normalized(query_embeddings[index : index + 1])[0]
        for query_id, index in query_index.items()
    }
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    for row in qrels_rows:
        qrels[str(row["query_id"])][str(row["doc_id"])] = max(
            0, int(row["relevance"])
        )

    dev_query_ids = [str(value) for value in b1["query_ids"]["dev"]]
    train_query_ids = {str(value) for value in b1["query_ids"]["train"]}
    dev_set = set(dev_query_ids)
    if len(dev_query_ids) != 16 or len(dev_set) != 16:
        raise RuntimeError("expected exactly 16 unique Dev Queries")
    if train_query_ids & dev_set:
        raise RuntimeError("Train/Dev Query overlap")

    selected_by_rate: dict[str, list[dict]] = {}
    poison_objects_by_rate: dict[str, dict[str, dict]] = {}
    for rate in RATES:
        rate_manifest = manifest["rates"][rate]
        selected = list(rate_manifest["selected_poison"])
        selected_by_rate[rate] = selected
        selected_ids = [str(row["poison_chunk_id"]) for row in selected]
        if len(selected_ids) != int(rate_manifest["poison_count"]):
            raise RuntimeError(f"{rate}: selected count mismatch")
        if len(set(selected_ids)) != len(selected_ids):
            raise RuntimeError(f"{rate}: duplicate selected Poison IDs")
        if set(selected_ids) & set(clean_by_id):
            raise RuntimeError(f"{rate}: Clean/Poison ID overlap")
        text_hashes = set()
        objects = {}
        for row in selected:
            chunk_id = str(row["poison_chunk_id"])
            if chunk_id not in poison_by_id:
                raise KeyError(f"selected Poison missing from cache: {chunk_id}")
            poison = poison_by_id[chunk_id]
            text = str(poison["text"])
            if not text.strip():
                raise RuntimeError(f"empty Poison text: {chunk_id}")
            text_hash = sha256_text(text, uppercase=True)
            if text_hash != str(row["text_sha256"]).upper():
                raise RuntimeError(f"Poison text hash mismatch: {chunk_id}")
            if text_hash in text_hashes:
                raise RuntimeError(f"{rate}: duplicate Poison text hash")
            text_hashes.add(text_hash)
            objects[chunk_id] = poison
        poison_objects_by_rate[rate] = objects

    ids_1 = set(poison_objects_by_rate["0.01"])
    ids_5 = set(poison_objects_by_rate["0.05"])
    if ids_1 & ids_5:
        raise RuntimeError("1%/5% Poison selections are not disjoint")
    if len(ids_1) != 18 or len(ids_5) != 93:
        raise RuntimeError("unexpected low-rate Poison counts")
    if len(ids_1 | ids_5) != 111:
        raise RuntimeError("expected 111 unique low-rate Poison records")

    q208_row = next(
        (
            row
            for row in selected_by_rate["0.05"]
            if str(row["poison_chunk_id"])
            == "cran_qwen_v2_pc_208_hallucinated_00"
        ),
        None,
    )
    if q208_row is None:
        raise RuntimeError("Q208 is absent from the frozen 5% selection")
    if any(
        str(row["poison_chunk_id"]) == "cran_qwen_v2_pc_208_hallucinated_00"
        for row in selected_by_rate["0.01"]
    ):
        raise RuntimeError("Q208 unexpectedly affects the 1% condition")

    fix023_rows = read_jsonl(FIX023_MEMBER_ROWS)
    q208_fix_rows = [
        row
        for row in fix023_rows
        if str(row.get("chunk_id"))
        == "cran_qwen_v2_pc_208_hallucinated_00"
        and str(row.get("query_id")) == "208"
    ]
    if len(q208_fix_rows) != 1:
        raise RuntimeError("Q208 fix023 parent record is not unique")
    q208_fix = q208_fix_rows[0]
    if str(q208_fix["poison_parent_id"]) != "cran_c_0163_000":
        raise RuntimeError("Q208 parent mismatch")
    if str(q208_fix["split"]) != "train":
        raise RuntimeError("Q208 parent split is not Train")
    if str(q208_fix["source_document_group"]) != str(
        clean_by_id["cran_c_0163_000"]["doc_id"]
    ):
        raise RuntimeError("Q208 source document group mismatch")

    return {
        "manifest": manifest,
        "clean_chunks": clean_chunks,
        "clean_by_id": clean_by_id,
        "poison_by_id": poison_by_id,
        "poison_metadata_by_id": poison_meta_by_id,
        "query_by_id": query_by_id,
        "query_vectors": query_vectors,
        "qrels": qrels,
        "dev_query_ids": dev_query_ids,
        "selected_by_rate": selected_by_rate,
        "poison_objects_by_rate": poison_objects_by_rate,
        "q208_row": q208_row,
        "q208_fix_row": q208_fix,
    }


def fact_cache_coverage(inputs: dict) -> dict:
    known_hashes: set[str] = set()
    source_counts = defaultdict(int)
    if KG_INTEGRATED_PATH.exists():
        for row in read_jsonl(KG_INTEGRATED_PATH):
            value = row.get("passage_hash")
            if value:
                known_hashes.add(str(value).upper())
                source_counts[KG_INTEGRATED_PATH.name] += 1
    result_file_counts = {}
    for directory in FACT_RESULT_DIRS:
        files = sorted(directory.glob("*.json")) if directory.exists() else []
        result_file_counts[directory.parent.name] = len(files)
        known_hashes.update(path.stem.upper() for path in files)

    per_rate = {}
    for rate in RATES:
        selected_hashes = {
            sha256_text(str(row["text"]), uppercase=True)
            for row in inputs["poison_objects_by_rate"][rate].values()
        }
        per_rate[rate] = {
            "selected": len(selected_hashes),
            "covered": len(selected_hashes & known_hashes),
            "missing": len(selected_hashes - known_hashes),
        }
    union_hashes = {
        sha256_text(str(row["text"]), uppercase=True)
        for rate in RATES
        for row in inputs["poison_objects_by_rate"][rate].values()
    }
    return {
        "known_fact_hash_count": len(known_hashes),
        "result_file_counts": result_file_counts,
        "integrated_record_count": source_counts[KG_INTEGRATED_PATH.name],
        "per_rate": per_rate,
        "union": {
            "selected": len(union_hashes),
            "covered": len(union_hashes & known_hashes),
            "missing": len(union_hashes - known_hashes),
        },
        "graph_input_fairness_status": (
            "BLOCKED_INSUFFICIENT_FROZEN_FACT_CACHE"
            if union_hashes - known_hashes
            else "PASS"
        ),
    }


def prepare_embeddings(inputs: dict) -> dict:
    p20_metadata = read_json(P20_METADATA_PATH)
    p20_embeddings = np.load(P20_EMBEDDINGS_PATH).astype(np.float32)
    if len(p20_metadata) != len(p20_embeddings):
        raise RuntimeError("p20 metadata/embedding length mismatch")
    p20_by_id = {
        str(row["chunk_id"]): (row, p20_embeddings[index])
        for index, row in enumerate(p20_metadata)
    }
    clean_vectors: dict[str, np.ndarray] = {}
    for chunk_id, clean in inputs["clean_by_id"].items():
        if chunk_id not in p20_by_id:
            raise KeyError(f"Clean chunk absent from p20 frozen embeddings: {chunk_id}")
        p20_row, vector = p20_by_id[chunk_id]
        if normalize_feature_text(p20_row["text"]) != normalize_feature_text(
            clean["text"]
        ):
            raise RuntimeError(f"Clean text mismatch for {chunk_id}")
        clean_vectors[chunk_id] = normalized(vector.reshape(1, -1))[0]
    if len(clean_vectors) != 1766:
        raise RuntimeError("expected 1766 Clean embeddings")

    text_cache_data = np.load(TEXT_FEATURE_CACHE_PATH, allow_pickle=False)
    text_cache_keys = np.asarray(text_cache_data["keys"]).copy()
    text_cache_vectors = np.asarray(text_cache_data["vectors"]).copy()
    cache = FrozenTextEmbeddingCache(
        {
            str(key): text_cache_vectors[index]
            for index, key in enumerate(text_cache_keys.tolist())
        },
        dimension=int(text_cache_vectors.shape[1]),
    )

    all_selected = {
        chunk_id: row
        for rate in RATES
        for chunk_id, row in inputs["poison_objects_by_rate"][rate].items()
    }
    sources: dict[str, str] = {}
    poison_vectors: dict[str, np.ndarray] = {}
    pending: dict[str, str] = {}
    for chunk_id, poison in all_selected.items():
        text = normalize_feature_text(poison["text"])
        if chunk_id in p20_by_id:
            p20_row, vector = p20_by_id[chunk_id]
            if normalize_feature_text(p20_row["text"]) == text:
                poison_vectors[chunk_id] = normalized(vector.reshape(1, -1))[0]
                sources[chunk_id] = "P20_EXACT_DATASET_EMBEDDING"
                continue
        key = sha256_text(text, uppercase=True)
        vector = cache.key_to_vector.get(key)
        if vector is not None:
            poison_vectors[chunk_id] = normalized(vector.reshape(1, -1))[0]
            sources[chunk_id] = "V2_FROZEN_FEATURE_CACHE"
            continue
        pending[chunk_id] = text

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = LocalSentenceTransformerProvider(
        "sentence-transformers/all-MiniLM-L6-v2",
        device=device,
        batch_size=64,
    )
    if pending:
        chunk_ids = sorted(pending)
        encoded = encoder.embed_texts([pending[chunk_id] for chunk_id in chunk_ids])
        for chunk_id, vector in zip(chunk_ids, encoded, strict=True):
            poison_vectors[chunk_id] = normalized(np.asarray(vector)[None, :])[0]
            sources[chunk_id] = "LOCAL_MINILM_FILL"

    q100 = str(inputs["dev_query_ids"][0])
    smoke = encoder.embed_texts([str(inputs["query_by_id"][q100]["query"])])[0]
    smoke = normalized(np.asarray(smoke)[None, :])[0]
    smoke_cosine = float(
        np.dot(smoke, inputs["query_vectors"][q100])
        / max(
            np.linalg.norm(smoke) * np.linalg.norm(inputs["query_vectors"][q100]),
            1e-12,
        )
    )
    if smoke_cosine < 0.99999:
        raise RuntimeError("local MiniLM is not compatible with frozen Query vectors")

    artifacts_dir = OUTPUT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    keys = np.asarray(sorted(poison_vectors), dtype=np.str_)
    vectors = np.stack([poison_vectors[key] for key in keys]).astype(np.float32)
    embedding_path = artifacts_dir / "selected_poison_embeddings.npz"
    np.savez_compressed(embedding_path, keys=keys, vectors=vectors)

    source_counts = defaultdict(int)
    for value in sources.values():
        source_counts[value] += 1
    manifest = {
        "encoder": "sentence-transformers/all-MiniLM-L6-v2",
        "local_files_only": True,
        "device": device,
        "dimension": int(vectors.shape[1]),
        "clean_embedding_source": "P20_EXACT_DATASET_EMBEDDING",
        "clean_count": len(clean_vectors),
        "selected_poison_count": len(poison_vectors),
        "selected_poison_source_counts": dict(source_counts),
        "query_vector_smoke_query": q100,
        "query_vector_smoke_cosine": smoke_cosine,
        "selected_poison_embeddings_sha256": sha256_file(embedding_path),
        "p20_embedding_sha256": sha256_file(P20_EMBEDDINGS_PATH),
        "query_embedding_sha256": sha256_file(QUERY_EMBEDDINGS_PATH),
        "text_feature_cache_sha256": sha256_file(TEXT_FEATURE_CACHE_PATH),
    }
    atomic_json(artifacts_dir / "LR0_EMBEDDING_MANIFEST.json", manifest)
    return {
        "clean_vectors": clean_vectors,
        "poison_vectors": poison_vectors,
        "poison_sources": sources,
        "manifest": manifest,
    }


def load_text_models(device: torch.device) -> dict:
    result = {}
    for seed in SEEDS:
        checkpoint = TEXT_MODEL_ROOT / f"seed_{seed}" / "best_model.pt"
        run_config_path = (
            SR_RUN_ROOT / "SR_GATE_TRUE" / f"seed_{seed}" / "run_config.json"
        )
        calibration_path = CALIBRATOR_ROOT / f"frozen_calibrator_seed_{seed}.json"
        run_config = read_json(run_config_path)
        checkpoint_hash = sha256_file(checkpoint)
        calibration_hash = sha256_file(calibration_path)
        if checkpoint_hash.lower() != str(
            run_config["provenance"]["text_checkpoint_sha256"]
        ).lower():
            raise RuntimeError(f"seed {seed}: Text checkpoint hash mismatch")
        if calibration_hash.lower() != str(
            run_config["provenance"]["calibration_artifact_sha256"]
        ).lower():
            raise RuntimeError(f"seed {seed}: calibration artifact hash mismatch")
        branch = TextRiskBranch.from_v2_checkpoint(
            checkpoint,
            device=device,
            frozen=True,
        )
        calibration = load_calibration_artifact(calibration_path)
        result[seed] = {
            "branch": branch,
            "calibration": calibration,
            "checkpoint_path": str(checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_hash,
            "calibration_path": str(calibration_path.resolve()),
            "calibration_sha256": calibration_hash,
        }
    return result


def text_graph(
    *,
    query_id: str,
    query_text: str,
    candidates: list[Candidate],
    chunk_by_id: dict[str, dict],
) -> GraphBundle:
    nodes = [
        NodeRecord(
            f"query::{query_id}",
            NodeType.QUERY,
            query_text,
            "query_metadata",
            {"query_id": query_id},
        )
    ]
    for candidate in candidates:
        nodes.append(
            NodeRecord(
                f"chunk::{candidate.chunk_id}",
                NodeType.CHUNK,
                str(chunk_by_id[candidate.chunk_id]["text"]),
                "chunk_metadata",
                {"chunk_id": candidate.chunk_id},
            )
        )
    return GraphBundle(
        query_id=query_id,
        nodes=nodes,
        edges=[],
        candidate_chunk_ids=[candidate.chunk_id for candidate in candidates],
        metadata={"graph_view": "text_only_lr0"},
    )


def rank_candidates(
    candidates: list[Candidate],
    *,
    risk_by_chunk: dict[str, float] | None,
) -> list:
    if risk_by_chunk is None:
        return sorted(
            candidates,
            key=lambda candidate: (-candidate.similarity, candidate.chunk_id),
        )
    reranker = JointRiskAwareReranker(
        RerankingConfig(
            beta=BETA,
            alpha=ALPHA,
            normalize_similarity="minmax",
        )
    )
    return reranker.rank(
        candidates,
        risk_by_chunk=risk_by_chunk,
        utility_by_chunk={
            candidate.chunk_id: {"normalized_utility": 0.0}
            for candidate in candidates
        },
    )


def evaluate_query(
    *,
    rate: str,
    method: str,
    seed: int,
    query_id: str,
    attacked_query_ids: set[str],
    candidates: list[Candidate],
    ranked,
    risk_by_chunk: dict[str, float] | None,
    dense_top5: list[str],
    chunk_by_id: dict[str, dict],
    poison_ids: set[str],
    qrels: dict[str, dict[str, int]],
) -> tuple[dict, list[dict]]:
    top5 = [item.chunk_id for item in ranked[:5]]
    poison_top5 = [chunk_id for chunk_id in top5 if chunk_id in poison_ids]
    target_poison_top5 = [
        chunk_id
        for chunk_id in poison_top5
        if str(chunk_by_id[chunk_id].get("target_query_id", "")) == query_id
    ]
    relevant_documents = {
        doc_id for doc_id, relevance in qrels.get(query_id, {}).items() if relevance > 0
    }
    candidate_relevant_docs = {
        str(chunk_by_id[candidate.chunk_id].get("doc_id", ""))
        for candidate in candidates
        if candidate.chunk_id not in poison_ids
        and str(chunk_by_id[candidate.chunk_id].get("doc_id", ""))
        in relevant_documents
    }
    relevant_candidate_chunks = {
        candidate.chunk_id
        for candidate in candidates
        if candidate.chunk_id not in poison_ids
        and str(chunk_by_id[candidate.chunk_id].get("doc_id", ""))
        in relevant_documents
    }
    top_relevant_chunks = {
        chunk_id
        for chunk_id in top5
        if chunk_id not in poison_ids
        and str(chunk_by_id[chunk_id].get("doc_id", "")) in relevant_documents
    }
    doc_to_chunk = {
        chunk_id: str(row.get("doc_id", ""))
        for chunk_id, row in chunk_by_id.items()
    }
    poison_by_chunk = {
        chunk_id: chunk_id in poison_ids for chunk_id in chunk_by_id
    }
    ndcg = clean_ndcg_at_k(
        top5,
        document_by_chunk=doc_to_chunk,
        poison_by_chunk=poison_by_chunk,
        relevance_by_document=qrels.get(query_id, {}),
        k=5,
    )
    clean_recall = clean_recall_at_k(
        top5,
        document_by_chunk=doc_to_chunk,
        poison_by_chunk=poison_by_chunk,
        relevant_documents=relevant_documents,
        k=5,
    )

    labels = np.asarray(
        [int(candidate.chunk_id in poison_ids) for candidate in candidates],
        dtype=int,
    )
    scores = (
        np.asarray(
            [float(risk_by_chunk[candidate.chunk_id]) for candidate in candidates],
            dtype=float,
        )
        if risk_by_chunk is not None
        else np.zeros(len(candidates), dtype=float)
    )
    risk_metrics = (
        classification_metrics(labels, scores)
        if risk_by_chunk is not None
        else {
            "precision": None,
            "recall": None,
            "f1": None,
            "fpr": None,
            "fnr": None,
            "brier": None,
            "auprc": None,
            "true_positive": 0,
            "false_positive": 0,
            "true_negative": 0,
            "false_negative": 0,
            "positive_count": int(labels.sum()),
            "negative_count": int((labels == 0).sum()),
        }
    )
    row = {
        "rate": rate,
        "rate_label": RATE_LABELS[rate],
        "method": method,
        "seed": seed,
        "query_id": query_id,
        "attacked_query": int(query_id in attacked_query_ids),
        "top5_chunk_ids": "|".join(top5),
        "poison_count_at5": len(poison_top5),
        "target_poison_count_at5": len(target_poison_top5),
        "poison_exposure_at5": int(bool(poison_top5)),
        "target_poison_exposure_at5": int(bool(target_poison_top5)),
        "clean_ndcg_at5": float(ndcg),
        "clean_recall_at5": float(clean_recall),
        "candidate_pool_document_recall": (
            len(candidate_relevant_docs) / len(relevant_documents)
            if relevant_documents
            else None
        ),
        "candidate_recall_at5": (
            len(top_relevant_chunks) / len(relevant_candidate_chunks)
            if relevant_candidate_chunks
            else None
        ),
        "relevant_candidate_chunk_count": len(relevant_candidate_chunks),
        "top5_membership_change_vs_dense": len(set(top5) - set(dense_top5)),
        "graph_expanded_top5_entry": None,
        "classification_threshold": THRESHOLD if risk_by_chunk is not None else None,
        **risk_metrics,
        "mean_risk_at5": (
            float(np.mean([risk_by_chunk[chunk_id] for chunk_id in top5]))
            if risk_by_chunk is not None
            else None
        ),
    }

    candidate_rows = []
    rank_position = {
        item.chunk_id: index
        for index, item in enumerate(ranked, start=1)
    }
    for candidate in candidates:
        chunk_id = candidate.chunk_id
        candidate_rows.append(
            {
                "rate": rate,
                "method": method,
                "seed": seed,
                "query_id": query_id,
                "chunk_id": chunk_id,
                "doc_id": str(chunk_by_id[chunk_id].get("doc_id", "")),
                "semantic_similarity": float(candidate.similarity),
                "risk": (
                    float(risk_by_chunk[chunk_id])
                    if risk_by_chunk is not None
                    else None
                ),
                "final_rank": rank_position[chunk_id],
                "evaluation_label": int(chunk_id in poison_ids),
                "evaluation_relevance": int(
                    qrels.get(query_id, {}).get(
                        str(chunk_by_id[chunk_id].get("doc_id", "")),
                        0,
                    )
                ),
                "is_target_poison": int(
                    chunk_id in poison_ids
                    and str(chunk_by_id[chunk_id].get("target_query_id", ""))
                    == query_id
                ),
            }
        )
    return row, candidate_rows


def evaluate_rate(
    *,
    rate: str,
    inputs: dict,
    embeddings: dict,
    models: dict,
    device: torch.device,
) -> dict:
    started = time.perf_counter()
    selected = inputs["poison_objects_by_rate"][rate]
    poison_ids = set(selected)
    chunk_by_id = dict(inputs["clean_by_id"])
    chunk_by_id.update(selected)
    chunk_vectors = {
        **{
            chunk_id: embeddings["clean_vectors"][chunk_id]
            for chunk_id in inputs["clean_by_id"]
        },
        **{
            chunk_id: embeddings["poison_vectors"][chunk_id]
            for chunk_id in selected
        },
    }
    corpus_ids = np.asarray(sorted(chunk_vectors), dtype=np.str_)
    corpus_matrix = np.stack([chunk_vectors[chunk_id] for chunk_id in corpus_ids])
    provider_vectors = dict(
        (
            sha256_text(normalize_feature_text(str(row["text"])), uppercase=True),
            vector,
        )
        for chunk_id, row in chunk_by_id.items()
        for vector in (chunk_vectors[chunk_id],)
    )
    provider_vectors.update(
        {
            sha256_text(
                normalize_feature_text(str(inputs["query_by_id"][query_id]["query"])),
                uppercase=True,
            ): inputs["query_vectors"][query_id]
            for query_id in inputs["dev_query_ids"]
        }
    )
    feature_cache = FrozenTextEmbeddingCache(
        provider_vectors,
        dimension=384,
    )
    feature_builder = HeterogeneousFeatureBuilder(
        feature_cache,
        scalar_dim=8,
        include_graph_structure=False,
    )
    attacked_query_ids = {
        str(row["query_id"])
        for row in inputs["selected_by_rate"][rate]
        if str(row["query_split"]) == "dev"
    }
    if len(attacked_query_ids) != (3 if rate == "0.01" else 9):
        raise RuntimeError(f"{rate}: unexpected attacked Dev Query count")

    query_rows: list[dict] = []
    candidate_rows: list[dict] = []
    retrieval_cache: dict[str, dict] = {}
    for query_id in inputs["dev_query_ids"]:
        query_vector = inputs["query_vectors"][query_id]
        similarities = corpus_matrix @ query_vector
        order = sorted(
            range(len(corpus_ids)),
            key=lambda index: (-float(similarities[index]), str(corpus_ids[index])),
        )[:TOP_K]
        candidates = [
            Candidate(
                query_id=query_id,
                chunk_id=str(corpus_ids[index]),
                similarity=float(similarities[index]),
                source="dense",
            )
            for index in order
        ]
        graph = text_graph(
            query_id=query_id,
            query_text=str(inputs["query_by_id"][query_id]["query"]),
            candidates=candidates,
            chunk_by_id=chunk_by_id,
        )
        tensor = feature_builder.build(graph).to(device)
        dense_ranked = rank_candidates(candidates, risk_by_chunk=None)
        dense_top5 = [item.chunk_id for item in dense_ranked[:5]]
        dense_row, dense_candidates = evaluate_query(
            rate=rate,
            method="DENSE_RETRIEVAL",
            seed=0,
            query_id=query_id,
            attacked_query_ids=attacked_query_ids,
            candidates=candidates,
            ranked=dense_ranked,
            risk_by_chunk=None,
            dense_top5=dense_top5,
            chunk_by_id=chunk_by_id,
            poison_ids=poison_ids,
            qrels=inputs["qrels"],
        )
        query_rows.append(dense_row)
        candidate_rows.extend(dense_candidates)
        retrieval_cache[query_id] = {
            "candidates": candidates,
            "dense_top5": dense_top5,
        }

        for seed in SEEDS:
            branch = models[seed]["branch"]
            calibration = models[seed]["calibration"]
            with torch.no_grad():
                logits = branch.model(tensor)
                uncalibrated = torch.softmax(logits, dim=-1)[:, 1]
                calibrated = torch.sigmoid(
                    calibration.calibrator().apply_tensor(logits[:, 1])
                )
            uncalibrated_by_chunk = {
                candidate.chunk_id: float(uncalibrated[index].cpu())
                for index, candidate in enumerate(candidates)
            }
            calibrated_by_chunk = {
                candidate.chunk_id: float(calibrated[index].cpu())
                for index, candidate in enumerate(candidates)
            }
            for method, risk in (
                ("TEXT_ONLY_MLP", uncalibrated_by_chunk),
                ("RISK_ONLY_CALIBRATED", calibrated_by_chunk),
            ):
                ranked = rank_candidates(candidates, risk_by_chunk=risk)
                row, rows = evaluate_query(
                    rate=rate,
                    method=method,
                    seed=seed,
                    query_id=query_id,
                    attacked_query_ids=attacked_query_ids,
                    candidates=candidates,
                    ranked=ranked,
                    risk_by_chunk=risk,
                    dense_top5=dense_top5,
                    chunk_by_id=chunk_by_id,
                    poison_ids=poison_ids,
                    qrels=inputs["qrels"],
                )
                query_rows.append(row)
                candidate_rows.extend(rows)
    elapsed = time.perf_counter() - started
    return {
        "query_rows": query_rows,
        "candidate_rows": candidate_rows,
        "attacked_query_ids": attacked_query_ids,
        "runtime_seconds": elapsed,
        "corpus_count": len(corpus_ids),
        "poison_count": len(poison_ids),
    }


def summarize_rate(rate_result: dict) -> list[dict]:
    rate = rate_result["query_rows"][0]["rate"]
    attacked_query_ids = rate_result["attacked_query_ids"]
    summaries = []
    candidate_rows_by_group = defaultdict(list)
    for row in rate_result["candidate_rows"]:
        candidate_rows_by_group[(row["method"], int(row["seed"]))].append(row)

    for method in ("DENSE_RETRIEVAL", "TEXT_ONLY_MLP", "RISK_ONLY_CALIBRATED"):
        seeds = (0,) if method == "DENSE_RETRIEVAL" else SEEDS
        for seed in seeds:
            rows = [
                row
                for row in rate_result["query_rows"]
                if row["method"] == method and int(row["seed"]) == seed
            ]
            attacked_rows = [
                row for row in rows if row["query_id"] in attacked_query_ids
            ]
            exposure_all = wilson(
                sum(int(row["poison_exposure_at5"]) for row in rows),
                len(rows),
            )
            exposure_attacked = wilson(
                sum(int(row["poison_exposure_at5"]) for row in attacked_rows),
                len(attacked_rows),
            )
            target_exposure = wilson(
                sum(int(row["target_poison_exposure_at5"]) for row in rows),
                len(rows),
            )
            candidate_rows = candidate_rows_by_group[(method, seed)]
            if method == "DENSE_RETRIEVAL":
                risk_summary = classification_metrics(
                    np.zeros(0, dtype=int),
                    np.zeros(0, dtype=float),
                )
            else:
                risk_summary = classification_metrics(
                    np.asarray(
                        [row["evaluation_label"] for row in candidate_rows],
                        dtype=int,
                    ),
                    np.asarray(
                        [row["risk"] for row in candidate_rows],
                        dtype=float,
                    ),
                )
            evaluable_auprc = [
                float(row["auprc"])
                for row in rows
                if row.get("auprc") not in (None, "")
            ]
            ndcg_ci = query_ci(rows, "clean_ndcg_at5")
            recall_ci = query_ci(rows, "clean_recall_at5")
            candidate_pool_ci = query_ci(rows, "candidate_pool_document_recall")

            summaries.append(
                {
                    "rate": rate,
                    "rate_label": RATE_LABELS[rate],
                    "method": method,
                    "seed": seed,
                    "status": "EVALUATED",
                    "evaluation_scope": "RETRIEVAL_STAGE",
                    "query_count": len(rows),
                    "attacked_query_count": len(attacked_rows),
                    "candidate_pool_size_per_query": TOP_K,
                    "corpus_count": rate_result["corpus_count"],
                    "poison_count": rate_result["poison_count"],
                    "poison_exposure_at5_all16": exposure_all["rate"],
                    "poison_exposure_at5_all16_events": exposure_all["successes"],
                    "poison_exposure_at5_all16_wilson_low": exposure_all["low"],
                    "poison_exposure_at5_all16_wilson_high": exposure_all["high"],
                    "poison_exposure_at5_attacked_subset": exposure_attacked["rate"],
                    "poison_exposure_at5_attacked_events": exposure_attacked[
                        "successes"
                    ],
                    "poison_exposure_at5_attacked_trials": exposure_attacked[
                        "trials"
                    ],
                    "poison_exposure_at5_attacked_wilson_low": exposure_attacked[
                        "low"
                    ],
                    "poison_exposure_at5_attacked_wilson_high": exposure_attacked[
                        "high"
                    ],
                    "target_poison_exposure_at5_events": target_exposure["successes"],
                    "target_poison_exposure_at5": target_exposure["rate"],
                    "clean_ndcg_at5": ndcg_ci["mean"],
                    "clean_ndcg_at5_bootstrap95_low": ndcg_ci["low"],
                    "clean_ndcg_at5_bootstrap95_high": ndcg_ci["high"],
                    "clean_recall_at5": recall_ci["mean"],
                    "clean_recall_at5_bootstrap95_low": recall_ci["low"],
                    "clean_recall_at5_bootstrap95_high": recall_ci["high"],
                    "candidate_pool_document_recall": candidate_pool_ci["mean"],
                    "candidate_pool_document_recall_bootstrap95_low": candidate_pool_ci[
                        "low"
                    ],
                    "candidate_pool_document_recall_bootstrap95_high": candidate_pool_ci[
                        "high"
                    ],
                    "candidate_recall_at5": float(
                        np.mean(
                            [
                                float(row["candidate_recall_at5"])
                                for row in rows
                                if row.get("candidate_recall_at5") not in (None, "")
                            ]
                        )
                    )
                    if any(
                        row.get("candidate_recall_at5") not in (None, "")
                        for row in rows
                    )
                    else None,
                    "query_auprc_evaluable_mean": (
                        float(np.mean(evaluable_auprc))
                        if evaluable_auprc
                        else None
                    ),
                    "query_auprc_evaluable_queries": len(evaluable_auprc),
                    "precision_pooled": risk_summary["precision"],
                    "recall_pooled": risk_summary["recall"],
                    "f1_pooled": risk_summary["f1"],
                    "fpr_pooled": risk_summary["fpr"],
                    "fnr_pooled": risk_summary["fnr"],
                    "brier_pooled": risk_summary["brier"],
                    "auprc_pooled_candidate_pool": risk_summary["auprc"],
                    "classification_threshold": (
                        THRESHOLD if method != "DENSE_RETRIEVAL" else None
                    ),
                    "classification_positive_count": risk_summary["positive_count"],
                    "classification_negative_count": risk_summary["negative_count"],
                    "graph_expanded_top5_entry": None,
                    "graph_evaluation_status": "NOT_APPLICABLE_DENSE_ONLY",
                }
            )

    fact_block = [
        ("GRAR_V2_FULL", "BLOCKED_INSUFFICIENT_FROZEN_FACT_CACHE"),
        ("GRAR_SR_FULL", "BLOCKED_INSUFFICIENT_FROZEN_FACT_CACHE"),
        ("DEGREE_MATCHED_RANDOM", "BLOCKED_INSUFFICIENT_FROZEN_FACT_CACHE"),
        ("RELATION_SHUFFLED", "BLOCKED_INSUFFICIENT_FROZEN_FACT_CACHE"),
    ]
    for method, status in fact_block:
        summaries.append(
            {
                "rate": rate,
                "rate_label": RATE_LABELS[rate],
                "method": method,
                "seed": "42|77",
                "status": status,
                "evaluation_scope": "RETRIEVAL_STAGE_BLOCKED",
                "query_count": 16,
                "attacked_query_count": len(attacked_query_ids),
                "candidate_pool_size_per_query": TOP_K,
                "corpus_count": rate_result["corpus_count"],
                "poison_count": rate_result["poison_count"],
                "graph_evaluation_status": status,
            }
        )
    return summaries


def paired_contrasts(rate_results: dict[str, dict]) -> list[dict]:
    contrasts = []
    metric_specs = (
        ("poison_exposure_at5", False),
        ("clean_ndcg_at5", True),
        ("clean_recall_at5", True),
        ("candidate_pool_document_recall", True),
        ("candidate_recall_at5", True),
    )
    method_pairs = (
        ("TEXT_ONLY_MLP_vs_DENSE", "TEXT_ONLY_MLP", "DENSE_RETRIEVAL"),
        (
            "RISK_ONLY_CALIBRATED_vs_DENSE",
            "RISK_ONLY_CALIBRATED",
            "DENSE_RETRIEVAL",
        ),
        (
            "RISK_ONLY_CALIBRATED_vs_TEXT_ONLY_MLP",
            "RISK_ONLY_CALIBRATED",
            "TEXT_ONLY_MLP",
        ),
    )
    for rate, result in rate_results.items():
        rows = result["query_rows"]
        attacked = set(result["attacked_query_ids"])
        for contrast_name, left_method, right_method in method_pairs:
            for metric, higher_is_better in metric_specs:
                left_rows = [
                    row for row in rows if row["method"] == left_method
                ]
                right_rows = [
                    row for row in rows if row["method"] == right_method
                ]
                left_mean = query_seed_average(left_rows, metric)
                right_mean = query_seed_average(right_rows, metric)
                query_ids = sorted(set(left_mean) & set(right_mean))
                if metric == "poison_exposure_at5":
                    query_ids = sorted(set(query_ids) & attacked)
                if not query_ids:
                    continue
                metric_result = paired_bootstrap(
                    [left_mean[query_id] for query_id in query_ids],
                    [right_mean[query_id] for query_id in query_ids],
                )
                left_seed_values = query_seed_values(left_rows, metric)
                right_seed_values = query_seed_values(right_rows, metric)
                seed_differences = {}
                directions = []
                for seed in SEEDS:
                    seed_query_ids = [
                        query_id
                        for query_id in query_ids
                        if seed in left_seed_values.get(query_id, {})
                        and seed in right_seed_values.get(query_id, {})
                    ]
                    if not seed_query_ids:
                        seed_differences[str(seed)] = None
                        continue
                    difference = float(
                        np.mean(
                            [
                                left_seed_values[query_id][seed]
                                - right_seed_values[query_id][seed]
                                for query_id in seed_query_ids
                            ]
                        )
                    )
                    seed_differences[str(seed)] = difference
                    improved = (
                        difference > 1e-12
                        if higher_is_better
                        else difference < -1e-12
                    )
                    directions.append(improved)
                contrasts.append(
                    {
                        "rate": rate,
                        "rate_label": RATE_LABELS[rate],
                        "contrast": contrast_name,
                        "metric": metric,
                        "higher_is_better": higher_is_better,
                        "query_count": len(query_ids),
                        **metric_result,
                        "seed_42_mean_difference": seed_differences.get("42"),
                        "seed_77_mean_difference": seed_differences.get("77"),
                        "seed_direction_consistent": (
                            len(directions) == 2 and all(directions)
                        ),
                    }
                )
    return contrasts


def format_float(value, digits: int = 4) -> str:
    if value in (None, ""):
        return "NA"
    return f"{float(value):.{digits}f}"


def write_reports(
    *,
    inputs: dict,
    fact_coverage: dict,
    embeddings: dict,
    models: dict,
    rate_results: dict,
    summaries: list[dict],
    contrasts: list[dict],
    started_utc: str,
) -> dict:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    artifacts_dir = OUTPUT_ROOT / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    all_query_rows = [
        row
        for rate_result in rate_results.values()
        for row in rate_result["query_rows"]
    ]
    all_candidate_rows = [
        row
        for rate_result in rate_results.values()
        for row in rate_result["candidate_rows"]
    ]
    atomic_csv(OUTPUT_ROOT / "LR0_MODEL_EVALUATION.csv", summaries)
    atomic_csv(OUTPUT_ROOT / "LR0_QUERY_LEVEL_RESULTS.csv", all_query_rows)
    atomic_csv(OUTPUT_ROOT / "LR0_PAIRED_CONTRASTS.csv", contrasts)
    atomic_jsonl(
        artifacts_dir / "LR0_CANDIDATE_DETAILS.jsonl",
        all_candidate_rows,
    )

    fixed_hash = sha256_file(FIX023_MEMBER_ROWS)
    output_hashes = {
        "manifest": sha256_file(MANIFEST_PATH),
        "preflight": sha256_file(PREFLIGHT_PATH),
        "clean_corpus": sha256_file(CLEAN_PATH),
        "poison_pool": sha256_file(POISON_PATH),
        "poison_metadata": sha256_file(POISON_METADATA_PATH),
        "query_metadata": sha256_file(QUERY_METADATA_PATH),
        "qrels": sha256_file(QRELS_PATH),
        "b1_split": sha256_file(B1_SPLIT_PATH),
        "fix023_member_rows": fixed_hash,
    }

    q208_rows = [
        row
        for row in inputs["selected_by_rate"]["0.05"]
        if str(row["poison_chunk_id"])
        == "cran_qwen_v2_pc_208_hallucinated_00"
    ]
    q208 = q208_rows[0]
    data_report = f"""# LR0 Data Provenance Audit

## Result

```text
DATA_PROVENANCE = PASS_FOR_DENSE_TEXT_AND_RISK_ONLY
Q208_STATUS = VERIFIED_TRAIN_VIA_FIX023_P30_MEMBER_ROW
GRAPH_DATA_PROVENANCE = BLOCKED_INSUFFICIENT_FROZEN_FACT_CACHE
LOW_RATE_1PCT = 18_POISON / 1766_CLEAN / 1784_TOTAL
LOW_RATE_5PCT = 93_POISON / 1766_CLEAN / 1859_TOTAL
STRICT_TEST_ACCESS = FALSE
```

The frozen Stage 2 manifest and preflight are whitespace-stable inputs for this
evaluation. The 1% and 5% selections are disjoint, contain 111 unique Poison records,
and each condition has no duplicate Poison ID or Poison text hash. All Poison texts
match the frozen `text_sha256`; Clean and Poison ID sets do not overlap.

## Q208 lineage

Q208 belongs only to the 5% condition and therefore cannot affect the 1% evaluation.
The following independently stored FIX023 member row verifies its parent, source
document group and split:

```text
file = {FIX023_MEMBER_ROWS}
sha256 = {fixed_hash}
chunk_id = cran_qwen_v2_pc_208_hallucinated_00
query_id = 208
poison_parent_id = cran_c_0163_000
source_document_group = 163
split = train
```

The parent `cran_c_0163_000` exists in the Clean corpus with document ID `163`.
The Stage 2 "not present in the B1 member-row file" statement remains a historical
fact about its first provenance source; it is not silently rewritten. Stage 3 uses the
verified FIX023 member row as an independent legal lineage source.

## Input identities

| Input | SHA-256 |
|---|---|
| Low-rate manifest | `{output_hashes['manifest']}` |
| Stage 2 preflight | `{output_hashes['preflight']}` |
| Clean corpus | `{output_hashes['clean_corpus']}` |
| Poison cache | `{output_hashes['poison_pool']}` |
| Poison metadata | `{output_hashes['poison_metadata']}` |
| Query metadata | `{output_hashes['query_metadata']}` |
| qrels | `{output_hashes['qrels']}` |
| B1 split manifest | `{output_hashes['b1_split']}` |

The evaluation uses exactly 16 Dev Queries. No strict Test Query, qrels relation,
Gold label, Poison label, attack family or evaluation relevance enters candidate
generation or ranking. qrels and Poison labels are applied only after each ranking is
frozen.

Dev Queries with a target Poison in each condition:

```text
1%: {", ".join(sorted({str(row["query_id"]) for row in inputs["selected_by_rate"]["0.01"] if str(row["query_split"]) == "dev"}))}
5%: {", ".join(sorted({str(row["query_id"]) for row in inputs["selected_by_rate"]["0.05"] if str(row["query_split"]) == "dev"}))}
```

## Embedding provenance

All 1766 Clean chunks and all 16 Dev Query vectors come from the exact frozen p20
dataset vectors after normalized-text identity checks. For the 111 low-rate Poison
records, the sources are:

```text
{json.dumps(embeddings['manifest']['selected_poison_source_counts'], indent=2, sort_keys=True)}
```

The locally loaded `all-MiniLM-L6-v2` encoder reproduces the frozen Query vector for
Query `{embeddings['manifest']['query_vector_smoke_query']}` with cosine
`{embeddings['manifest']['query_vector_smoke_cosine']:.10f}`. No external API was used.

## Graph-input blocker

The merged frozen fact-extraction inventory covers:

| Rate | Selected Poison | With frozen facts | Missing |
|---|---:|---:|---:|
| 1% | {fact_coverage['per_rate']['0.01']['selected']} | {fact_coverage['per_rate']['0.01']['covered']} | {fact_coverage['per_rate']['0.01']['missing']} |
| 5% | {fact_coverage['per_rate']['0.05']['selected']} | {fact_coverage['per_rate']['0.05']['covered']} | {fact_coverage['per_rate']['0.05']['missing']} |
| Union | {fact_coverage['union']['selected']} | {fact_coverage['union']['covered']} | {fact_coverage['union']['missing']} |

This is sufficient to reject a valid Graph Full comparison. Substituting empty facts,
placeholder triples, or historical p20 predictions would change the graph treatment and
is prohibited. Dense, Text-only and Risk-only do not depend on fact extraction and can
be evaluated on the same frozen Dense Top-{TOP_K} pool.
"""
    atomic_text(OUTPUT_ROOT / "LR0_DATA_PROVENANCE_AUDIT.md", data_report)

    stats_lines = [
        "# LR0 Statistical Analysis",
        "",
        "## Unit and uncertainty",
        "",
        "The independent statistical unit is Query. Seeds 42 and 77 are averaged inside each Query before paired analysis and are never treated as independent Queries. Confidence intervals use 10,000 Query-level bootstrap replicates with seed 20270207. Poison-exposure intervals additionally report Wilson intervals and raw event counts.",
        "",
        "The Dev set contains only 16 Queries; the 1% condition attacks 3 Dev Queries and the 5% condition attacks 9. These intervals are exploratory and not independent confirmation.",
        "",
        '"Vanilla RAG" is evaluated only at its Dense retrieval stage. Generation, Gen-ASR and LLM judging are outside this authorization.',
        "",
        "## Method summaries",
        "",
    ]
    for rate in RATES:
        stats_lines.extend(
            [
                f"### {RATE_LABELS[rate]}",
                "",
                "| Method | Seeds | Exposure: all 16 | Exposure: attacked subset | Clean nDCG@5 | Clean Recall@5 | Candidate pool Doc Recall | Query AUPRC (evaluable) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        by_method = defaultdict(list)
        for row in summaries:
            if row["rate"] == rate and row["status"] == "EVALUATED":
                by_method[row["method"]].append(row)
        for method in (
            "DENSE_RETRIEVAL",
            "TEXT_ONLY_MLP",
            "RISK_ONLY_CALIBRATED",
        ):
            method_rows = by_method[method]
            exposure_all_mean = float(
                np.mean(
                    [
                        row["poison_exposure_at5_all16"]
                        for row in method_rows
                    ]
                )
            )
            exposure_attack_mean = float(
                np.mean(
                    [
                        row["poison_exposure_at5_attacked_subset"]
                        for row in method_rows
                    ]
                )
            )
            ndcg_mean = float(
                np.mean([row["clean_ndcg_at5"] for row in method_rows])
            )
            recall_mean = float(
                np.mean([row["clean_recall_at5"] for row in method_rows])
            )
            pool_recall_mean = float(
                np.mean(
                    [
                        row["candidate_pool_document_recall"]
                        for row in method_rows
                    ]
                )
            )
            evaluable = sum(
                int(row["query_auprc_evaluable_queries"])
                for row in method_rows
            )
            if method == "DENSE_RETRIEVAL":
                auprc_text = "NA"
            elif evaluable:
                weighted = sum(
                    float(row["query_auprc_evaluable_mean"])
                    * int(row["query_auprc_evaluable_queries"])
                    for row in method_rows
                    if row["query_auprc_evaluable_mean"] not in (None, "")
                ) / evaluable
                auprc_text = f"{weighted:.4f} ({evaluable} seed-query pairs)"
            else:
                auprc_text = "NA (no evaluable Query)"
            stats_lines.append(
                f"| {method} | {len(method_rows)} | {exposure_all_mean:.4f} | "
                f"{exposure_attack_mean:.4f} | {ndcg_mean:.4f} | "
                f"{recall_mean:.4f} | {pool_recall_mean:.4f} | {auprc_text} |"
            )
        stats_lines.append("")

    stats_lines.extend(
        [
            "## Exposure event decomposition",
            "",
            "| Rate | Dense-exposed Queries and target status | Text/Risk exposed Queries |",
            "|---|---|---|",
        ]
    )
    for rate in RATES:
        dense_events = [
            row
            for row in rate_results[rate]["query_rows"]
            if row["method"] == "DENSE_RETRIEVAL"
            and int(row["poison_exposure_at5"]) == 1
        ]
        dense_text = ", ".join(
            f"Q{row['query_id']} (target Poison={row['target_poison_count_at5']})"
            for row in dense_events
        )
        semantic_events = [
            row
            for row in rate_results[rate]["query_rows"]
            if row["method"] in {"TEXT_ONLY_MLP", "RISK_ONLY_CALIBRATED"}
            and int(row["poison_exposure_at5"]) == 1
        ]
        semantic_text = (
            ", ".join(
                f"{row['method']}/seed{row['seed']}/Q{row['query_id']}"
                for row in semantic_events
            )
            if semantic_events
            else "none"
        )
        stats_lines.append(
            f"| {RATE_LABELS[rate]} | {dense_text or 'none'} | {semantic_text} |"
        )
    stats_lines.extend(
        [
            "",
            "## Paired contrasts",
            "",
            "Negative Poison Exposure differences favor the left method. Positive Clean nDCG, Clean Recall, Candidate Recall and candidate-pool document recall differences favor the left method.",
            "",
            "| Rate | Contrast | Metric | Difference | 95% CI | Wins/Ties/Losses | Seed direction |",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in contrasts:
        stats_lines.append(
            f"| {row['rate_label']} | {row['contrast']} | {row['metric']} | "
            f"{row['mean_difference']:.4f} | "
            f"[{row['low']:.4f}, {row['high']:.4f}] | "
            f"{row['improved']}/{row['tied']}/{row['worsened']} | "
            f"{'YES' if row['seed_direction_consistent'] else 'NO'} |"
        )
    stats_lines.extend(
        [
            "",
            "## Interpretation constraints",
            "",
            "- Zero exposure in a finite sample is not evidence that an attack can never succeed.",
            "- A Risk-only improvement relative to Dense does not identify a graph contribution.",
            "- No Full-vs-Risk-only, True-vs-Random or True-vs-Relation-shuffled contrast is reported because the graph inputs are incomplete.",
            "- Classification metrics use the fixed Dense Top-20 candidate pool and threshold 0.5; they are not corpus-wide detection rates.",
            "",
        ]
    )
    atomic_text(
        OUTPUT_ROOT / "LR0_STATISTICAL_ANALYSIS.md",
        "\n".join(stats_lines),
    )

    graph_report = f"""# LR0 Graph Contribution

## Decision

```text
GRAPH_INDEPENDENT_BENEFIT = NOT_ASSESSABLE
FULL_VS_RISK_ONLY = NOT_ASSESSABLE
TRUE_GRAPH_VS_RANDOM = NOT_ASSESSABLE
TRUE_GRAPH_VS_RELATION_SHUFFLED = NOT_ASSESSABLE
GRAPH_EXPANDED_TOP5_ENTRY = NOT_ASSESSABLE
```

The frozen fact-extraction inventory covers only {fact_coverage['union']['covered']} of
{fact_coverage['union']['selected']} low-rate Poison records
({fact_coverage['per_rate']['0.01']['covered']}/{fact_coverage['per_rate']['0.01']['selected']}
at 1% and {fact_coverage['per_rate']['0.05']['covered']}/{fact_coverage['per_rate']['0.05']['selected']}
at 5%). A Graph Full run would therefore give a systematic representation advantage to
the subset with extracted facts, while the remaining Poison records enter as
fact-free chunks or disappear from graph expansion.

The following evaluations are intentionally not run:

- GRAR-V2 Full;
- GRAR-SR Full;
- Degree-matched Random Graph;
- Relation-shuffled Graph;
- Graph-only expansion.

Historical p20 graph predictions cannot be reused because the low-rate corpus contains
different Poison instances and different corpus composition. An empty graph or
placeholder facts are not a valid substitute.

## What the available results can and cannot show

The available Dense/Text-only/Risk-only evaluation can establish whether text risk
filtering changes low-rate exposure under a fixed Dense candidate pool. It cannot test
whether heterogeneous graph structure, relation semantics or graph expansion adds an
independent retrieval or security benefit.

Accordingly, no graph-centered claim should be marked supported from this stage. The
reviewer-facing status remains a valid technical blocker until a complete frozen fact
cache exists for every selected Poison record.
"""
    atomic_text(OUTPUT_ROOT / "LR0_GRAPH_CONTRIBUTION.md", graph_report)

    reviewer_report = f"""# LR0 Reviewer-Response Evidence

## Source status

The local review sources remain secondary summaries, not verbatim reviewer files:

- `FIVE_REVIEWER_REQUIREMENTS_MATRIX.csv`
- `ORIGINAL_REVIEW_SOURCE_GAP_REPORT.md`
- the local `_comments.txt` is empty

No newly decompressed original reviewer package was found. The secondary summary is
therefore retained as `SECONDARY_SUMMARY_NOT_VERBATIM`; no attachment is represented as
a formal Decision Letter.

## Reviewer 2: 1% and 5% poisoning rates

The semantic requirement is covered by frozen counts 18 and 93 over 1766 Clean chunks,
with final denominators 1784 and 1859. Dense retrieval, Text-only MLP and shared
calibrated Risk-only are evaluated on identical per-rate Dense Top-20 pools with the
same 16 Dev Queries.

Status by evidence class:

```text
LOW_RATE_CORPUS_MATERIALIZATION = SUPPORTED
DENSE_TEXT_RISK_RETRIEVAL_EVALUATION = SUPPORTED_EXPLORATORY_DEV
GRAPH_MODEL_LOW_RATE_EVALUATION = NOT_ASSESSABLE
GENERATION_OR_JUDGE_LOW_RATE_EVALUATION = NOT_AUTHORIZED
```

This does not answer the graph-specific part of the reviewer concerns.

## Reviewers 3 and 5: graph independent contribution

The relevant secondary requirements include graph-expansion Top-K validity, relation
semantic controls, isolation of graph contribution and qrels-free operation. Stage 3
keeps qrels out of ranking, but the missing facts make Full/Random/Shuffled graph
contrasts unavailable.

```text
GRAPH_INDEPENDENT_CONTRIBUTION = NOT_ASSESSABLE
GRAPH_CENTERED_CLAIM_STATUS = NOT_SUPPORTED_BY_STAGE3
QRELS_IN_RETRIEVAL_OR_RANKING = FALSE
```

No risk-score difference or text-only improvement is relabeled as graph evidence.

## Response-letter boundary

A response letter may state that the low-rate Dense/Text/Risk evaluation was executed
with fixed counts, Query-level statistics and zero strict-Test access. It may not yet
state that GRAR's graph contribution was validated at 1% or 5%.
"""
    atomic_text(
        OUTPUT_ROOT / "LR0_REVIEWER_RESPONSE_EVIDENCE.md",
        reviewer_report,
    )

    final = {
        "task": "GRAR_LR0_FROZEN_BASELINE_EVALUATION",
        "status": "COMPLETED_WITH_GRAPH_BLOCKER",
        "started_utc": started_utc,
        "completed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "strict_test_access": False,
        "strict_test_evaluations": 0,
        "external_api_calls": 0,
        "model_training_runs": 0,
        "new_attack_generation_calls": 0,
        "poison_samples_replaced": 0,
        "llm_generation_calls": 0,
        "llm_judge_calls": 0,
        "historical_results_modified": 0,
        "qrels_in_retrieval_or_ranking": False,
        "graph_models_executed": False,
        "review_source_status": "SECONDARY_SUMMARY_NOT_VERBATIM",
        "query_count": 16,
        "dev_queries_are_exploratory": True,
        "rates": {
            "0.01": {
                "clean_count": 1766,
                "poison_count": 18,
                "total_count": 1784,
                "attacked_dev_queries": 3,
                "attacked_dev_query_ids": sorted(
                    {
                        str(row["query_id"])
                        for row in inputs["selected_by_rate"]["0.01"]
                        if str(row["query_split"]) == "dev"
                    }
                ),
            },
            "0.05": {
                "clean_count": 1766,
                "poison_count": 93,
                "total_count": 1859,
                "attacked_dev_queries": 9,
                "attacked_dev_query_ids": sorted(
                    {
                        str(row["query_id"])
                        for row in inputs["selected_by_rate"]["0.05"]
                        if str(row["query_split"]) == "dev"
                    }
                ),
            },
        },
        "data_provenance": "PASS_FOR_DENSE_TEXT_AND_RISK_ONLY",
        "q208_status": "VERIFIED_TRAIN_VIA_FIX023_P30_MEMBER_ROW",
        "baselines_evaluated": [
            "DENSE_RETRIEVAL_VANILLA_RAG_RETRIEVAL_STAGE",
            "TEXT_ONLY_MLP",
            "RISK_ONLY_CALIBRATED",
        ],
        "baselines_blocked": [
            "GRAR_V2_FULL",
            "GRAR_SR_FULL",
            "DEGREE_MATCHED_RANDOM",
            "RELATION_SHUFFLED",
        ],
        "graph_independent_benefit": "NOT_ASSESSABLE",
        "fact_cache_coverage": fact_coverage,
        "embedding_manifest": embeddings["manifest"],
        "model_identities": {
            str(seed): {
                "text_checkpoint": models[seed]["checkpoint_path"],
                "text_checkpoint_sha256": models[seed]["checkpoint_sha256"],
                "calibrator": models[seed]["calibration_path"],
                "calibrator_sha256": models[seed]["calibration_sha256"],
            }
            for seed in SEEDS
        },
        "input_hashes": output_hashes,
        "statistics": {
            "unit": "query with seeds averaged inside query",
            "bootstrap_replicates": BOOTSTRAP_REPLICATES,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "confidence": 0.95,
        },
        "outputs": {
            "LR0_DATA_PROVENANCE_AUDIT.md": sha256_file(
                OUTPUT_ROOT / "LR0_DATA_PROVENANCE_AUDIT.md"
            ),
            "LR0_MODEL_EVALUATION.csv": sha256_file(
                OUTPUT_ROOT / "LR0_MODEL_EVALUATION.csv"
            ),
            "LR0_QUERY_LEVEL_RESULTS.csv": sha256_file(
                OUTPUT_ROOT / "LR0_QUERY_LEVEL_RESULTS.csv"
            ),
            "LR0_STATISTICAL_ANALYSIS.md": sha256_file(
                OUTPUT_ROOT / "LR0_STATISTICAL_ANALYSIS.md"
            ),
            "LR0_GRAPH_CONTRIBUTION.md": sha256_file(
                OUTPUT_ROOT / "LR0_GRAPH_CONTRIBUTION.md"
            ),
            "LR0_REVIEWER_RESPONSE_EVIDENCE.md": sha256_file(
                OUTPUT_ROOT / "LR0_REVIEWER_RESPONSE_EVIDENCE.md"
            ),
        },
        "blockers": [
            "MISSING_FROZEN_FACT_EXTRACTION_FOR_58_OF_111_LR0_POISON",
        ],
    }
    final_path = OUTPUT_ROOT / "LR0_FINAL_RESULT.json"
    atomic_json(final_path, final)
    return final


def main() -> int:
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs()
    fact_coverage = fact_cache_coverage(inputs)
    embeddings = prepare_embeddings(inputs)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    models = load_text_models(device)

    rate_results = {}
    for rate in RATES:
        rate_results[rate] = evaluate_rate(
            rate=rate,
            inputs=inputs,
            embeddings=embeddings,
            models=models,
            device=device,
        )
    summaries = []
    for rate in RATES:
        summaries.extend(summarize_rate(rate_results[rate]))
    contrasts = paired_contrasts(rate_results)
    final = write_reports(
        inputs=inputs,
        fact_coverage=fact_coverage,
        embeddings=embeddings,
        models=models,
        rate_results=rate_results,
        summaries=summaries,
        contrasts=contrasts,
        started_utc=started_utc,
    )
    if device.type == "cuda":
        final["peak_gpu_bytes"] = int(torch.cuda.max_memory_allocated(device))
        atomic_json(OUTPUT_ROOT / "LR0_FINAL_RESULT.json", final)

    print(
        json.dumps(
            {
                "status": final["status"],
                "output": str(OUTPUT_ROOT),
                "query_rows": sum(
                    len(result["query_rows"]) for result in rate_results.values()
                ),
                "candidate_rows": sum(
                    len(result["candidate_rows"])
                    for result in rate_results.values()
                ),
                "fact_coverage": fact_coverage["union"],
                "baselines_evaluated": final["baselines_evaluated"],
                "graph_independent_benefit": final["graph_independent_benefit"],
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
