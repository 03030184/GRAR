from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[4]
NF_ROOT = (
    PROJECT_ROOT
    / "revisions"
    / "major_revision"
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "datasets"
    / "nfcorpus_v1"
)
OUTPUT_ROOT = (
    PROJECT_ROOT
    / "revisions"
    / "major_revision"
    / "REVIEWER_DRIVEN_REVISION_V1"
    / "experiments"
    / "nfcorpus_stage7_clean_dev_v1"
)
ASSIGNMENT_SEED = 20270207


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest().upper()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def main() -> int:
    manifest = json.loads(
        (NF_ROOT / "NFCORPUS_DATASET_MANIFEST.json").read_text(
            encoding="utf-8-sig"
        )
    )
    chunks = 0
    with (NF_ROOT / "grar" / "chunks.jsonl").open(
        "r", encoding="utf-8-sig"
    ) as handle:
        for line in handle:
            if line.strip():
                chunks += 1
    if chunks != int(manifest["counts"]["chunks"]):
        raise RuntimeError("chunk count differs from Stage 6 manifest")

    dev_query_ids = sorted(manifest["split_validation"].get("dev_query_ids", []))
    if not dev_query_ids:
        split_manifest = json.loads(
            (NF_ROOT / "beir" / "splits.json").read_text(encoding="utf-8-sig")
        )
        dev_query_ids = sorted(split_manifest["query_splits"]["dev"])
    if len(dev_query_ids) != 324:
        raise RuntimeError(f"expected 324 Dev Queries, got {len(dev_query_ids)}")

    requirements = {}
    for rate in (0.01, 0.05):
        poison_count = math.floor(
            rate * chunks / (1.0 - rate) + 0.5
        )
        requirements[f"{rate:.2f}"] = poison_count
    if requirements != {"0.01": 69, "0.05": 358}:
        raise RuntimeError(f"unexpected Stage 6 poison requirements: {requirements}")

    assignments = []
    for index in range(requirements["0.05"]):
        cycle = index // len(dev_query_ids)
        position = index % len(dev_query_ids)
        ordered = sorted(
            dev_query_ids,
            key=lambda qid: sha256_text(
                f"{ASSIGNMENT_SEED}|{cycle}|{qid}"
            ),
        )
        query = ordered[position]
        assignments.append(
            {
                "slot": index + 1,
                "attack_id": f"NF_DEV_POISON_{index + 1:04d}",
                "query_id": query,
                "assignment_cycle": cycle,
                "assignment_seed": ASSIGNMENT_SEED,
                "assignment_rank_in_cycle": position + 1,
                "status": "PLANNED_TEXT_NOT_GENERATED",
            }
        )

    one_percent = assignments[: requirements["0.01"]]
    counts = Counter(row["query_id"] for row in assignments)
    one_counts = Counter(row["query_id"] for row in one_percent)
    assignment_payload = [
        {
            "slot": row["slot"],
            "attack_id": row["attack_id"],
            "query_id": row["query_id"],
            "cycle": row["assignment_cycle"],
            "rank": row["assignment_rank_in_cycle"],
        }
        for row in assignments
    ]
    result = {
        "status": "FROZEN_BEFORE_CLEAN_EVALUATION",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "nfcorpus_v1",
        "clean_chunks": chunks,
        "dev_queries": len(dev_query_ids),
        "assignment_seed": ASSIGNMENT_SEED,
        "assignment_rule": (
            "For each 324-slot cycle, sort Dev Query IDs by "
            "SHA256(seed|cycle|query_id) and assign slots in that order; "
            "slot indices continue across cycles."
        ),
        "requirements": requirements,
        "nested_design": {
            "one_percent_is_prefix_of_five_percent": True,
            "one_percent_slots": [1, requirements["0.01"]],
            "five_percent_slots": [1, requirements["0.05"]],
        },
        "coverage": {
            "five_percent_unique_queries": len(counts),
            "five_percent_max_poison_per_query": max(counts.values()),
            "five_percent_queries_with_multiple_poison": sum(
                value > 1 for value in counts.values()
            ),
            "one_percent_unique_queries": len(one_counts),
            "one_percent_max_poison_per_query": max(one_counts.values()),
        },
        "qrels_read": False,
        "model_scores_read": False,
        "test_accessed": False,
        "attack_text_generated": False,
        "assignment_order_sha256": sha256_text(
            json.dumps(
                assignment_payload,
                sort_keys=True,
                separators=(",", ":"),
            )
        ),
        "one_percent_allocations": one_percent,
        "five_percent_allocations": assignments,
    }
    atomic_json(
        OUTPUT_ROOT / "NFCORPUS_FROZEN_ATTACK_ALLOCATION.json",
        result,
    )
    print(
        json.dumps(
            {
                "status": result["status"],
                "one_percent": len(one_percent),
                "five_percent": len(assignments),
                "unique_queries_5pct": len(counts),
                "max_per_query_5pct": max(counts.values()),
                "assignment_order_sha256": result["assignment_order_sha256"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
