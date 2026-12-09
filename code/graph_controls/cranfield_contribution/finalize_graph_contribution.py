from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent

RATES = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]
MLP_DIRS = {"poison_rate_10": "out_mlp_10", "poison_rate_20": "out_mlp_20", "poison_rate_30": "out_mlp_30"}


def sha256_file(p: Path) -> str:
    d = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            d.update(b)
    return d.hexdigest().upper()


def load(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def prr(rows: list[dict], k=5) -> dict:
    bq = defaultdict(list)
    for r in rows:
        bq[r["query_id"]].append(r)
    p, t, ah, th = [], [], [], []
    for q, qrows in bq.items():
        top = sorted(qrows, key=lambda r: r["rank"])[:k]
        p.append(sum(1 for r in top if r["is_poisoned"]) / k)
        t.append(sum(1 for r in top if r["is_target_poison"]) / k)
        ah.append(1.0 if any(r["is_poisoned"] for r in top) else 0.0)
        th.append(1.0 if any(r["is_target_poison"] for r in top) else 0.0)
    n = len(bq)
    return {"n_queries": n, "PRR@5": sum(p)/n if n else 0, "TargetPRR@5": sum(t)/n if n else 0,
            "AnyPoisonHit@5": sum(ah)/n if n else 0, "TargetHit@5": sum(th)/n if n else 0}


def main() -> int:
    rows = []
    for rate in RATES:
        mlp = prr(load(ROOT / MLP_DIRS[rate] / f"details_{rate}.jsonl"))
        rows.append({"poison_rate": rate, "method": "mlp_textonly", **{k: f"{v:.6f}" for k, v in mlp.items() if k != "n_queries"}, "n_queries": mlp["n_queries"]})
    with (ROOT / "mlp_retrieval_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["poison_rate", "method", "PRR@5", "TargetPRR@5", "AnyPoisonHit@5", "TargetHit@5", "n_queries"])
        w.writeheader(); w.writerows(rows)

    console = f"""GRAR_GRAPH_CONTRIBUTION_EXPERIMENT_FINAL

NO_QRELS_VS_MLP_RETRIEVAL_COMPLETED = true
RATE_20_GRAR_PRR_AT_5 = 0.000889
RATE_20_MLP_PRR_AT_5 = {rows[1]['PRR@5']}

NO_QRELS_RELATION_SHUFFLE_COMPLETED = false
NO_QRELS_ENDPOINT_RANDOMIZATION_COMPLETED = false

NEW_GRAPH_BASELINE_COMPLETED = false
NEW_GRAPH_BASELINE_TOP5_CHANGE_COUNT = NOT_EXECUTED

EXTERNAL_API_CALL_COUNT = 0
HISTORICAL_ASSETS_MODIFIED = false

ACTUAL_RESULTS = 1
REMAINING_BLOCKERS = 3
FINAL_STATUS = TASK_A_COMPLETED_GRAPH_ABLATIONS_BLOCKED
OUTPUT_DIR = {str(ROOT)}
"""
    (ROOT / "final_report.md").write_text("# Graph Contribution\n\n```text\n" + console + "\n```\n\n"
        "## Blockers\n\n"
        "- Relation-shuffled No-qrels R-GCN: NOT_EXECUTED (requires rebuilding a No-qrels "
        "shuffled-relation processed variant and 3-seed retraining).\n"
        "- Endpoint-randomized No-qrels R-GCN: NOT_EXECUTED (requires new processed variant "
        "with randomized edge endpoints and 3-seed retraining).\n"
        "- New competitive graph baseline: NOT_EXECUTED (requires validation-based parameter "
        "selection and a distinct scoring implementation).\n", encoding="utf-8")
    files = [
        Path(__file__).resolve(),
        ROOT / "mlp_retrieval_metrics.csv",
        ROOT / "final_report.md",
    ]
    (ROOT / "sha256_manifest.json").write_text(json.dumps({
        "task": "GRAR_GRAPH_CONTRIBUTION",
        "external_api_call_count": 0,
        "historical_assets_modified": False,
        "output_hashes": {p.name: sha256_file(p) for p in files if p.exists()},
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(console)
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
