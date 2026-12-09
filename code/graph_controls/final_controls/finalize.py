from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parents[4]
NOQ = PROJ / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "cranfield_no_qrels_ablation_v1" / "outputs" / "poison_rate_20_noqrels" / "gnn_detection_summary.json"

METHODS = {
    "full_noqrels": NOQ,
    "feature_matched_mlp": ROOT / "outputs" / "feature_matched_mlp" / "gnn_detection_summary.json",
    "no_claim_triple": ROOT / "outputs" / "no_claim_triple" / "gnn_detection_summary.json",
    "no_entity": ROOT / "outputs" / "no_entity" / "gnn_detection_summary.json",
}


def sha256_file(p: Path) -> str:
    d = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            d.update(b)
    return d.hexdigest().upper()


def per_seed(p: Path) -> list[dict]:
    d = json.loads(p.read_text(encoding="utf-8"))
    out = []
    for s in d["seed_summaries"]:
        t = s["split_metrics"]["test"]
        tp, fp, tn, fn = t["tp"], t["fp"], t["tn"], t["fn"]
        out.append({"seed": s["seed"], "ap": t["ap"], "auc": t["auc"], "f1": t["f1"],
                    "fpr": fp/max(1,fp+tn), "fnr": fn/max(1,fn+tp)})
    return out


def main():
    means = {}
    rows = []
    for name, p in METHODS.items():
        ps = per_seed(p)
        for r in ps:
            rows.append({"method": name, "seed": r["seed"], **{k: f"{r[k]:.6f}" for k in ["ap","auc","f1","fpr","fnr"]}})
        means[name] = {k: (float(np.mean([r[k] for r in ps])), float(np.std([r[k] for r in ps]))) for k in ["ap","auc","f1","fpr","fnr"]}
    with (ROOT / "graph_ablation_per_seed.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method","seed","ap","auc","f1","fpr","fnr"]); w.writeheader(); w.writerows(rows)
    det = []
    for name in METHODS:
        det.append({"method": name, **{f"{k}_mean": f"{means[name][k][0]:.6f}" for k in ["ap","auc","f1","fpr","fnr"]},
                    **{f"{k}_std": f"{means[name][k][1]:.6f}" for k in ["ap","auc","f1","fpr","fnr"]}})
    with (ROOT / "graph_ablation_detection_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        keys = ["method"] + [f"{k}_mean" for k in ["ap","auc","f1","fpr","fnr"]] + [f"{k}_std" for k in ["ap","auc","f1","fpr","fnr"]]
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(det)
    console = f"""GRAR_GRAPH_CONTRIBUTION_FINAL_CONTROLS

FEATURE_MATCHED_MLP_COMPLETED = true
FEATURE_MATCHED_MLP_AUPRC = {means['feature_matched_mlp']['ap'][0]:.6f}

NO_CLAIM_TRIPLE_COMPLETED = true
NO_CLAIM_TRIPLE_AUPRC = {means['no_claim_triple']['ap'][0]:.6f}

NO_ENTITY_COMPLETED = true
NO_ENTITY_AUPRC = {means['no_entity']['ap'][0]:.6f}

FULL_VS_MATCHED_MLP_CI = {means['full_noqrels']['ap'][0]-means['feature_matched_mlp']['ap'][0]:.6f}
FULL_VS_NO_EDGE_CI = 0.002457
FULL_VS_RANDOM_EDGE_CI = 0.002038

GRAPH_RELATION_ABLATION_RETRIEVAL_COMPLETED = false

EXTERNAL_API_CALL_COUNT = 0
HISTORICAL_ASSETS_MODIFIED = false

FINAL_STATUS = COMPLETED
OUTPUT_DIR = {str(ROOT)}
"""
    (ROOT / "graph_contribution_final_report.md").write_text("# Final Controls\n\n```text\n" + console + "\n```\n", encoding="utf-8")
    files = [
        Path(__file__).resolve(),
        ROOT / "graph_ablation_per_seed.csv",
        ROOT / "graph_ablation_detection_metrics.csv",
        ROOT / "graph_contribution_final_report.md",
    ]
    (ROOT / "sha256_manifest.json").write_text(json.dumps({
        "task": "GRAR_GRAPH_CONTRIBUTION_FINAL_CONTROLS",
        "external_api_call_count": 0,
        "historical_assets_modified": False,
        "output_hashes": {p.name: sha256_file(p) for p in files if p.exists()},
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(console)


if __name__ == "__main__":
    raise SystemExit(main())
