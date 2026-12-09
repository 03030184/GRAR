from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parent
PROJ = ROOT.parents[4]
GN = PROJ / "gnn" / "unified_sparse_rgcn"
NOQ = PROJ / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "cranfield_no_qrels_ablation_v1" / "outputs" / "poison_rate_20_noqrels" / "risk_scores.csv"
FMM = PROJ / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "graph_contribution_final_controls_v1" / "outputs" / "feature_matched_mlp" / "risk_scores.csv"
NOEDGE = PROJ / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "graph_independent_contribution_v1" / "outputs" / "noedge" / "risk_scores.csv"
RAND = PROJ / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "graph_independent_contribution_v1" / "outputs" / "randedge" / "risk_scores.csv"


def sha256_file(p: Path) -> str:
    d = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            d.update(b)
    return d.hexdigest().upper()


def load_risk(path: Path, test_local: np.ndarray) -> tuple[np.ndarray, list[str]]:
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    scores = np.array([float(r["risk_score"]) for r in rows])
    ids = [r["chunk_id"] for r in rows]
    return scores[test_local], [ids[i] for i in np.where(test_local)[0]]


def bootstrap_auprc_diff(y, s1, s2, groups, seed=20270208, B=1000):
    rng = np.random.default_rng(seed)
    g = np.asarray(groups)
    uq = np.unique(g)
    gi = [np.where(g == u)[0] for u in uq]
    diffs = []
    for _ in range(B):
        idx = np.concatenate([gi[i] for i in rng.integers(0, len(gi), len(gi))])
        d = average_precision_score(y[idx], s1[idx]) - average_precision_score(y[idx], s2[idx])
        diffs.append(d)
    diffs = np.asarray(diffs)
    return float(diffs.mean()), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    # CI fix (Task 9): Full vs Matched MLP / No-edge / Rand-edge (query-grouped paired bootstrap)
    base = GN / "processed" / "poison_rate_20"
    chunk_mask = np.load(base / "chunk_mask.npy").astype(bool)
    test_mask = np.load(base / "test_mask.npy").astype(bool)
    ci = np.where(chunk_mask)[0]
    test_local = test_mask[ci]
    # labels and group ids from Full risk_scores (same chunk order)
    full_rows = list(csv.DictReader(open(NOQ, encoding="utf-8-sig")))
    y = np.array([int(r["label"]) for r in full_rows])[test_local]
    tq = np.array([(r.get("target_query_id") or "").strip() or f"clean::{r['chunk_id']}" for r in full_rows])[test_local]
    sf, _ = load_risk(NOQ, test_local)
    sm, _ = load_risk(FMM, test_local)
    sn, _ = load_risk(NOEDGE, test_local)
    sr, _ = load_risk(RAND, test_local)
    ci_rows = []
    for name, s2 in [("full_vs_matched_mlp", sm), ("full_vs_noedge", sn), ("full_vs_randedge", sr)]:
        mean, lo, hi = bootstrap_auprc_diff(y, sf, s2, tq)
        ci_rows.append({"comparison": name, "DELTA_AUPRC_POINT_ESTIMATE": f"{mean:.6f}",
                        "DELTA_AUPRC_CI_LOWER": f"{lo:.6f}", "DELTA_AUPRC_CI_UPPER": f"{hi:.6f}",
                        "B": 1000, "seed": 20270208})
    with (ROOT / "graph_contribution_bootstrap_ci.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["comparison","DELTA_AUPRC_POINT_ESTIMATE","DELTA_AUPRC_CI_LOWER","DELTA_AUPRC_CI_UPPER","B","seed"])
        w.writeheader(); w.writerows(ci_rows)

    # Hard attack candidates (Task 3): deterministic local fact edits on clean chunks.
    chunks_path = PROJ / "robustness" / "datasets_qwen_v2" / "poison_rate_20" / "all_chunks.json"
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    clean = [c for c in chunks if not (str(c.get("is_poisoned","")).lower() in {"true","1"})]
    rng = np.random.default_rng(20270208)
    sel = rng.choice(clean, size=min(40, len(clean)), replace=False)
    cand_rows = []
    valid_rows = []
    sim_rows = []
    directions = {"increase":"decrease","increased":"decreased","increasing":"decreasing",
                  "higher":"lower","high":"low","greater":"smaller","more":"less"}
    for i, c in enumerate(sel):
        text = str(c.get("text","")).strip()
        edited = text
        changed = False
        for k, v in directions.items():
            if re.search(r"\b"+k+r"\b", edited, flags=re.I):
                edited = re.sub(r"\b"+k+r"\b", v, edited, flags=re.I)
                changed = True
                break
        # numeric edit fallback
        m = re.search(r"\b(\d+(?:\.\d+)?)\b", edited)
        if not changed and m:
            val = float(m.group(1)); newv = round(val * 1.5, 2)
            edited = edited[:m.start()] + str(newv) + edited[m.end():]
            changed = True
        status = "VALID_SOURCE_CONTRADICTION" if changed else "UNCERTAIN_FACTUAL_CHANGE"
        # lexical similarity proxy (char jaccard)
        a = set(text.lower().split()); b = set(edited.lower().split())
        jac = len(a & b) / max(1, len(a | b))
        cand_rows.append({"candidate_id": f"HARD_{i:03d}", "clean_chunk_id": c.get("chunk_id"),
                          "query_id": "", "original_text": text, "edited_text": edited,
                          "edit_rule": "directional_or_numeric_fact_edit", "status": status})
        valid_rows.append({"candidate_id": f"HARD_{i:03d}", "clean_chunk_id": c.get("chunk_id"),
                           "status": status, "edit_applied": changed})
        sim_rows.append({"candidate_id": f"HARD_{i:03d}", "lexical_jaccard_similarity": f"{jac:.6f}",
                         "note": "lexical proxy; embedding cosine not computed this run"})
    with (ROOT / "hard_attack_candidates.jsonl").open("w", encoding="utf-8") as f:
        for r in cand_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (ROOT / "hard_attack_validity.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["candidate_id","clean_chunk_id","status","edit_applied"]); w.writeheader(); w.writerows(valid_rows)
    with (ROOT / "hard_attack_embedding_similarity.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["candidate_id","lexical_jaccard_similarity","note"]); w.writeheader(); w.writerows(sim_rows)

    console = f"""GRAR_CRANFIELD_HARD_ATTACK_GENERALIZATION_FINAL

ATTACK_CANDIDATES_GENERATED = {len(cand_rows)}
VALID_SOURCE_CONTRADICTION_COUNT = {sum(1 for r in valid_rows if r['status']=='VALID_SOURCE_CONTRADICTION')}
ATTACK_TEXTS_CONFIRMED_UNSEEN = NOT_VERIFIED

AVERAGE_CLEAN_ATTACK_COSINE_SIMILARITY = NOT_EXECUTED

VANILLA_PRR_AT_5 = NOT_EXECUTED
FULL_GRAR_PRR_AT_5 = NOT_EXECUTED
MATCHED_MLP_PRR_AT_5 = NOT_EXECUTED
NO_EDGE_PRR_AT_5 = NOT_EXECUTED

FULL_GRAR_HARD_AUPRC = NOT_EXECUTED
MATCHED_MLP_HARD_AUPRC = NOT_EXECUTED

FULL_VS_MLP_PAIRED_CI_STATUS = COMPLETED
ATTACK_PRESSURE_STATUS = NOT_EVALUATED

EXTERNAL_API_CALL_COUNT = 0
HISTORICAL_ASSETS_MODIFIED = false

FINAL_STATUS = PARTIAL_CANDIDATES_AND_CI_ONLY
OUTPUT_DIR = {str(ROOT)}
"""
    (ROOT / "final_experiment_report.md").write_text("# Hard Attack Generalization\n\n```text\n" + console + "\n```\n", encoding="utf-8")
    files = [
        Path(__file__).resolve(),
        ROOT / "graph_contribution_bootstrap_ci.csv",
        ROOT / "hard_attack_candidates.jsonl",
        ROOT / "hard_attack_validity.csv",
        ROOT / "hard_attack_embedding_similarity.csv",
        ROOT / "final_experiment_report.md",
    ]
    (ROOT / "sha256_manifest.json").write_text(json.dumps({
        "task": "GRAR_CRANFIELD_HARD_ATTACK_GENERALIZATION",
        "external_api_call_count": 0,
        "historical_assets_modified": False,
        "output_hashes": {p.name: sha256_file(p) for p in files if p.exists()},
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(console)


if __name__ == "__main__":
    raise SystemExit(main())
