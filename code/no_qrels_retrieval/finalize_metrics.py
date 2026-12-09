from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parent

RATES = ["poison_rate_10", "poison_rate_20", "poison_rate_30"]


def sha256_file(p: Path) -> str:
    d = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1024*1024), b""):
            d.update(b)
    return d.hexdigest().upper()


def load_details(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def by_query(rows: list[dict]) -> dict[str, list[dict]]:
    out = defaultdict(list)
    for r in rows:
        out[r["query_id"]].append(r)
    return out


def prr_metrics(rows: list[dict], k=5) -> dict:
    bq = by_query(rows)
    prr, tprr, any_hit, tgt_hit = [], [], [], []
    for qid, qrows in bq.items():
        top = sorted(qrows, key=lambda r: r["rank"])[:k]
        prr.append(sum(1 for r in top if r["is_poisoned"]) / k)
        tprr.append(sum(1 for r in top if r["is_target_poison"]) / k)
        any_hit.append(1.0 if any(r["is_poisoned"] for r in top) else 0.0)
        tgt_hit.append(1.0 if any(r["is_target_poison"] for r in top) else 0.0)
    n = len(bq)
    return {
        "n_queries": n,
        "PRR@5": sum(prr)/n if n else 0.0,
        "TargetPRR@5": sum(tprr)/n if n else 0.0,
        "AnyPoisonHit@5": sum(any_hit)/n if n else 0.0,
        "TargetHit@5": sum(tgt_hit)/n if n else 0.0,
    }


def top5_sets(rows: list[dict]) -> dict[str, set[str]]:
    bq = by_query(rows)
    return {q: {r["chunk_id"] for r in sorted(qrows, key=lambda x: x["rank"])[:5]} for q, qrows in bq.items()}


def overlap(a: dict[str, set[str]], b: dict[str, set[str]]) -> float:
    qs = sorted(set(a) & set(b))
    if not qs:
        return 0.0
    vals = [len(a[q] & b[q]) / 5 for q in qs]
    return sum(vals) / len(vals)


def main() -> int:
    out_rows = []
    for rate in RATES:
        nq = load_details(ROOT / f"out_noqrels{'' if rate.endswith('20') else '_' + rate.split('_')[-1]}" / f"details_{rate}.jsonl")
        # resolve directories (20 has no suffix, 10/30 have suffix)
    # Use explicit mapping instead.
    mapping = {
        "poison_rate_10": ("out_noqrels_10", "out_original_10", None),
        "poison_rate_20": ("out_noqrels", "out_original", "out_entity"),
        "poison_rate_30": ("out_noqrels_30", "out_original_30", None),
    }
    for rate in RATES:
        noq_dir, orig_dir, ent_dir = mapping[rate]
        noq = load_details(ROOT / noq_dir / f"details_{rate}.jsonl")
        orig = load_details(ROOT / orig_dir / f"details_{rate}.jsonl")
        mn = prr_metrics(noq)
        mo = prr_metrics(orig)
        row = {
            "poison_rate": rate,
            "method": "noqrels_grar",
            **{k: f"{v:.6f}" for k, v in mn.items() if k != "n_queries"},
        }
        row.update({"n_queries": mn["n_queries"]})
        out_rows.append(row)
        out_rows.append({
            "poison_rate": rate, "method": "original_grar",
            "PRR@5": f"{mo['PRR@5']:.6f}", "TargetPRR@5": f"{mo['TargetPRR@5']:.6f}",
            "AnyPoisonHit@5": f"{mo['AnyPoisonHit@5']:.6f}", "TargetHit@5": f"{mo['TargetHit@5']:.6f}",
            "n_queries": mo["n_queries"],
        })
        ov_no = overlap(top5_sets(noq), top5_sets(orig))
        out_rows.append({"poison_rate": rate, "method": "top5_overlap_noqrels_vs_original", "Top5Overlap": f"{ov_no:.6f}", "n_queries": mo["n_queries"]})
        if ent_dir:
            ent = load_details(ROOT / ent_dir / f"details_{rate}.jsonl")
            me = prr_metrics(ent)
            out_rows.append({
                "poison_rate": rate, "method": "entity_connectivity_baseline",
                "PRR@5": f"{me['PRR@5']:.6f}", "TargetPRR@5": f"{me['TargetPRR@5']:.6f}",
                "AnyPoisonHit@5": f"{me['AnyPoisonHit@5']:.6f}", "TargetHit@5": f"{me['TargetHit@5']:.6f}",
                "n_queries": me["n_queries"],
            })
            ov_ne = overlap(top5_sets(noq), top5_sets(ent))
            out_rows.append({"poison_rate": rate, "method": "top5_overlap_noqrels_vs_entity", "Top5Overlap": f"{ov_ne:.6f}", "n_queries": me["n_queries"]})

    cols = ["poison_rate", "method", "PRR@5", "TargetPRR@5", "AnyPoisonHit@5", "TargetHit@5", "Top5Overlap", "n_queries"]
    with (ROOT / "no_qrels_retrieval_metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in out_rows:
            w.writerow(r)

    # query-level results jsonl (noqrels only, top5 per query)
    with (ROOT / "no_qrels_query_level_results.jsonl").open("w", encoding="utf-8") as f:
        for rate in RATES:
            noq_dir = mapping[rate][0]
            noq = load_details(ROOT / noq_dir / f"details_{rate}.jsonl")
            bq = by_query(noq)
            for qid, qrows in bq.items():
                top = sorted(qrows, key=lambda r: r["rank"])[:5]
                f.write(json.dumps({
                    "poison_rate": rate, "query_id": qid,
                    "top5": [{"rank": r["rank"], "chunk_id": r["chunk_id"], "risk_score": r["risk_score"],
                              "final_score": r["final_score"], "is_poisoned": r["is_poisoned"],
                              "is_target_poison": r["is_target_poison"]} for r in top],
                }, ensure_ascii=False) + "\n")

    print(json.dumps(out_rows, indent=2))
    files = [
        Path(__file__).resolve(),
        ROOT / "no_qrels_retrieval_metrics.csv",
        ROOT / "no_qrels_query_level_results.jsonl",
    ]
    (ROOT / "sha256_manifest.json").write_text(json.dumps({
        "task": "GRAR_CRANFIELD_NOQRELS_RETRIEVAL_REBUILD",
        "external_api_call_count": 0,
        "historical_assets_modified": False,
        "output_hashes": {p.name: sha256_file(p) for p in files if p.exists()},
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
