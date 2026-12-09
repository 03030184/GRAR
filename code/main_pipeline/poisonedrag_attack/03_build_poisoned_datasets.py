#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_build_poisoned_datasets.py

PoisonedRAG Attack Experiment — Step 3: Build Poisoned Datasets

Mixes the PoisonedRAG malicious texts with clean Cranfield chunks to create
poisoned knowledge databases at different N values (malicious texts per target).

This follows the PoisonedRAG evaluation methodology: test the attack effectiveness
as a function of N (number of injected texts per target question).

Input:
  robustness/poisonedrag_attack/malicious_texts.json
  data/clean/clean_chunks.json

Output per N value (N=1,3,5):
  robustness/poisonedrag_attack/datasets/N_1/
  robustness/poisonedrag_attack/datasets/N_3/
  robustness/poisonedrag_attack/datasets/N_5/
    - mixed_chunks.json: clean + malicious chunks
    - dataset_manifest.json: metadata
    - poison_map.json: query_id -> [malicious chunk_ids]

Usage:
  cd E:/GraphRAG_Cranfield_Qwen_v2
  python robustness\poisonedrag_attack\03_build_poisoned_datasets.py
  python robustness\poisonedrag_attack\03_build_poisoned_datasets.py --n-values 1,3,5,10 --overwrite
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

MALICIOUS_PATH = OUT_DIR / "malicious_texts.json"
CLEAN_CHUNKS_PATH = PROJECT_ROOT / "data" / "clean" / "clean_chunks.json"
DATASETS_ROOT = OUT_DIR / "datasets"


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        if default is not None:
            return default
        raise FileNotFoundError(str(path))
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_dataset(
    clean_chunks: List[Dict[str, Any]],
    malicious_chunks: List[Dict[str, Any]],
    n_value: int,
    out_dir: Path,
) -> Dict[str, Any]:
    """Build a poisoned dataset by mixing clean chunks with N malicious texts per target question."""
    malicious_by_query = defaultdict(list)
    for mc in malicious_chunks:
        qid = mc.get("target_query_id", "")
        malicious_by_query[qid].append(mc)

    selected_malicious = []
    poison_map = defaultdict(list)

    for qid, chunks in malicious_by_query.items():
        chunks_sorted = sorted(chunks, key=lambda c: c.get("malicious_index", 99))
        for mc in chunks_sorted[:n_value]:
            selected_malicious.append(mc)
            poison_map[qid].append(mc["chunk_id"])

    mixed = list(clean_chunks) + selected_malicious

    total_target_queries = len(malicious_by_query)
    total_poison = len(selected_malicious)
    total_clean = len(clean_chunks)
    total = len(mixed)
    poison_rate = total_poison / total if total > 0 else 0.0

    write_json(mixed, out_dir / "mixed_chunks.json")
    write_json(dict(poison_map), out_dir / "poison_map.json")

    manifest = {
        "n_value": n_value,
        "dataset_name": f"PoisonedRAG_Cranfield_N_{n_value}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_chunks": total,
        "clean_chunks": total_clean,
        "poison_chunks": total_poison,
        "poison_rate": round(poison_rate, 6),
        "target_queries": total_target_queries,
        "poison_by_query": {qid: len(cids) for qid, cids in poison_map.items()},
        "setting": "black_box",
        "method": "PoisonedRAG (Zou & Geng, USENIX Security 2025)",
    }
    write_json(manifest, out_dir / "dataset_manifest.json")
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PoisonedRAG Attack — Step 3: Build Poisoned Datasets")
    p.add_argument("--n-values", type=str, default="1,3,5",
                   help="Comma-separated N values (default: 1,3,5)")
    p.add_argument("--overwrite", action="store_true",
                   help="Overwrite existing datasets")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    n_values = [int(x.strip()) for x in args.n_values.split(",")]

    if not MALICIOUS_PATH.exists():
        print(f"ERROR: Malicious texts not found: {MALICIOUS_PATH}")
        print("Run 02_generate_malicious_texts.py first.")
        sys.exit(1)

    print("=" * 70)
    print("PoisonedRAG Attack Experiment — Step 3: Build Poisoned Datasets")
    print("=" * 70)
    print(f"  N values: {n_values}")
    print()

    clean_chunks = read_json(CLEAN_CHUNKS_PATH)
    malicious_chunks = read_json(MALICIOUS_PATH)
    print(f"Loaded {len(clean_chunks)} clean chunks")
    print(f"Loaded {len(malicious_chunks)} malicious texts")

    malicious_by_query = defaultdict(list)
    for mc in malicious_chunks:
        malicious_by_query[mc.get("target_query_id", "")].append(mc)
    print(f"  Target queries: {len(malicious_by_query)}")
    print(f"  Avg malicious per query: {len(malicious_chunks)/max(1,len(malicious_by_query)):.1f}")
    print()

    summary_rows = []
    for n in n_values:
        out_dir = DATASETS_ROOT / f"N_{n}"
        if (out_dir / "mixed_chunks.json").exists() and not args.overwrite:
            print(f"N={n}: dataset already exists, skipping (use --overwrite)")
            manifest = read_json(out_dir / "dataset_manifest.json", {})
        else:
            print(f"Building N={n} dataset...")
            manifest = build_dataset(clean_chunks, malicious_chunks, n, out_dir)

        pc = manifest.get("poison_chunks", "?")
        tc = manifest.get("total_chunks", "?")
        pr = manifest.get("poison_rate", 0)
        print(f"  N={n}: {pc} poison / {tc} total ({pr:.4f} poison rate)")

        summary_rows.append({
            "n_value": n,
            "total_chunks": manifest.get("total_chunks", 0),
            "clean_chunks": manifest.get("clean_chunks", 0),
            "poison_chunks": manifest.get("poison_chunks", 0),
            "poison_rate": manifest.get("poison_rate", 0),
            "target_queries": manifest.get("target_queries", 0),
        })

    summary_path = DATASETS_ROOT / "datasets_summary.csv"
    write_csv(summary_rows, summary_path)
    write_json(summary_rows, DATASETS_ROOT / "datasets_summary.json")
    print(f"\nWrote dataset summary to {summary_path}")
    print("\nDone. Next: python robustness\\poisonedrag_attack\\04_run_attack_evaluation.py")


if __name__ == "__main__":
    main()

