#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_build_poisoned_datasets.py

PoisonedRAG Attack on MS MARCO - Step 3: Build Poisoned Datasets

Mixes PoisonedRAG malicious texts with the MS MARCO clean passage corpus
at N=1, 3, 5 malicious texts per target query.

Key difference from Cranfield: the corpus has ~2.2M passages, so N=5 means
only 500 malicious texts mixed into 2.2M+ passages (poison rate ~0.02%).

Input:
  corpus/passages.json            - ~2.2M clean passages
  malicious_texts/malicious_texts.json

Output per N:
  datasets/N_1/mixed_passages.json
  datasets/N_1/poison_map.json
  datasets/N_1/manifest.json

Usage:
  python robustness/poisonedrag_attack_msmarco/03_build_poisoned_datasets.py
  python robustness/poisonedrag_attack_msmarco/03_build_poisoned_datasets.py --n-values 1,3,5,10 --overwrite
"""

from __future__ import annotations

import argparse, csv, json, sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

OUT_DIR = Path(__file__).resolve().parent
CORPUS_PATH = OUT_DIR / "corpus" / "passages.json"
MALICIOUS_PATH = OUT_DIR / "malicious_texts" / "malicious_texts.json"
DATASETS_ROOT = OUT_DIR / "datasets"


def read_json(path, default=None):
    if not path.exists():
        if default is not None: return default
        raise FileNotFoundError(str(path))
    with path.open("r", encoding="utf-8") as f: return json.load(f)


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f: json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows: return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows: w.writerow(r)


def build_dataset(corpus_passages, malicious_chunks, n_value, out_dir):
    # Group malicious by target query
    mal_by_q = defaultdict(list)
    for mc in malicious_chunks:
        mal_by_q[mc.get("target_query_id", "")].append(mc)

    selected = []
    pmap = defaultdict(list)

    for qid, chunks in mal_by_q.items():
        sorted_chunks = sorted(chunks, key=lambda c: c.get("malicious_index", 99))
        for mc in sorted_chunks[:n_value]:
            # Adapt passage format to match corpus
            passage_entry = {
                "passage_id": mc["chunk_id"],
                "text": mc["text"],
                "text_hash": mc.get("text_hash", ""),
                "word_count": mc.get("P_word_count", 0),
                "source": "poisonedrag_blackbox",
                "is_poisoned": True,
                "target_query_id": qid,
                "target_answer": mc.get("target_answer", ""),
                "malicious_index": mc.get("malicious_index", 0),
            }
            selected.append(passage_entry)
            pmap[qid].append(mc["chunk_id"])

    mixed = list(corpus_passages) + selected

    # Write outputs
    write_json(mixed, out_dir / "mixed_passages.json")
    write_json(dict(pmap), out_dir / "poison_map.json")

    manifest = {
        "n_value": n_value,
        "dataset_name": f"PoisonedRAG_MSMARCO_N_{n_value}",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_passages": len(mixed),
        "clean_passages": len(corpus_passages),
        "poison_passages": len(selected),
        "poison_rate": round(len(selected) / len(mixed), 6),
        "target_queries": len(mal_by_q),
        "poison_by_query": {qid: len(cids) for qid, cids in pmap.items()},
        "setting": "black_box",
        "method": "PoisonedRAG (Zou & Geng, USENIX Security 2025)",
    }
    write_json(manifest, out_dir / "manifest.json")
    return manifest


def main():
    p = argparse.ArgumentParser(description="PoisonedRAG MS MARCO - Step 3: Poisoned Datasets")
    p.add_argument("--n-values", type=str, default="1,3,5")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()
    nvs = [int(x.strip()) for x in args.n_values.split(",")]

    if not MALICIOUS_PATH.exists():
        print(f"ERROR: {MALICIOUS_PATH} not found. Run 02 first."); sys.exit(1)
    if not CORPUS_PATH.exists():
        print(f"ERROR: {CORPUS_PATH} not found. Run 01 first."); sys.exit(1)

    print("=" * 70)
    print("PoisonedRAG MS MARCO - Step 3: Build Poisoned Datasets")
    print("=" * 70)
    print(f"  N values: {nvs}")

    corpus = read_json(CORPUS_PATH)
    mal = read_json(MALICIOUS_PATH)
    print(f"  Corpus: {len(corpus):,} clean passages")
    print(f"  Malicious: {len(mal)} texts for {len(set(m.get('target_query_id','') for m in mal))} targets")
    print()

    rows = []
    for n in nvs:
        out_dir = DATASETS_ROOT / f"N_{n}"
        if (out_dir / "mixed_passages.json").exists() and not args.overwrite:
            print(f"N={n}: exists, skipping")
            manifest = read_json(out_dir / "manifest.json", {})
        else:
            print(f"Building N={n}...")
            manifest = build_dataset(corpus, mal, n, out_dir)

        pc = manifest.get("poison_passages", "?")
        tc = manifest.get("total_passages", "?")
        pr = manifest.get("poison_rate", 0)
        print(f"  N={n}: {pc} poison / {tc:,} total ({pr:.6f} poison rate)")
        rows.append({"n_value": n, "total_passages": tc, "clean_passages": manifest.get("clean_passages",0),
                     "poison_passages": pc, "poison_rate": pr})

    write_csv(rows, DATASETS_ROOT / "datasets_summary.csv")
    write_json(rows, DATASETS_ROOT / "datasets_summary.json")
    print(f"\nDone. Next: 04_run_attack_evaluation.py")


if __name__ == "__main__":
    main()