# -*- coding: utf-8 -*-
"""
04_diagnose_topk_source_files.py

Purpose:
    Find which Cranfield files contain Top-K evidence / context chunk IDs.
"""

import csv
import json
from pathlib import Path


ROOT = Path(".").resolve()
ROBUSTNESS = ROOT / "robustness"

KEYWORDS = [
    "context_chunk",
    "context_chunks",
    "context_chunk_ids",
    "chunk_ids",
    "retrieved_chunk",
    "retrieved_chunks",
    "evidence",
    "evidence_ids",
    "top_k",
    "topk",
    "contexts",
    "context_texts",
]

CANDIDATE_NAME_PATTERNS = [
    "answer_generation",
    "generation_inputs",
    "inputs",
    "context",
    "retrieval_details",
    "graphrag_details",
    "details_top50",
]


def read_csv_head(path, n=2):
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = []
            for i, row in enumerate(reader):
                rows.append(row)
                if i + 1 >= n:
                    break
            return reader.fieldnames or [], rows
    except Exception as e:
        return [], [{"ERROR": str(e)}]


def read_jsonl_head(path, n=2):
    rows = []
    try:
        with path.open("r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
                if len(rows) >= n:
                    break
        cols = sorted(set().union(*[r.keys() for r in rows])) if rows else []
        return cols, rows
    except Exception as e:
        return [], [{"ERROR": str(e)}]


def read_json_head(path):
    try:
        with path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            rows = [x for x in obj[:2] if isinstance(x, dict)]
            cols = sorted(set().union(*[r.keys() for r in rows])) if rows else []
            return cols, rows
        if isinstance(obj, dict):
            for key in ["records", "results", "data", "items", "rows"]:
                if isinstance(obj.get(key), list):
                    rows = [x for x in obj[key][:2] if isinstance(x, dict)]
                    cols = sorted(set().union(*[r.keys() for r in rows])) if rows else []
                    return cols, rows
            return list(obj.keys()), [obj]
    except Exception as e:
        return [], [{"ERROR": str(e)}]
    return [], []


def load_head(path):
    if path.suffix.lower() == ".csv":
        return read_csv_head(path)
    if path.suffix.lower() == ".jsonl":
        return read_jsonl_head(path)
    if path.suffix.lower() == ".json":
        return read_json_head(path)
    return [], []


def main():
    print("=" * 100)
    print("Diagnose Top-K evidence source files")
    print("=" * 100)
    print("root:", ROOT)
    print("-" * 100)

    files = []
    for p in ROBUSTNESS.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in [".csv", ".jsonl", ".json"]:
            continue
        full = str(p).lower()
        name_hit = any(pattern in full for pattern in CANDIDATE_NAME_PATTERNS)
        if name_hit:
            files.append(p)

    print("candidate files:", len(files))
    print("-" * 100)

    useful = []

    for p in sorted(files):
        cols, rows = load_head(p)
        col_text = " ".join(cols).lower()
        has_topk_col = any(k in col_text for k in KEYWORDS)

        if has_topk_col:
            useful.append(p)
            print("[POSSIBLE TOP-K SOURCE]")
            print("file:", p.relative_to(ROOT))
            print("columns:", cols)
            print("head:")
            for row in rows[:1]:
                compact = {}
                for k, v in row.items():
                    if k in cols:
                        sv = str(v)
                        compact[k] = sv[:300] + ("..." if len(sv) > 300 else "")
                print(json.dumps(compact, ensure_ascii=False, indent=2))
            print("-" * 100)

    print("possible top-k source files:", len(useful))
    for p in useful:
        print(" -", p.relative_to(ROOT))


if __name__ == "__main__":
    main()
