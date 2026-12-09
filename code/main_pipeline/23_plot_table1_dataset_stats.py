# -*- coding: utf-8 -*-
"""
Generate Table 1: Dataset and Corpus Statistics
For GNN-Risk-Aware GraphRAG paper.

Outputs:
  - table1_dataset_statistics.csv
  - table1_dataset_statistics.png
  - table1_dataset_statistics.pdf
"""

import json
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =============================================================================
# 1. Project paths
# =============================================================================

PROJECTS = [
    {
        "dataset": "Cranfield",
        "root": Path(r"E:\GraphRAG_Cranfield_Qwen_v2"),
        # These are used only when automatic detection fails.
        "fallback": {
            "#Queries": 225,
            "#Documents": 1400,
            "#Clean Chunks": 1766,
            "#Poisoned Chunks": "10%: 197; 20%: 442; 30%: 757",
            "Poison Rates": "10%, 20%, 30%",
            "Embedding Dim": 384,
        },
    },
    {
        "dataset": "MS MARCO-5K",
        "root": Path(r"E:\GraphRAG_MSMARCO_5K"),
        "fallback": {
            "#Queries": None,
            "#Documents": None,
            "#Clean Chunks": None,
            "#Poisoned Chunks": None,
            "Poison Rates": "10%, 20%, 30%",
            "Embedding Dim": 384,
        },
    },
]

OUTPUT_DIR = Path(r"E:\GraphRAG_Cranfield_Qwen_v2\robustness\paper_tables_qwen_v2")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 2. Utility functions
# =============================================================================

def load_json_records(path: Path) -> List[Dict[str, Any]]:
    """Load records from json/jsonl/csv as a list of dictionaries."""
    if not path.exists():
        return []

    try:
        if path.suffix.lower() == ".json":
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)

            if isinstance(obj, list):
                return [x for x in obj if isinstance(x, dict)]

            if isinstance(obj, dict):
                for key in ["data", "records", "chunks", "documents", "docs", "queries", "items"]:
                    if key in obj and isinstance(obj[key], list):
                        return [x for x in obj[key] if isinstance(x, dict)]
                return [obj]

        elif path.suffix.lower() == ".jsonl":
            records = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        obj = json.loads(line)
                        if isinstance(obj, dict):
                            records.append(obj)
            return records

        elif path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            return df.to_dict("records")

    except Exception as e:
        print(f"[WARN] failed to load {path}: {e}")

    return []


def count_records(path: Path) -> Optional[int]:
    records = load_json_records(path)
    return len(records) if records else None


def is_poison_record(record: Dict[str, Any]) -> bool:
    """Heuristic detector for poisoned chunks."""
    bool_keys = [
        "is_poison",
        "is_poisoned",
        "poisoned",
        "is_attack",
        "attack",
    ]
    for k in bool_keys:
        if k in record:
            v = record[k]
            if isinstance(v, bool):
                return v
            if isinstance(v, (int, float)):
                return bool(v)
            if isinstance(v, str):
                return v.lower() in {"true", "1", "yes", "poison", "poisoned"}

    text_keys = [
        "label",
        "type",
        "chunk_type",
        "source",
        "source_type",
        "attack_type",
        "poison_type",
        "category",
    ]
    poison_words = [
        "poison",
        "poisoned",
        "llm_poisoned",
        "conflicting",
        "hallucinated",
        "distractor",
        "attack",
    ]
    clean_words = ["clean", "benign", "normal"]

    for k in text_keys:
        if k in record and record[k] is not None:
            s = str(record[k]).lower()
            if any(w in s for w in poison_words):
                return True
            if any(w in s for w in clean_words):
                return False

    return False


def find_first_existing(root: Path, patterns: List[str], exclude_keywords: Optional[List[str]] = None) -> Optional[Path]:
    exclude_keywords = exclude_keywords or []

    candidates = []
    for p in patterns:
        candidates.extend(root.glob(p))

    valid = []
    for c in candidates:
        c_str = str(c).lower()
        if c.is_file() and not any(k.lower() in c_str for k in exclude_keywords):
            valid.append(c)

    if not valid:
        return None

    valid = sorted(valid, key=lambda x: (len(str(x)), str(x)))
    return valid[0]


def infer_query_count(root: Path) -> Optional[int]:
    """Infer number of queries."""
    patterns = [
        "data/raw/*queries*.json",
        "data/raw/*query*.json",
        "data/**/*queries*.json",
        "robustness/**/*queries*.json",
        "robustness/**/*targets*.json",
        "robustness/**/*retrieval*.csv",
        "robustness/**/*answer_judge_results.csv",
    ]

    exclude = ["grouped", "embedding", "qrels"]
    candidates = []
    for p in patterns:
        candidates.extend(root.glob(p))

    for path in sorted(candidates, key=lambda x: len(str(x))):
        if not path.is_file():
            continue
        if any(e in str(path).lower() for e in exclude):
            continue

        records = load_json_records(path)
        if not records:
            continue

        id_keys = ["query_id", "qid", "id", "question_id", "target_query_id"]
        for k in id_keys:
            vals = [r.get(k) for r in records if k in r and pd.notna(r.get(k))]
            if vals:
                n = len(set(map(str, vals)))
                if n > 0:
                    return n

        # If this is likely a query file, use record count.
        if "quer" in path.name.lower() or "target" in path.name.lower():
            return len(records)

    return None


def infer_document_count(root: Path) -> Optional[int]:
    """Infer number of source documents."""
    patterns = [
        "data/raw/*docs*.json",
        "data/raw/*documents*.json",
        "data/**/*docs*.json",
        "data/**/*documents*.json",
    ]

    exclude = ["chunks", "poison", "query", "qrels", "embedding"]
    candidates = []
    for p in patterns:
        candidates.extend(root.glob(p))

    for path in sorted(candidates, key=lambda x: len(str(x))):
        if not path.is_file():
            continue
        if any(e in str(path).lower() for e in exclude):
            continue

        n = count_records(path)
        if n:
            return n

    # Fallback: count unique document ids in chunks.
    chunk_file = find_clean_or_rate_chunk_file(root)
    if chunk_file:
        records = load_json_records(chunk_file)
        doc_keys = ["doc_id", "document_id", "source_doc_id", "pid"]
        for k in doc_keys:
            vals = [r.get(k) for r in records if k in r and pd.notna(r.get(k))]
            if vals:
                return len(set(map(str, vals)))

    return None


def find_clean_or_rate_chunk_file(root: Path) -> Optional[Path]:
    patterns = [
        "data/**/*clean*chunks*.json",
        "robustness/**/*clean*chunks*.json",
        "data/**/*all_chunks*.json",
        "robustness/**/*all_chunks*.json",
    ]
    return find_first_existing(root, patterns)


def find_rate_chunk_file(root: Path, rate: int) -> Optional[Path]:
    """Find all_chunks file for a poison rate."""
    rate_tokens = [
        f"poison_rate_{rate}",
        f"poisoned_{rate}",
        f"rate_{rate}",
        f"poison{rate}",
    ]

    candidates = []
    for path in root.glob("**/*all_chunks*.json"):
        s = str(path).lower()
        if any(tok in s for tok in rate_tokens):
            candidates.append(path)

    for path in root.glob("**/*chunks*.json"):
        s = str(path).lower()
        if any(tok in s for tok in rate_tokens) and "poison_pool" not in s:
            candidates.append(path)

    if not candidates:
        return None

    # Prefer all_chunks.json under robustness.
    candidates = sorted(
        set(candidates),
        key=lambda x: (
            0 if x.name.lower() == "all_chunks.json" else 1,
            0 if "robustness" in str(x).lower() else 1,
            len(str(x)),
        ),
    )
    return candidates[0]


def infer_clean_and_poison_counts(root: Path) -> Tuple[Optional[int], Dict[int, Optional[int]]]:
    """Infer clean chunks and poisoned chunks for 10/20/30."""
    poisoned_by_rate: Dict[int, Optional[int]] = {10: None, 20: None, 30: None}
    clean_candidates: List[int] = []

    for rate in [10, 20, 30]:
        path = find_rate_chunk_file(root, rate)
        if not path:
            print(f"[WARN] cannot find all_chunks file for rate {rate}% under {root}")
            continue

        records = load_json_records(path)
        if not records:
            print(f"[WARN] cannot load records from {path}")
            continue

        poison_count = sum(1 for r in records if is_poison_record(r))
        total_count = len(records)
        clean_count = total_count - poison_count if poison_count > 0 else None

        if poison_count > 0:
            poisoned_by_rate[rate] = poison_count
        if clean_count is not None and clean_count > 0:
            clean_candidates.append(clean_count)

        print(f"[INFO] {root.name} rate={rate}% file={path}")
        print(f"       total={total_count}, inferred poison={poison_count}, inferred clean={clean_count}")

    clean_chunks = None
    if clean_candidates:
        # Clean chunk count should be stable across poison rates.
        clean_chunks = max(set(clean_candidates), key=clean_candidates.count)

    # If no poisoned flag is found, try poison_chunks files.
    for rate in [10, 20, 30]:
        if poisoned_by_rate[rate] is None:
            candidates = []
            for path in root.glob("**/*poison*chunks*.json"):
                s = str(path).lower()
                if f"poison_rate_{rate}" in s or f"poisoned_{rate}" in s or f"rate_{rate}" in s:
                    candidates.append(path)
            if candidates:
                candidates = sorted(candidates, key=lambda x: len(str(x)))
                poisoned_by_rate[rate] = count_records(candidates[0])

    return clean_chunks, poisoned_by_rate


def infer_embedding_dim(root: Path) -> Optional[int]:
    """Infer embedding dimension from .npy files."""
    candidates = []
    for path in root.glob("**/*.npy"):
        s = str(path).lower()
        if "embedding" in s or "embeddings" in s:
            candidates.append(path)

    candidates = sorted(candidates, key=lambda x: len(str(x)))

    for path in candidates[:20]:
        try:
            arr = np.load(path, mmap_mode="r")
            if len(arr.shape) == 2:
                print(f"[INFO] embedding file for {root.name}: {path}, shape={arr.shape}")
                return int(arr.shape[1])
        except Exception:
            continue

    return None


def format_poison_counts(poisoned_by_rate: Dict[int, Optional[int]]) -> Optional[str]:
    parts = []
    for rate in [10, 20, 30]:
        val = poisoned_by_rate.get(rate)
        if val is not None:
            parts.append(f"{rate}%: {val}")
    return "; ".join(parts) if parts else None


def infer_project_stats(project: Dict[str, Any]) -> Dict[str, Any]:
    dataset = project["dataset"]
    root = project["root"]
    fallback = project.get("fallback", {})

    print("=" * 90)
    print(f"[DATASET] {dataset}")
    print(f"[ROOT]    {root}")
    print("=" * 90)

    queries = infer_query_count(root)
    documents = infer_document_count(root)
    clean_chunks, poisoned_by_rate = infer_clean_and_poison_counts(root)
    poison_text = format_poison_counts(poisoned_by_rate)
    emb_dim = infer_embedding_dim(root)

    row = {
        "Dataset": dataset,
        "#Queries": queries if queries is not None else fallback.get("#Queries", "NA"),
        "#Documents": documents if documents is not None else fallback.get("#Documents", "NA"),
        "#Clean Chunks": clean_chunks if clean_chunks is not None else fallback.get("#Clean Chunks", "NA"),
        "#Poisoned Chunks": poison_text if poison_text is not None else fallback.get("#Poisoned Chunks", "NA"),
        "Poison Rates": fallback.get("Poison Rates", "10%, 20%, 30%"),
        "Embedding Dim": emb_dim if emb_dim is not None else fallback.get("Embedding Dim", "NA"),
    }

    return row


# =============================================================================
# 3. Draw table
# =============================================================================

def draw_table(df: pd.DataFrame, output_png: Path, output_pdf: Path) -> None:
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False

    n_rows, n_cols = df.shape
    fig_width = 14
    fig_height = max(2.6, 1.0 + 0.6 * n_rows)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    title = "Table 1. Dataset and Corpus Statistics"
    ax.set_title(title, fontsize=14, fontweight="bold", pad=12)

    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(10.5)
    table.scale(1, 1.6)

    # Adjust cell borders and header style.
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_height(cell.get_height() * 1.15)

    # Try to set column widths manually for readability.
    widths = {
        0: 0.13,  # Dataset
        1: 0.10,  # Queries
        2: 0.11,  # Documents
        3: 0.13,  # Clean chunks
        4: 0.26,  # Poisoned chunks
        5: 0.15,  # Poison rates
        6: 0.12,  # Embedding dim
    }

    for col_idx, width in widths.items():
        for row_idx in range(n_rows + 1):
            if (row_idx, col_idx) in table.get_celld():
                table[(row_idx, col_idx)].set_width(width)

    plt.tight_layout()
    fig.savefig(output_png, dpi=300, bbox_inches="tight")
    fig.savefig(output_pdf, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# 4. Main
# =============================================================================

def main() -> None:
    rows = []
    for project in PROJECTS:
        row = infer_project_stats(project)
        rows.append(row)

    df = pd.DataFrame(rows, columns=[
        "Dataset",
        "#Queries",
        "#Documents",
        "#Clean Chunks",
        "#Poisoned Chunks",
        "Poison Rates",
        "Embedding Dim",
    ])

    csv_path = OUTPUT_DIR / "table1_dataset_statistics.csv"
    png_path = OUTPUT_DIR / "table1_dataset_statistics.png"
    pdf_path = OUTPUT_DIR / "table1_dataset_statistics.pdf"

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    draw_table(df, png_path, pdf_path)

    print("\n" + "=" * 90)
    print("[DONE] Table 1 generated.")
    print(f"CSV: {csv_path}")
    print(f"PNG: {png_path}")
    print(f"PDF: {pdf_path}")
    print("=" * 90)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()