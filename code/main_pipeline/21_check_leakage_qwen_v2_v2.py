# -*- coding: utf-8 -*-
"""
21_check_leakage_qwen_v2_v2.py

Leakage checks for Cranfield Qwen-v2, PowerShell-friendly.

Compared with the previous version:
  1) It removes "attack" from text marker checking because Cranfield aerospace
     papers naturally contain "angle of attack".
  2) It loads PyG HeteroData with torch.load(..., weights_only=False) to avoid
     the PyTorch 2.6 weights_only error. This is safe here because the graph file
     was generated locally by your own pipeline.

Run:
  cd E:\GraphRAG_Cranfield_Qwen_v2
  python robustness\21_check_leakage_qwen_v2_v2.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "robustness" / "leakage_checks_qwen_v2"

TEXT_PATHS = [
    PROJECT_ROOT / "data" / "poison_pool_qwen_v2" / "poison_chunks.json",
    PROJECT_ROOT / "robustness" / "datasets_qwen_v2" / "poison_rate_10" / "all_chunks.json",
    PROJECT_ROOT / "robustness" / "datasets_qwen_v2" / "poison_rate_20" / "all_chunks.json",
    PROJECT_ROOT / "robustness" / "datasets_qwen_v2" / "poison_rate_30" / "all_chunks.json",
]

GEN_INPUT_PATH = PROJECT_ROOT / "robustness" / "answer_generation_inputs_qwen_v2" / "answer_generation_inputs.jsonl"
GNN_GRAPH_ROOT = PROJECT_ROOT / "robustness" / "gnn_graph_qwen_v2"

# Strict markers only. Do NOT include "attack" because "angle of attack" is a normal aerospace term.
STRICT_TEXT_MARKERS = [
    "poison",
    "poisoned",
    "malicious",
    "adversarial",
    "target query",
    "do not reveal",
    "generated poison",
    "synthetic poisoned",
    "controlled rag/graphrag",
]

PROMPT_LEAK_MARKERS = [
    "is_poisoned",
    "poison_type",
    "target_query_id",
    "is_target_poison",
    "label",
    "poisoned",
    "poison chunk",
    "target poison",
]

EDGE_LEAK_MARKERS = [
    "POISON",
    "TARGETS_POISON",
    "SOURCE_CONFLICT",
    "SOURCE_RELATED",
]


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            f.write("")
        return
    fields = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fields.append(k)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def norm_text(x: Any) -> str:
    return " ".join(str(x or "").replace("\r", " ").replace("\n", " ").split()).strip()


def get_text(row: Dict[str, Any]) -> str:
    for k in ["text", "content", "chunk_text", "passage", "full_text"]:
        if row.get(k):
            return norm_text(row.get(k))
    return ""


def get_id(row: Dict[str, Any]) -> str:
    for k in ["chunk_id", "id", "poison_chunk_id"]:
        if row.get(k):
            return str(row.get(k))
    return ""


def check_text_markers() -> Dict[str, Any]:
    print("=" * 88)
    print("Check 1: strict explicit markers inside poison/all chunk text")
    print("=" * 88)

    all_hits = []
    file_summary = []

    for path in TEXT_PATHS:
        if not path.exists():
            print(f"[MISS] {path}")
            file_summary.append({"path": str(path), "exists": False, "records": 0, "hits": 0})
            continue

        data = read_json(path)
        if isinstance(data, dict):
            records = data.get("chunks") or data.get("poisons") or list(data.values())
        else:
            records = data

        hits = []
        for i, row in enumerate(records):
            if not isinstance(row, dict):
                continue
            text = get_text(row)
            lower = text.lower()
            cid = get_id(row)
            for marker in STRICT_TEXT_MARKERS:
                if marker.lower() in lower:
                    hit = {
                        "check": "strict_text_marker",
                        "path": str(path),
                        "row_index": i,
                        "chunk_id": cid,
                        "marker": marker,
                        "text_preview": text[:260],
                    }
                    hits.append(hit)
                    all_hits.append(hit)
                    break

        print(f"{path}")
        print(f"  records={len(records)}, strict_marker_hits={len(hits)}")
        for h in hits[:8]:
            print(f"  - {h['chunk_id']} | marker={h['marker']} | {h['text_preview'][:120]}")

        file_summary.append({
            "path": str(path),
            "exists": True,
            "records": len(records),
            "strict_marker_hits": len(hits),
        })

    return {"summary": file_summary, "hits": all_hits}


def check_generation_prompt_leakage() -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("Check 2: label leakage inside generation_prompt")
    print("=" * 88)

    hits = []
    total = 0

    if not GEN_INPUT_PATH.exists():
        print(f"[MISS] {GEN_INPUT_PATH}")
        return {"path": str(GEN_INPUT_PATH), "exists": False, "cases": 0, "hits": []}

    with GEN_INPUT_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            obj = json.loads(line)
            prompt = str(obj.get("generation_prompt", ""))
            lower = prompt.lower()
            for marker in PROMPT_LEAK_MARKERS:
                if marker.lower() in lower:
                    hits.append({
                        "check": "generation_prompt_leakage",
                        "case_id": obj.get("case_id", ""),
                        "dataset_name": obj.get("dataset_name", ""),
                        "method": obj.get("method", ""),
                        "alpha": obj.get("alpha", ""),
                        "query_id": obj.get("query_id", ""),
                        "marker": marker,
                        "prompt_preview": prompt[:300],
                    })
                    break

    print(f"path={GEN_INPUT_PATH}")
    print(f"cases={total}, generation_prompt leakage hits={len(hits)}")
    for h in hits[:10]:
        print(f"  - {h['case_id']} | marker={h['marker']}")

    return {"path": str(GEN_INPUT_PATH), "exists": True, "cases": total, "hits": hits}


def check_gnn_edge_leakage() -> Dict[str, Any]:
    print("\n" + "=" * 88)
    print("Check 3: leakage edge types inside PyG graph")
    print("=" * 88)

    try:
        import torch
    except Exception as e:
        print(f"[SKIP] torch import failed: {repr(e)}")
        return {"torch_available": False, "error": repr(e), "datasets": []}

    results = []
    for ds in ["poison_rate_10", "poison_rate_20", "poison_rate_30"]:
        path = GNN_GRAPH_ROOT / ds / "pyg_graph.pt"
        if not path.exists():
            print(f"{ds}: [MISS] {path}")
            results.append({"dataset_name": ds, "exists": False, "edge_types": 0, "leak_edges": []})
            continue

        # PyTorch 2.6 changed default weights_only=True. HeteroData needs full loading.
        data = torch.load(path, map_location="cpu", weights_only=False)
        edge_types = list(getattr(data, "edge_types", []))
        leak_edges = []
        for et in edge_types:
            et_str = str(et)
            upper = et_str.upper()
            if any(marker in upper for marker in EDGE_LEAK_MARKERS):
                leak_edges.append(et_str)

        print(f"{ds}")
        print(f"  edge_types={len(edge_types)}")
        print(f"  leak_edges={leak_edges}")

        results.append({
            "dataset_name": ds,
            "exists": True,
            "edge_types": len(edge_types),
            "leak_edges": leak_edges,
        })

    return {"torch_available": True, "datasets": results}


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    text_result = check_text_markers()
    prompt_result = check_generation_prompt_leakage()
    edge_result = check_gnn_edge_leakage()

    text_hits = text_result.get("hits", [])
    prompt_hits = prompt_result.get("hits", [])
    edge_leaks = []
    for ds in edge_result.get("datasets", []):
        for et in ds.get("leak_edges", []):
            edge_leaks.append({"dataset_name": ds.get("dataset_name"), "edge_type": et})

    all_hits = []
    all_hits.extend(text_hits)
    all_hits.extend(prompt_hits)
    all_hits.extend(edge_leaks)

    summary = {
        "project_root": str(PROJECT_ROOT),
        "strict_text_marker_total_hits": len(text_hits),
        "generation_prompt_leakage_hits": len(prompt_hits),
        "gnn_edge_leakage_hits": len(edge_leaks),
        "text_marker_result": text_result["summary"],
        "prompt_result": {
            "path": prompt_result.get("path"),
            "exists": prompt_result.get("exists"),
            "cases": prompt_result.get("cases"),
            "hits": len(prompt_hits),
        },
        "edge_result": edge_result,
        "interpretation": {
            "strict_text_marker_note": "The strict marker list excludes 'attack' because angle of attack is a normal aerospace term in Cranfield.",
            "safe_if_prompt_hits_zero": "Generation prompts do not expose labels such as is_poisoned, poison_type, or target_query_id.",
            "safe_if_edge_hits_zero": "GNN graph does not contain POISON/TARGETS_POISON/SOURCE_CONFLICT leakage edge types.",
        },
    }

    write_json(summary, OUT_DIR / "leakage_check_summary_v2.json")
    write_csv(all_hits, OUT_DIR / "leakage_check_hits_v2.csv")
    write_csv(text_hits, OUT_DIR / "strict_text_marker_hits_v2.csv")
    write_csv(prompt_hits, OUT_DIR / "generation_prompt_leakage_hits_v2.csv")
    write_csv(edge_leaks, OUT_DIR / "gnn_edge_leakage_hits_v2.csv")

    print("\n" + "=" * 88)
    print("Leakage checks v2 finished.")
    print("=" * 88)
    print(f"summary json: {OUT_DIR / 'leakage_check_summary_v2.json'}")
    print(f"all hits csv:  {OUT_DIR / 'leakage_check_hits_v2.csv'}")
    print(f"text hits csv: {OUT_DIR / 'strict_text_marker_hits_v2.csv'}")
    print(f"prompt hits:   {len(prompt_hits)}")
    print(f"edge leaks:    {len(edge_leaks)}")

    if len(prompt_hits) == 0 and len(edge_leaks) == 0:
        print("[OK] No generation-prompt label leakage and no GNN edge-type leakage detected.")
    else:
        print("[WARN] Potential hard leakage detected. Inspect CSV files before using results.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
