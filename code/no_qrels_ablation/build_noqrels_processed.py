from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parent
RATE = sys.argv[1] if len(sys.argv) > 1 else "poison_rate_20"
SRC = ROOT.parents[4] / "gnn" / "unified_sparse_rgcn" / "processed" / RATE
DST = ROOT / "processed" / (RATE + "_noqrels")

DROP = {"RELEVANT_TO", "REV_RELEVANT_TO"}
EMB_DIM = 384
TYPE_DIM = 7
# structural columns within node_features (after emb + type one-hot):
OUT_DEG_COL = EMB_DIM + TYPE_DIM + 0
IN_DEG_COL = EMB_DIM + TYPE_DIM + 1
SEM_DEG_COL = EMB_DIM + TYPE_DIM + 2


def normalize_degrees(vals: np.ndarray) -> np.ndarray:
    vals = np.log1p(vals.astype(np.float32))
    mx = float(vals.max()) if vals.size else 0.0
    return vals / mx if mx > 0 else vals


def main() -> int:
    DST.mkdir(parents=True, exist_ok=True)
    rel = json.loads((SRC / "relation_names.json").read_text(encoding="utf-8"))
    drop_idx = sorted(i for i, r in enumerate(rel) if r in DROP)
    keep_idx = [i for i in range(len(rel)) if i not in drop_idx]
    new_rel = [rel[i] for i in keep_idx]

    # copy non-adjacency, non-relation files verbatim
    for p in SRC.iterdir():
        if p.is_file() and p.name != "relation_names.json" and not p.name.startswith("adj_"):
            shutil.copy2(p, DST / p.name)

    # write new relation_names
    (DST / "relation_names.json").write_text(json.dumps(new_rel, indent=2) + "\n", encoding="utf-8")

    # rebuild adjacency files with new indexing
    for new_i, old_i in enumerate(keep_idx):
        shutil.copy2(SRC / f"adj_{old_i:03d}.npz", DST / f"adj_{new_i:03d}.npz")

    # recompute structural degrees from remaining adjacency matrices only
    x = np.load(DST / "node_features.npy")
    n = x.shape[0]
    out_deg = np.zeros(n, dtype=np.float32)
    in_deg = np.zeros(n, dtype=np.float32)
    for ri in range(len(new_rel)):
        adj = sp.load_npz(DST / f"adj_{ri:03d}.npz")
        nnz = (adj != 0).astype(np.float32)
        out_deg += np.asarray(nnz.sum(axis=1)).ravel()
        in_deg += np.asarray(nnz.sum(axis=0)).ravel()
    x[:, OUT_DEG_COL] = normalize_degrees(out_deg)
    x[:, IN_DEG_COL] = normalize_degrees(in_deg)
    x[:, SEM_DEG_COL] = 0.0
    np.save(DST / "node_features.npy", x)

    summary = {
        "source": str(SRC),
        "destination": str(DST),
        "dropped_relations": [rel[i] for i in drop_idx],
        "original_relation_count": len(rel),
        "new_relation_count": len(new_rel),
        "new_relations": new_rel,
        "structural_features_rebuilt_without_qrels_edges": True,
        "node_features_shape": list(x.shape),
    }
    (DST / "noqrels_build_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
