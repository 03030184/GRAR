from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import scipy.sparse as sp


ROOT = Path(__file__).resolve().parent
NOQ = ROOT.parents[4] / "revisions" / "major_revision" / "REVIEWER_DRIVEN_REVISION_V1" / "experiments" / "cranfield_no_qrels_ablation_v1" / "processed" / "poison_rate_20_noqrels"
DST = ROOT / "processed"
EMB_DIM = 384
TYPE_DIM = 7

DROP = {
    "no_claim_triple": {"HAS_CLAIM", "REV_HAS_CLAIM", "HAS_TRIPLE", "REV_HAS_TRIPLE"},
    "no_entity": {"MENTIONS", "REV_MENTIONS", "SUBJECT", "REV_SUBJECT", "OBJECT", "REV_OBJECT"},
}


def norm(v):
    v = np.log1p(v.astype(np.float32))
    mx = float(v.max()) if v.size else 0.0
    return v / mx if mx > 0 else v


def build(name: str, drop: set[str]) -> None:
    dst = DST / f"poison_rate_20_{name}"
    dst.mkdir(parents=True, exist_ok=True)
    rel = json.loads((NOQ / "relation_names.json").read_text(encoding="utf-8"))
    drop_idx = sorted(i for i, r in enumerate(rel) if r in drop)
    keep_idx = [i for i in range(len(rel)) if i not in drop_idx]
    new_rel = [rel[i] for i in keep_idx]
    for p in NOQ.iterdir():
        if p.is_file() and p.name != "relation_names.json" and not p.name.startswith("adj_"):
            shutil.copy2(p, dst / p.name)
    (dst / "relation_names.json").write_text(json.dumps(new_rel, indent=2) + "\n", encoding="utf-8")
    for new_i, old_i in enumerate(keep_idx):
        shutil.copy2(NOQ / f"adj_{old_i:03d}.npz", dst / f"adj_{new_i:03d}.npz")
    x = np.load(dst / "node_features.npy")
    n = x.shape[0]
    out_deg = np.zeros(n, dtype=np.float32); in_deg = np.zeros(n, dtype=np.float32)
    for ri in range(len(new_rel)):
        a = sp.load_npz(dst / f"adj_{ri:03d}.npz")
        nnz = (a != 0).astype(np.float32)
        out_deg += np.asarray(nnz.sum(axis=1)).ravel()
        in_deg += np.asarray(nnz.sum(axis=0)).ravel()
    x[:, EMB_DIM+TYPE_DIM+0] = norm(out_deg)
    x[:, EMB_DIM+TYPE_DIM+1] = norm(in_deg)
    x[:, EMB_DIM+TYPE_DIM+2] = 0.0
    np.save(dst / "node_features.npy", x)
    (dst / "relation_ablation_summary.json").write_text(json.dumps({
        "name": name, "dropped": sorted(drop), "original_relations": len(rel), "new_relations": len(new_rel),
        "new_relations": new_rel,
    }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(name, "dropped", sorted(drop), "->", len(new_rel), "relations")


def main():
    for name, drop in DROP.items():
        build(name, drop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
