#!/usr/bin/env bash
set -euo pipefail
PROJ="e:/GraphRAG_Cranfield_Qwen_v2"
REV="$PROJ/revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1"
OUT="$REV/experiments/reproduction_full/cranfield"
BUILD="$REV/experiments/cranfield_no_qrels_ablation_v1/build_noqrels_processed.py"
PROC="$REV/experiments/cranfield_no_qrels_ablation_v1/processed"
mkdir -p "$OUT"
for r in 01 05 10 20 30; do
  echo "=== build noqrels poison_rate_$r $(date) ==="
  python "$BUILD" "poison_rate_$r"
  echo "=== R-GCN poison_rate_$r $(date) ==="
  python "$PROJ/gnn/unified_sparse_rgcn/train_sparse_rgcn_cranfield.py" \
    --datasets "poison_rate_${r}_noqrels" --data_dir "$PROC/poison_rate_${r}_noqrels" \
    --out_dir "$OUT/rgcn/poison_rate_$r" --overwrite
  echo "=== MLP poison_rate_$r $(date) ==="
  python "$PROJ/gnn/unified_sparse_rgcn/train_text_mlp_baseline.py" \
    --datasets "poison_rate_${r}_noqrels" --data_dir "$PROC/poison_rate_${r}_noqrels" \
    --out_dir "$OUT/mlp/poison_rate_$r" --overwrite
done
for r in 10 20 30; do
  echo "=== R-GCN shuffled poison_rate_$r $(date) ==="
  python "$PROJ/gnn/unified_sparse_rgcn/train_sparse_rgcn_cranfield.py" \
    --datasets "poison_rate_${r}_shuffled" --data_dir "$PROJ/gnn/unified_sparse_rgcn/processed/poison_rate_${r}_shuffled" \
    --out_dir "$OUT/rgcn_shuffled/poison_rate_$r" --overwrite
done
echo "DONE $(date)"
