#!/usr/bin/env bash
set -euo pipefail
MS="E:/GraphRAG_MSMARCO_5K"
REV="e:/GraphRAG_Cranfield_Qwen_v2/revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1"
OUT="$REV/experiments/reproduction_full/msmarco"
mkdir -p "$OUT"
for r in 01 05 10 20 30; do
  echo "=== MS MARCO R-GCN poison_rate_$r $(date) ==="
  python "$MS/robustness/12_train_rgcn_risk_detector_qwen_v2.py" \
    --datasets "poison_rate_$r" --out-dir "$OUT/rgcn" --overwrite
  echo "=== MS MARCO MLP poison_rate_$r $(date) ==="
  python "$MS/robustness/12b_train_text_mlp_baseline_qwen_v2.py" \
    --datasets "poison_rate_$r" --out-dir "$OUT/mlp" --overwrite
  echo "=== MS MARCO R-GCN shuffled poison_rate_$r $(date) ==="
  python "$MS/robustness/12_train_rgcn_risk_detector_qwen_v2.py" \
    --datasets "poison_rate_$r" --shuffle_relations --out-dir "$OUT/rgcn_shuffled" --overwrite
done
echo "DONE $(date)"
