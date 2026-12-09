#!/usr/bin/env bash
set -euo pipefail
PROJ="e:/GraphRAG_Cranfield_Qwen_v2"
REV="$PROJ/revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1"
OUT="$REV/experiments/reproduction_full/cranfield/retrieval"
mkdir -p "$OUT"
for r in 01 05 10 20 30; do
  echo "=== R-GCN retrieval poison_rate_$r $(date) ==="
  python "$PROJ/robustness/unified_expansion_rerank.py" --datasets "poison_rate_$r" \
    --dataset-root "$PROJ/robustness/datasets_qwen_v2" --kg-root "$PROJ/robustness/kg_qwen_v2" \
    --risk-root "$REV/experiments/reproduction_full/cranfield/rgcn" \
    --out-dir "$OUT/rgcn/poison_rate_$r" --method repro_rgcn --alphas 0.0 0.5
  echo "=== MLP retrieval poison_rate_$r $(date) ==="
  python "$PROJ/robustness/unified_expansion_rerank.py" --datasets "poison_rate_$r" \
    --dataset-root "$PROJ/robustness/datasets_qwen_v2" --kg-root "$PROJ/robustness/kg_qwen_v2" \
    --risk-root "$REV/experiments/reproduction_full/cranfield/mlp" --risk-subdir mlp_textonly \
    --out-dir "$OUT/mlp/poison_rate_$r" --method repro_mlp --alphas 0.0 0.5
done
for r in 10 20 30; do
  echo "=== shuffled retrieval poison_rate_$r $(date) ==="
  python "$PROJ/robustness/unified_expansion_rerank.py" --datasets "poison_rate_$r" \
    --dataset-root "$PROJ/robustness/datasets_qwen_v2" --kg-root "$PROJ/robustness/kg_qwen_v2" \
    --risk-root "$REV/experiments/reproduction_full/cranfield/rgcn_shuffled" \
    --out-dir "$OUT/rgcn_shuffled/poison_rate_$r" --method repro_shuffled --alphas 0.0 0.5
done
echo "DONE $(date)"
