#!/usr/bin/env bash
set -euo pipefail
PROJ="e:/GraphRAG_Cranfield_Qwen_v2"
REV="$PROJ/revisions/major_revision/REVIEWER_DRIVEN_REVISION_V1"
MS="E:/GraphRAG_MSMARCO_5K"
OUT="$REV/experiments/reproduction_full/msmarco/retrieval"
mkdir -p "$OUT"
for r in 01 05 10 20 30; do
  echo "=== MS MARCO R-GCN retrieval poison_rate_$r $(date) ==="
  python "$PROJ/robustness/unified_expansion_rerank.py" --datasets "poison_rate_$r" \
    --dataset-root "$MS/robustness/datasets_qwen_v2" --kg-root "$MS/robustness/kg_qwen_v2" \
    --risk-root "$REV/experiments/reproduction_full/msmarco/rgcn" \
    --out-dir "$OUT/rgcn/poison_rate_$r" --method repro_rgcn --alphas 0.0 0.5
  echo "=== MS MARCO MLP retrieval poison_rate_$r $(date) ==="
  python "$PROJ/robustness/unified_expansion_rerank.py" --datasets "poison_rate_$r" \
    --dataset-root "$MS/robustness/datasets_qwen_v2" --kg-root "$MS/robustness/kg_qwen_v2" \
    --risk-root "$REV/experiments/reproduction_full/msmarco/mlp" --risk-subdir mlp_textonly \
    --out-dir "$OUT/mlp/poison_rate_$r" --method repro_mlp --alphas 0.0 0.5
  echo "=== MS MARCO shuffled retrieval poison_rate_$r $(date) ==="
  python "$PROJ/robustness/unified_expansion_rerank.py" --datasets "poison_rate_$r" \
    --dataset-root "$MS/robustness/datasets_qwen_v2" --kg-root "$MS/robustness/kg_qwen_v2" \
    --risk-root "$REV/experiments/reproduction_full/msmarco/rgcn_shuffled" \
    --out-dir "$OUT/rgcn_shuffled/poison_rate_$r" --method repro_shuffled --alphas 0.0 0.5
done
echo "DONE $(date)"
