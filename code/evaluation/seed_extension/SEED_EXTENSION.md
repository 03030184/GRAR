# Seed-extension robustness check (R3-5 / R5-8)

Date: 2026-12-09

The original R-GCN table used model seeds 42/43/44. R5 correctly notes that
three random initializations are limited. We added seeds 45--49, giving eight
model seeds on the same target-query-grouped split. This does not replace
independent data splits or independent attack-generation runs; it only reduces
model-initialization uncertainty.

## Test metrics (mean ± sample std over 8 seeds)

| Rate | AUC | AP | F1 |
|---:|---|---|---|
| 10% | 0.9997 ± 0.0000 | 0.9975 ± 0.0004 | 0.9619 ± 0.0132 |
| 20% | 0.9999 ± 0.0000 | 0.9995 ± 0.0002 | 0.9878 ± 0.0020 |
| 30% | 0.9999 ± 0.0000 | 0.9997 ± 0.0001 | 0.9893 ± 0.0029 |

The seed spread is small for AUC/AP and larger for thresholded F1 at 10%.
The manuscript should report this as a seed-robustness check, while retaining
the caveat that query/split uncertainty is quantified separately by the
query-level bootstrap.

## Files

- `seed_extension_results.json`
- Original outputs: `gnn/unified_sparse_rgcn/outputs/poison_rate_{10,20,30}/`
- Extension outputs: `gnn/unified_sparse_rgcn/outputs/poison_rate_{10,20,30}_seed_extension/`
