# Seven node-type feature-isolation ablation (R5 table / R5-5)

Date: 2026-12-09

## Protocol

The unified Cranfield 20% graph has seven node types: Chunk, Claim, Entity,
Triple, Query, Document, and Provider. For each type, we copy the processed graph
and zero the input-feature rows of that type only. Node/edge counts, relation
structure, labels, and the train/val/test split are unchanged. R-GCN is retrained
with seeds 42/43/44.

This is a **feature-isolation** ablation, not a node-removal ablation: the node
and its edges remain in the graph, but its own input features are removed. It
therefore measures how much the detector relies on each type's features.

## Results (20% poisoning, test mean over 3 seeds)

| Variant | AUC | AP | F1 |
|---|---:|---:|---:|
| Full graph | 0.9999 | 0.9995 | 0.9885 |
| Chunk features zeroed | 0.9402 | 0.7275 | 0.7186 |
| Claim features zeroed | 0.9998 | 0.9994 | 0.9885 |
| Entity features zeroed | 0.9998 | 0.9994 | 0.9866 |
| Triple features zeroed | 0.9999 | 0.9995 | 0.9885 |
| Query features zeroed | 0.9999 | 0.9995 | 0.9791 |
| Document features zeroed | 0.9998 | 0.9994 | 0.9885 |
| Provider features zeroed | 0.9998 | 0.9994 | 0.9885 |

## Interpretation

Only Chunk features are necessary for the Cranfield detector; zeroing any single
non-Chunk node type changes AP by at most 0.0001. This is consistent with the
other controls: the Cranfield signal is text/feature-driven, not a demonstrated
relation- or node-type-specific graph effect. The result is reported as a
negative/attribution result and does not support a universal graph claim.

## Files

- `node_type_results.json`
- Builder: `gnn/unified_sparse_rgcn/build_node_type_ablation.py`
- Outputs: `gnn/unified_sparse_rgcn/outputs/poison_rate_20_no_{type}_feat/`
