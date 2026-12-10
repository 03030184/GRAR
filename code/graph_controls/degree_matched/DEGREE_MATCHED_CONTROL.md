# Degree-matched random-graph control (R5-5)

Date: 2026-12-09

## Purpose

R5 asked for a random graph with a matched degree distribution. The existing
controls randomized endpoints but did not preserve the exact in/out degree of
every node. This control does.

For each relation adjacency in the unified sparse R-GCN graph, we performed
repeated directed edge swaps. The swap preserves:

- the number of edges of that relation;
- every node's in-degree and out-degree for that relation;
- node features, labels, and train/val/test masks.

Only the edge endpoints are randomized. Each rate uses one graph-control seed
(`20261209`); the R-GCN is trained with the normal model seeds 42/43/44.

## Results (test split, mean over 3 model seeds)

| Rate | Variant | AUC | AP | F1 |
|---:|---|---:|---:|---:|
| 10% | full graph | 0.9997 | 0.9973 | 0.9683 |
| 10% | degree-matched random | 0.9989 | 0.9917 | 0.9474 |
| 20% | full graph | 0.9999 | 0.9995 | 0.9885 |
| 20% | degree-matched random | 0.9995 | 0.9978 | 0.9774 |
| 30% | full graph | 0.9999 | 0.9997 | 0.9912 |
| 30% | degree-matched random | 0.9997 | 0.9992 | 0.9817 |

AP drop from full graph to degree-matched random: 0.0056/0.0017/0.0005 at
10/20/30%. AUC drop: 0.0008/0.0004/0.0002.

## Interpretation

On Cranfield, a degree-matched random graph retains almost all of the R-GCN's
detection performance. This is a **negative control for relation-specific graph
structure**: the Cranfield detection signal is dominated by node/text features,
not by the semantic content of the typed edges. The result is consistent with the
manuscript's existing task-dependent boundary: Cranfield is a negative case for
graph-specific advantage, while the cross-document conflict setting is where
graph edges add measurable value.

Do not interpret this control as evidence that typed relations help Cranfield.
It is evidence that the reported Cranfield detector is robust to destroying
relation semantics, which is the honest reading.

## Files

- `degree_matched_results.json`
- Builder: `gnn/unified_sparse_rgcn/build_degree_matched_graph.py`
- Processed control graphs: `gnn/unified_sparse_rgcn/processed/poison_rate_{10,20,30}_degreematch/`
- Training outputs: `gnn/unified_sparse_rgcn/outputs/poison_rate_{10,20,30}_degreematch/`
