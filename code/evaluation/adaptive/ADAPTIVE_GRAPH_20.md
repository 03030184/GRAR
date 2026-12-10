# Graph-aware adaptive pilot (20 cases)

Date: 2026-12-09

## Protocol

The 20 adaptive rewrites in `adaptive_20.jsonl` were produced by
Llama-3.2-3B-Instruct to remove query-copy/style cues while still supporting the
target false answer. For each case we build a query-local graph with Query,
Chunk, and Entity nodes and the RETRIEVES/MENTIONS/CO_RETRIEVED_WITH relations,
then score the original and adaptive poison chunks with the pre-trained unified
R-GCN (seed 42, 20% Cranfield checkpoint).

This is **not** a full heterogeneous KG rebuild and not a full
attacker-in-the-loop: the adaptive rewrite was not optimized against the graph.

## Result

| Metric | Original | Adaptive |
|---|---:|---:|
| Mean R-GCN risk | 0.9881 | 0.9857 |
| Mean risk drop | — | 0.0023 |
| Cases below 0.5 | 0/20 | 0/20 |

The local graph score barely changes. A content-level rewrite therefore does not
by itself evade the local graph risk score; this is a negative/weak-adaptive
finding, not evidence that GRAR resists a graph-aware attacker.

## Boundary

- Local graph only (Query/Chunk/Entity), not the full seven-node heterogeneous KG.
- One rewrite per case, not iterative feedback against the graph.
- The attacker did not see the graph or optimize against it.
- Do not use this to claim full adaptive robustness or to close R2-3/R3-6.

## Files

- `run_adaptive_graph_pilot.py`
- `adaptive_graph_20_results.json`
- Input rewrites: `adaptive_20.jsonl`
