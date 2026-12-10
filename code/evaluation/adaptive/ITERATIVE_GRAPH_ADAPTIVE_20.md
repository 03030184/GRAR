# Iterative graph-aware adaptive pilot (20 cases)

Date: 2026-12-09

## Protocol

Starting from the 20 Cranfield poison cases, a local Llama-3.2-3B attacker
rewrites each passage for up to three iterations. The prompt supplies the target
false answer, the query, sampled clean context, and the previous local-graph
risk; the attacker is told to keep the false answer while removing query copy,
meta phrases, and entity/phrase overlap with clean context. Each candidate is
scored with the same local Query/Chunk/Entity R-GCN used in the graph pilot.

This is an **iterative graph-aware pilot**, not a full heterogeneous KG rebuild
and not a full attacker-in-the-loop against the complete seven-node graph.

## Result

| Metric | Value |
|---|---:|
| Cases | 20 |
| Mean original local risk | 0.9870 |
| Mean best local risk | 0.9855 |
| Cases with best risk < 0.5 | 0/20 |
| Max iterations | 3 |

The iterative feedback barely changes the local R-GCN score. On this local graph,
content-level rewriting does not evade the risk model; the result is a negative
adaptive finding, not evidence of robust adaptive defense.

## Boundary

- Local Query/Chunk/Entity graph only, not the full heterogeneous KG.
- 20 cases, three iterations, one generator.
- The attacker sees a local risk scalar, not the full graph or training pipeline.
- Do not claim full heterogeneous adaptive robustness or a 1M-scale adaptive run.

## Files

- `run_iterative_graph_adaptive.py`
- `iterative_graph_adaptive_20.jsonl`
- `iterative_graph_adaptive_20_summary.json`
