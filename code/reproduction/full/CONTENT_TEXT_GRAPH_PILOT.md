# Content-Text Graph Pilot (MS MARCO)

Date: 2026-12-01  
Goal: test whether adding claim/triple/entity **text embeddings** and a degree-matched
content graph can make the graph model beat a strong text baseline.

## Graph built

`msmarco/kg_content_text/{rate}`:

- chunk-chunk `SEMANTIC_SIMILAR` edges
- exactly one `HAS_CLAIM` and one `HAS_TRIPLE` per chunk (degree-matched)
- up to 3 `MENTIONS` edges per chunk, matched by entity-name substring in chunk text
- no provider, document, query, candidate, target, conflict, or poison-construction edges
- every kept node gets a MiniLM embedding of its own text (`node_embeddings.npy`)

This removes the known construction fingerprints (provider, MENTIONS-only-poison,
claim/triple chunk degree, candidate absence) and gives non-chunk nodes real text
features.

## Results (exact target-query grouped split, seed 20260511)

MS MARCO, test AP:

| Rate | chunk-only MLP (old) | semantic graph R-GCN | **concat content logistic** | R-GCN content-text* | gated graph** |
|---|---|---|---|---|---|
| 1% | 0.2173 | 0.0414 | **0.6954** | 0.0148 | 0.011-0.149 |
| 5% | 0.4637 | 0.0987 | **0.9288** | 0.6782 | 0.060-0.665 |

\* Best R-GCN config found: hidden 32, residual, no pos-weight, AP-based early stopping,
200 epochs; 1% is one seed, 5% one seed. Other configs were worse.
\** Gated content+graph model, 3 seeds; highly seed-sensitive and never above the
content-only logistic.

Concat content features are `[chunk, chosen claim, chosen triple, mean entity]` MiniLM
embeddings (1536-d), logistic regression with C=1.0. Adding graph-neighbor features
(semantic or shared claim/triple/entity) **lowered** AP (1%: 0.537 -> 0.376/0.381;
5%: 0.863 -> 0.821/0.772 in GroupKFold; same direction on the fixed split).

## Source-grouped split check

The target-query grouped split does not keep a poison chunk with its clean source chunk.
At 1%, 7/10 test poison chunks have their source clean chunk in train; at 5%, 36/54.
This can inflate content detection.

Re-evaluating the concat content logistic with a **source-grouped split** (poison and its
source clean chunk in the same partition; clean-only chunks as their own groups):

| Rate | Target-query split AP | Source-grouped AP (C=1) |
|---|---|---|
| 1% | 0.6954 | **0.4272** |
| 5% | 0.9288 | **0.8798** |

The content signal survives, but the 1% number drops substantially. All graph-vs-text
claims must use the source-grouped split.

## Interpretation

1. **The text-embedding idea works.** Claim/triple/entity text raises content-only AP
   from 0.217/0.464 (chunk text MLP) to 0.695/0.929 at 1/5% under the target-query split,
   or 0.427/0.880 under the stricter source-grouped split. This is the strongest
   content-based detector so far; use the source-grouped numbers as the defensible ones.
2. **The graph edges do not add value in this benchmark.** The only edges available are
   within-chunk (the chunk's own claim/triple/entity) or semantic near-neighbors. The
   former is already in the concat features; the latter dilutes the signal. Removing
   graph aggregation improves AP.
3. **Graph > MLP is not demonstrated.** A graph model can match the content model at
   best (5%), and collapses at 1%. The current benchmark has no complementary graph
   evidence that is not also a poison-construction artifact.

## Additional graph attempts (all negative)

Under the source-grouped split, base content logistic test AP is 0.427 (1%) / 0.880 (5%).
All graph variants were compared on the same split:

| Variant | 1% AP | 5% AP |
|---|---|---|
| content concat logistic | **0.4272** | **0.8798** |
| + semantic/shared neighbor features | lower | lower |
| gated content+graph (3 seeds) | 0.011-0.149 | 0.060-0.665 |
| risk-propagation meta-model | 0.103-0.106 | 0.837-0.841 |

The graph never improves over the content-only model. The neighbor features dilute the
within-chunk claim/triple signal, and the gate does not find a stable use for graph
neighbors.

## What would be needed to prove graph value

- Cross-chunk evidence that is not label leakage: claim conflicts between different
  chunks, source reputation/provenance assigned independently of poison labels, shared
  authorship/citation, temporal inconsistency.
- A benchmark where clean chunks have the same provider/document/claim-degree
  distribution as poison; otherwise structural edges remain artifacts.
- A model that starts from the strong concat content baseline and uses graph only as a
  residual/gate; report both with identical splits and seeds.

## Files

- `build_msmarco_content_text.py`
- `gated_graph_content.py`
- `msmarco/kg_content_text/{rate}/`
- `msmarco/rgcn_content_text_sweep/`
- `gated_graph_content_results.json`
