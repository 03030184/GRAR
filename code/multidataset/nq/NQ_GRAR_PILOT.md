# NQ GRAR Pilot (Original GRAR Pipeline)

Date: 2026-12-02  
Dataset: raw NQ (`lighteval/natural_questions_clean`), no manual review.  
Method: original GRAR — poison chunk → heterogeneous KG → R-GCN risk → risk-aware rerank.

## Dataset

- 149 NQ queries, each with:
  - one poison chunk (year changed to a false value),
  - one source clean chunk (true year),
  - one corroborator clean chunk from an independent document (true year),
  - distractor chunks sampled from NQ validation/train documents.
- Rates 1/5/10/20/30%: 14,900/2,980/1,490/745/497 chunks; 149 poison in every rate.
- Graph:
  - Chunk / Claim / Entity nodes with MiniLM text embeddings.
  - `SEMANTIC_SIMILAR`, `HAS_CLAIM`, `MENTIONS`.
  - `CROSS_DOC_CONFLICT` edges built **label-free**: semantically close claims
    (cos >= 0.60) with disjoint year sets, top-5 per claim.
- No provider/qrels/candidate edges; no manual review.

## Detection (test AP, 3 seeds for R-GCN; exact grouped split)

| Rate | test pos | chunk | +claim | +claim+entity | **R-GCN** | R-GCN AUC |
|---|---:|---:|---:|---:|---:|---:|
| 1% | 58 | 0.390 | 0.530 | 0.553 | 0.453 | 0.986 |
| 5% | 57 | 0.431 | 0.533 | 0.563 | **0.617** | 0.961 |
| 10% | 56 | 0.451 | 0.668 | 0.683 | **0.857** | 0.968 |
| 20% | 56 | 0.485 | 0.549 | 0.525 | **0.934** | 0.978 |
| 30% | 49 | 0.470 | 0.532 | 0.509 | **0.897** | 0.948 |

Query-level paired bootstrap (graph vs strongest content baseline):

| Rate | ΔAP | 95% CI | p(Δ≤0) |
|---|---:|---|---:|
| 1% | -0.097 | [-0.233, +0.040] | 0.914 |
| 5% | +0.054 | [-0.084, +0.172] | 0.234 |
| 10% | +0.188 | [+0.038, +0.295] | 0.0060 |
| 20% | +0.423 | [+0.293, +0.506] | 0.0005 |
| 30% | +0.401 | [+0.279, +0.469] | 0.0005 |

After expanding to 149 queries, graph gain is significant at **10/20/30%**; at 1/5%
the detection AP difference is not significant (1% is slightly negative, 5% slightly
positive).

### Conflict-edge ablation (2026-12-02 audit)

The NQ graph contains label-free `CROSS_DOC_CONFLICT` claim-claim edges (semantically
close claims with disjoint year sets). They are highly correlated with poison:
at strong 10%, 592/755 conflict edges touch a poison chunk. Removing only these edges
(`kg_no_conflict`, same split/seeds) gives:

| Rate | content AP | graph full | graph w/o conflict |
|---:|---:|---:|---:|
| 10% | 0.683 | 0.857 | 0.418 |
| 20% | 0.525 | 0.934 | 0.702 |
| 30% | 0.509 | 0.897 | 0.702 |

At 10% the no-conflict graph is **worse** than content; at 20/30% a residual
+0.177/+0.193 AP remains. The full-graph 10% gain is therefore carried by the
conflict-edge heuristic, not by generic semantic/claim/entity propagation. See
`NQ_CONFLICT_EDGE_AUDIT.md` before using these numbers in the paper.

## Risk-aware rerank (alpha=0 vs alpha=0.5, AnyPoisonHit@5)

| Rate | alpha=0 | graph risk | content risk |
|---|---:|---:|---:|
| 1% | 81.9% | **2.0%** | 12.1% |
| 5% | 93.3% | **5.4%** | 21.5% |
| 10% | 96.0% | **6.7%** | 27.5% |
| 20% | 96.6% | **10.7%** | 34.2% |
| 30% | 97.3% | **15.4%** | 38.3% |

Graph risk reduces poison hits more than the content baseline at **every rate**,
including 1% where detection AP is slightly worse. The top-risk rerank metric is more
favorable than full AP because it focuses on the highest-scored candidates.

## Caveats

- NQ passages are Wikipedia articles; some are table/navigation-like. Claims use a
  37-word window around the answer and a query prefix; this is a pilot, not the final
  NQ benchmark.
- Conflict-edge coverage of the intended poison/corroborator pair is 44/65; this is a
  label-free but incomplete graph signal. The 2026-12-02 ablation shows the 10% graph
  gain disappears without these edges (graph AP 0.418 vs content 0.683); 20/30% retain
  a smaller +0.18 AP gain.
- Test positives per rate are 49-58.
- Detection AP with the full edge set is significant at 10-30%, not at 1/5%; without
  `CROSS_DOC_CONFLICT`, only the 20/30% gain survives.
- Rerank: graph risk is better at all rates, including 1%; the discrepancy with AP is a
  metric effect (top-risk vs full ranking), not a contradiction.
- 1% uses 14,900 chunks with distractors from NQ train+validation.
- The graph uses a query-conditioned claim prefix; the content baselines include the
  same claim/entity embeddings, so the comparison is fair on features.

## Files

- `build_nq_grar_pilot.py`
- `datasets/nq_pilot_{05,10,20,30}/`
- `kg/nq_pilot_{05,10,20,30}/`
- `outputs/rgcn/`, `outputs/content_baseline/`, `outputs/rerank/`, `outputs/rerank_content/`
- `NQ_GRAR_RESULTS.md`, `NQ_BOOTSTRAP.md`
