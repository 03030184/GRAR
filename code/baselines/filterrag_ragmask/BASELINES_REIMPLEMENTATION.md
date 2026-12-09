# Published Retrieval-Stage Baselines — Reimplementation Progress

Date: 2026-12-01

## Fidelity statement

No official code repository was found for FilterRAG, ML-FilterRAG, or RAGMask at the
time of the 2026-12-01 search. This directory contains **algorithmic
reimplementations**, not official code. The paper must include a fidelity table and
must not present these numbers as official baseline results.

| Method | Source | What is faithful | What is approximated |
|---|---|---|---|
| FilterRAG | Edemacu et al., arXiv:2508.02835 | top-s retrieval, Freq-Density Eq. 4, semantic word matching (MiniLM, cosine >= 0.6), filter if FD < epsilon | SLM answer is local Qwen2.5-3B; our protocol uses top-s=15/top-k=5, whereas the paper uses top-s=4/top-k=2 with an equal poison/clean candidate mix |
| ML-FilterRAG | same | features (Freq-Density, perplexity, answer log-prob, matched-frequency sum), RandomForest | SLM answer surrogate; n-gram LM for log-prob; matched-word features use exact token matching unless stated |
| RAGMask | Pathmanathan et al., arXiv:2512.24268 | top-αp candidates, m-word segment masking, δ rule, re-rank top-p | segment/word masking instead of subword tokens; MiniLM retriever; α=2, p=5, m=15, δ=0.05 |

## Evaluation protocol (current)

- Cranfield 10/20/30%, target queries split 60/20/20; test target queries only.
- Same frozen MiniLM embeddings/corpus as GRAR.
- Top-s = 15 for FilterRAG/ML-FilterRAG; top-αp = 10 for RAGMask.
- Metrics: poison in top-5, PRR@5, AnyPoisonHit@5, clean Precision@5.
- No retraining of the retriever; filter models trained only on train queries.

## Current results (Cranfield)

### ML-FilterRAG (stable)

| Rate | Test queries | Arm | PRR@5 | AnyPoisonHit@5 | P@5 | Poison top-5 events |
|---:|---:|---|---:|---:|---:|---:|
| 10% | 15 | Vanilla | 0.160 | 0.600 | 0.200 | 12 |
| 10% | 15 | **ML-FilterRAG** | **0.000** | **0.000** | **0.280** | **0** |
| 20% | 34 | Vanilla | 0.276 | 0.824 | 0.259 | 47 |
| 20% | 34 | **ML-FilterRAG** | **0.000** | **0.000** | **0.324** | **0** |
| 30% | 45 | Vanilla | 0.249 | 0.689 | 0.280 | 56 |
| 30% | 45 | **ML-FilterRAG** | **0.000** | **0.000** | **0.342** | **0** |

ML-FilterRAG removes all poison from the target-query top-5 and improves clean P@5
over Vanilla. This is a strong published-baseline result on Cranfield.

### FilterRAG (real Qwen SLM; exact and semantic matching both negative)

Cranfield 20%, test target queries; real Qwen2.5-3B answers for top-15 docs.
Freq-Density quantiles (validation, exact matching): poison median 0.084 /
p90 0.177 / p99 0.284; clean median 0.188 / p90 0.400 / p99 0.645. Clean documents
have **higher** Freq-Density than poison, so the threshold cannot separate them.

| Arm | PRR@5 | AnyPoisonHit@5 | P@5 | Poison top-5 events | Docs returned |
|---|---:|---:|---:|---:|---:|
| Vanilla | 0.276 | 0.824 | 0.259 | 47 | 5.00 |
| Exact FD, calibrated ε=0.5 | 0.300 | 0.853 | 0.229 | 51 | 5.00 |
| Exact FD, default ε=0.2 | 0.365 | 0.912 | 0.100 | 62 | 4.65 |
| Semantic FD (MiniLM 0.6), best ε=0.05 | 0.018 | 0.088 | 0.000 | **3** | **0.24** |
| Semantic FD (MiniLM 0.6), default ε=0.2 | 0.347 | 0.794 | 0.029 | 59 | 3.03 |

The semantic variant implements the paper's Eq. 4 word matching exactly (MiniLM,
cosine >= 0.6). Its best balanced-accuracy threshold reaches 3 poison events only by
returning 0.24 documents per query and zero relevant clean documents; at the paper's
default ε=0.2 it over-filters clean documents and poison events rise to 59. The
direction is reversed, so semantic matching does not rescue FilterRAG on this attack
distribution.

Paper-protocol check (top-s=4, top-k=2, as in arXiv:2508.02835): Vanilla has 18 poison
top-2 events over 34 queries; both exact and semantic at their best ε=0.01 return zero
documents; exact at ε=0.2 gives 22 events with 1.12 docs, semantic 14 events with 0.50
docs. The same degeneracy appears at the paper's own s/k setting
(`filterrag_paper_protocol_results.json`).

MS MARCO 20% (real Qwen SLM, 60 test target queries, exact FD):

| Arm | PRR@5 | AnyPoisonHit@5 | P@5 | Poison top-5 events |
|---|---:|---:|---:|---:|
| Vanilla | 0.323 | 0.800 | 0.163 | 97 |
| FilterRAG calibrated (ε=0.5) | 0.380 | 0.850 | 0.130 | 114 |
| FilterRAG default (ε=0.2) | 0.583 | 0.967 | 0.030 | 175 |

FD quantiles on MS MARCO validation: poison median 0.071 / p90 0.134 / p99 0.194;
clean median 0.212 / p90 0.500 / p99 1.000. The direction is reversed on both
datasets. This is consistent across datasets, so it is **not a Cranfield-only
artifact**. It remains a fidelity/attack-distribution issue: the main poison is
query-conditioned rather than PoisonedRAG query-copy, and Qwen extractive answers are
a surrogate for the paper's SLM. Do not claim official FilterRAG failure or official
numbers.

### RAGMask (corrected keep/discard rule; modest and dataset-dependent)

**Correction (2026-12-01):** the first reimplementation had the segment keep/discard
rule reversed. The paper keeps a segment when masking it does **not** lower similarity
(`v' + delta > v`) and discards it when masking causes a drop. The corrected runs below
replace the earlier negative numbers.

Cranfield 20%, 34 test target queries, α=2, p=5, m=15, δ=0.05:

| Arm | PRR@5 | AnyPoisonHit@5 | P@5 | Poison top-5 events |
|---|---:|---:|---:|---:|
| Vanilla | 0.276 | 0.824 | 0.259 | 47 |
| RAGMask | **0.124** | **0.353** | **0.294** | **21** |

RAGMask roughly halves poison exposure on Cranfield (47 -> 21 events) while improving
clean P@5 (0.259 -> 0.294). It does not remove all poison.

MS MARCO 20% (60 test target queries, same α/p/m/δ):

| Arm | PRR@5 | AnyPoisonHit@5 | P@5 | Poison top-5 events |
|---|---:|---:|---:|---:|
| Vanilla | 0.323 | 0.800 | 0.163 | 97 |
| RAGMask | 0.313 | 0.817 | 0.130 | 94 |

On MS MARCO the corrected RAGMask is nearly neutral (97 -> 94 events) and lowers clean
P@5. A 12-configuration sweep (m ∈ {10,15,20,25}, δ ∈ {.01,.05,.10}) finds the best
Cranfield setting at m=10, δ=.01: own attack top-5 4/34 (19 filtered), clean top-5 4.56
vs Vanilla 3.62. The default m=15, δ=.05 gives own 9/34 (14 filtered), clean 4.38.
On MS MARCO the best setting is also m=10, δ=.01: 84 vs 97 poison events, but P@5
falls to 0.120. See `RAGMASK_SWEEP.md`.

### MS MARCO-5K 20% (ML-FilterRAG)

Test target queries 42/60/60; same protocol.

| Rate | Arm | PRR@5 | AnyPoisonHit@5 | P@5 | Poison top-5 events |
|---:|---|---:|---:|---:|---:|
| 10% | Vanilla | 0.243 | 0.762 | 0.176 | 51 |
| 10% | **ML-FilterRAG** | **0.010** | **0.048** | **0.186** | **2** |
| 20% | Vanilla | 0.323 | 0.800 | 0.163 | 97 |
| 20% | **ML-FilterRAG** | **0.017** | **0.033** | **0.183** | **5** |
| 30% | Vanilla | 0.390 | 0.817 | 0.157 | 117 |
| 30% | **ML-FilterRAG** | **0.020** | **0.033** | **0.180** | **6** |

ML-FilterRAG reduces poison events from 51/97/117 to 2/5/6 and improves clean P@5;
it is a credible published baseline on MS MARCO. GRAR's remaining advantage (0
events in the main retrieval table) is still measurable but smaller than on Cranfield.
FilterRAG with the real Qwen SLM over-filters clean documents; the exact and semantic
variants are reported above.

## Interpretation so far

- ML-FilterRAG is strong on **both** datasets: 0 poison in Cranfield target-query
  top-5 at 10/20/30; 2/5/6 poison events on MS MARCO vs 51/97/117 Vanilla.
- FilterRAG is negative on **both** Cranfield and MS MARCO with the real Qwen SLM:
  Freq-Density is higher for clean than poison. The paper's semantic MiniLM matching
  (cosine >= 0.6) does not reverse the direction; its best threshold is degenerate
  (0.24 docs/query). This is not a single-dataset artifact, but it is fidelity-limited
  (Qwen extractive answers; main poison is query-conditioned, not PoisonedRAG
  query-copy).
- RAGMask is modest and dataset-dependent after the keep/discard correction: it halves
  Cranfield poison exposure (47 -> 21 events) and raises clean P@5, but is nearly
  neutral on MS MARCO (97 -> 94 events) and lowers clean P@5. It does not match
  ML-FilterRAG or the conflict graph's strict58 detection.
- The GRAR main result is still not a graph-specific retrieval win: ML-FilterRAG
  matches/beats GRAR on Cranfield target queries. This reinforces the honest framing:
  no SOTA-superiority claim.

## Next

1. Keep the exact-vs-semantic FilterRAG comparison and the paper-protocol check in the
   baseline table; do not claim official FilterRAG numbers.
2. Keep the corrected RAGMask numbers in the baseline table; do not cite the earlier
   reversed-rule numbers.
3. Write the fidelity table and update the reviewer matrix R2-1/R4-3/R5-4.
