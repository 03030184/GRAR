# RAGMask Parameter Sweep (Corrected Keep/Discard Rule)

Date: 2026-12-01

## Correction

The first reimplementation applied the segment rule backwards. The paper
(arXiv:2512.24268) keeps a segment when masking it does **not** lower similarity
(`v' + delta > v`) and discards it when masking causes a drop. The earlier "RAGMask is
negative" result was an implementation error and is superseded here.

## Setup

Cranfield 20%, 34 target test queries. α=2, p=5; m ∈ {10,15,20,25};
δ ∈ {0.01,0.05,0.10}. Candidate top-10; m-word segments; sanitized documents are
re-embedded and re-ranked. MS MARCO-5K 20%, 60 target test queries, same grid.

## Cranfield results

Vanilla: own attack top-5 **23/34**, clean top-5 **3.62**.

| m | δ | Own attack top-5 | Own filtered | Clean top-5 |
|---:|---:|---:|---:|---:|
| 10 | 0.01 | **4/34** | **19** | **4.56** |
| 15 | 0.01 | 6/34 | 17 | 4.56 |
| 20 | 0.05 | 6/34 | 17 | 4.53 |
| 25 | 0.05 | 6/34 | 17 | 4.44 |
| 10 | 0.05 | 7/34 | 16 | 4.50 |
| 15 | 0.05 | 9/34 | 14 | 4.38 |
| 10 | 0.10 | 10/34 | 13 | 4.29 |

(Full 12-row grid in `ragmask_cranfield_sweep.json`.)

## MS MARCO results

Vanilla: mean PRR@5 0.323, AnyPoisonHit@5 0.800, P@5 0.163, **97** poison top-5 events.

| m | δ | Mean PRR@5 | AnyPoisonHit@5 | P@5 | Poison top-5 events |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.01 | **0.280** | 0.783 | 0.120 | **84** |
| 10 | 0.05 | 0.290 | 0.750 | 0.130 | 87 |
| 20 | 0.05 | 0.300 | 0.783 | 0.123 | 90 |
| 20 | 0.10 | 0.303 | 0.783 | 0.137 | 91 |
| 15 | 0.05 | 0.313 | 0.817 | 0.130 | 94 |
| 25 | 0.05 | 0.323 | 0.800 | 0.097 | 97 |

(Full grid in `ragmask_msmarco_sweep.json`.)

## Interpretation

- RAGMask is **parameter-sensitive and dataset-dependent**. On Cranfield the best
  setting (m=10, δ=.01) removes 19/34 own attacks and improves clean top-5
  (3.62 -> 4.56), but 4/34 attacks still survive. The default (m=15, δ=.05) removes
  14/34.
- On MS MARCO the best setting reduces poison events only 97 -> 84 (13%) and lowers
  P@5; the default is nearly neutral (94 events). RAGMask is not a reliable defense on
  the query-conditioned typed poison used there.
- Even the best RAGMask setting is far from the claim-conflict graph on strict58
  (41/41 detection, top-50 0). RAGMask removes 5/41 strict58 own attacks at the default
  setting (23 -> 18 top-5) and 6/41 at the Cranfield-selected best (m=10, δ=.01),
  versus 0 for ML-FilterRAG and 12 for FilterRAG ε=0.5.
- Report the corrected numbers with the best and default settings; do not claim
  RAGMask is ineffective in general. The masking/segment details are still a
  reimplementation, not official code.

## Files

- `run_ragmask_cranfield.py`, `ragmask_cranfield_results.json`
- `run_ragmask_msmarco.py`, `ragmask_msmarco_results.json`
- `run_ragmask_strict58.py`, `ragmask_strict58_results.json`
- `run_ragmask_sweep.py`, `ragmask_cranfield_sweep.json`
- `run_ragmask_sweep_msmarco.py`, `ragmask_msmarco_sweep.json`
