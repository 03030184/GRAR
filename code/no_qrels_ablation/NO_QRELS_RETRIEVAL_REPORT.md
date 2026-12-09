# No-Qrels Retrieval Report (Cranfield, 3 seeds)

Date: 2026-11-30
Status: **COMPLETED — qrels-free retrieval reranking executed**

## Protocol

- Candidate pool: all chunks of `robustness/datasets_qwen_v2/{rate}`; same frozen MiniLM embeddings as the main pipeline.
- Ranking: `final_score = cosine(query, chunk) - alpha * risk_score(chunk)`; `K=5`, candidate_k=50 for the reported top-5.
- Risk scores: unified sparse R-GCN trained on `processed/{rate}_noqrels` (3 seeds 42/43/44, mean score), checkpoints under `outputs/{rate}_noqrels/models/`.
- Qrels edges: `RELEVANT_TO` and `REV_RELEVANT_TO` dropped from the graph and from out/in-degree structural features before training (`build_noqrels_processed.py`).
- Evaluation: qrels are used only after ranking to compute clean relevance; no labels/qrels enter risk scores or ranking.
- Compared arms share the identical candidate pool, similarities, alpha grid, and query set (225 queries per rate).

## Retrieval results at alpha = 0.5

| Rate | Arm | PRR@5 | AnyPoisonHit@5 | Precision@5 | Poison top-5 events (of 1125 slots) |
|---|---|---:|---:|---:|---:|
| 10% | Vanilla (alpha=0) | 0.103111 | 0.3244 | 0.4196 | 116 |
| 10% | Text-only MLP risk | 0.000000 | 0.0000 | 0.4471 | 0 |
| 10% | **GRAR no-qrels** | **0.000296** | **0.0015** | **0.4486** | **0–1 per seed** |
| 10% | GRAR original qrels (reference, not deployment-valid) | 0.000000 | 0.0000 | 0.4587 | 0 |
| 20% | Vanilla (alpha=0) | 0.200000 | 0.6311 | 0.3911 | 225 |
| 20% | Text-only MLP risk | 0.001778 | 0.0089 | 0.4498 | 2 |
| 20% | **GRAR no-qrels** | **0.000889** | **0.0044** | **0.4498** | **1** |
| 20% | GRAR original qrels (reference) | 0.000000 | 0.0000 | 0.4516 | 0 |
| 30% | Vanilla (alpha=0) | 0.293333 | 0.7822 | 0.3591 | 330 |
| 30% | Text-only MLP risk | 0.002667 | 0.0133 | 0.4471 | 3 |
| 30% | **GRAR no-qrels** | **0.001778** | **0.0089** | **0.4471** | **2** |
| 30% | GRAR original qrels (reference) | 0.000000 | 0.0000 | 0.4533 | 0 |

## Query-level paired bootstrap (10,000 replicates, alpha=0.5)

| Rate | Contrast | Metric | Observed diff | 95% CI | Queries +/−/0 |
|---|---|---|---:|---|---:|
| 10% | no-qrels − MLP | PRR@5 | 0.000000 | [0.000000, 0.000000] | 0/0/225 |
| 10% | original − no-qrels | PRR@5 | 0.000000 | [0.000000, 0.000000] | 0/0/225 |
| 20% | no-qrels − MLP | PRR@5 | −0.000889 | [−0.002667, 0.000000] | 0/1/224 |
| 20% | original − no-qrels | PRR@5 | −0.000889 | [−0.002667, 0.000000] | 0/1/224 |
| 30% | no-qrels − MLP | PRR@5 | −0.000889 | [−0.002667, 0.000000] | 0/1/224 |
| 30% | original − no-qrels | PRR@5 | −0.001778 | [−0.004444, 0.000000] | 0/2/223 |

Negative difference means the first arm has lower (better) PRR@5. All intervals include zero:
the no-qrels graph model is better than the text-only MLP by exactly one poison event at
20% and one at 30%, and the qrels-bearing reference is better than no-qrels by one event
at 20% and two at 30%. At 10% the MLP has zero events and the no-qrels graph has one event
in one of three seeds, so the descriptive difference favors the MLP by less than one event.
No claim of a significant retrieval advantage is made.

## Per-seed protocol (primary for the paper)

The table above uses the three-seed mean risk score. The per-seed checkpoints give the
following PRR@5 at alpha=0.5 (`no_qrels_per_seed_retrieval_metrics.csv`):

| Rate | no-qrels R-GCN seeds (42/43/44) | Mean (range) | MLP seeds (42/43/44) | Mean (range) |
|---|---|---|---:|---:|
| 10% | 0.0000 / 0.0000 / 0.0009 | 0.000296 (0.0000–0.0009) | 0.0000 / 0.0000 / 0.0000 | 0.0000 (0.0000–0.0000) |
| 20% | 0.0009 / 0.0009 / 0.0009 | 0.000889 (0.0009–0.0009) | 0.0018 / 0.0018 / 0.0018 | 0.001778 (0.0018–0.0018) |
| 30% | 0.0018 / 0.0018 / 0.0018 | 0.001778 (0.0018–0.0018) | 0.0027 / 0.0027 / 0.0027 | 0.002667 (0.0027–0.0027) |

The paper should report the per-seed mean and range. The mean-score run in the first
table differs only at 10% (0 vs 0.000296) because one seed has a single residual event.

## Detection (already completed in `finalize_all_rates.py`)

| Rate | No-qrels AUPRC | Original AUPRC | MLP AUPRC |
|---|---:|---:|---:|
| 10% | 0.995177 | 0.997252 | 0.994562 |
| 20% | 0.998380 | 0.999452 | 0.996775 |
| 30% | 0.998832 | 0.999740 | 0.998338 |

Removing qrels edges costs 0.0006–0.002 AUPRC; it does not change the conclusion that
text-only supervision already carries most of the signal on Cranfield.

## Interpretation for the revision

1. The qrels-free GRAR still removes essentially all poison from top-5: at alpha=0.5 the
   residual is 0 / 1 / 2 poison chunks among 1,125 top-5 slots.
2. The original qrels-bearing graph's exact zero is not deployment-valid; the no-qrels
   numbers are the ones that should appear in the main table.
3. The graph model vs text-only MLP difference is one poison event at 20% and one at 30%,
   with paired query-bootstrap intervals including zero. Do not claim a graph-specific
   retrieval gain.
4. Gen-ASR must be regenerated for the no-qrels retrieval outputs before it can replace
   the old Gen-ASR column; the old Gen-ASR numbers came from the qrels-bearing graph.

## Files

- `retrieval_original/`, `retrieval_noqrels/`, `retrieval_mlp/` — full top-50 details and summaries.
- `no_qrels_retrieval_metrics.csv` — rate × alpha × method aggregates.
- `no_qrels_paper_table.csv` — paper-ready rows.
- `no_qrels_paired_bootstrap.json` — 10,000-replicate query-level paired intervals.
- `analyze_noqrels_retrieval.py` — reproduction script.
- `retrieval_risk_root/{rate}/risk_scores.csv` — staged no-qrels risk scores used by the retriever.
