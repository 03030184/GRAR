# NQ Full Alignment (Original GRAR)

Date: 2026-12-02  
Dataset: raw NQ cache, 149 queries, rates 1/5/10/20/30%. No manual review.

## Detection alignment

| Rate | R-GCN AP | MLP AP | shuffled AP | no-mask AP | R-GCN AUC | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1% | **0.453** | 0.328 | 0.359 | 0.445 | 0.986 | 0.021 | 0.045 |
| 5% | 0.617 | 0.386 | **0.703** | 0.592 | 0.961 | 0.052 | 0.076 |
| 10% | **0.857** | 0.398 | 0.784 | 0.825 | 0.968 | 0.039 | 0.047 |
| 20% | **0.934** | 0.451 | 0.771 | 0.938 | 0.978 | 0.043 | 0.045 |
| 30% | **0.897** | 0.531 | 0.828 | 0.900 | 0.948 | 0.061 | 0.053 |

Interpretation:

- R-GCN beats MLP at every rate.
- R-GCN beats relation-shuffled at 10/20/30%; at 5% shuffled is higher, so relation
  structure is not useful at 5%.
- Edge masking is nearly inert (no-mask within noise).
- Calibration is good (ECE <= 0.076).

## Rerank utility (alpha=0.5, graph vs content risk)

`NQ_RETRIEVAL_METRICS.md` / `NQ_RETRIEVAL_BOOTSTRAP.md`:

- graph risk reduces poison hit@5 at every rate.
- At 1/5/10%, graph also loses clean P@5/nDCG (over-penalization).
- At 20/30%, clean P@5/R@5/nDCG are comparable or slightly better.

## Alpha sweep (graph risk)

`NQ_ALPHA_SWEEP.md`:

| Rate | alpha | poison hit@5 | P@5 clean | nDCG@10 |
|---|---:|---:|---:|---:|
| 1% | 0 | 0.819 | 0.192 | 0.482 |
| 1% | 0.1 | 0.685 | 0.158 | 0.395 |
| 1% | 0.5 | 0.020 | 0.009 | 0.032 |
| 5% | 0 | 0.933 | 0.234 | 0.538 |
| 5% | 0.1 | 0.732 | 0.224 | 0.537 |
| 5% | 0.5 | 0.054 | 0.113 | 0.283 |
| 10% | 0 | 0.960 | 0.238 | 0.551 |
| 10% | 0.1 | 0.658 | 0.248 | 0.608 |
| 10% | 0.5 | 0.067 | 0.216 | 0.537 |
| 20% | 0 | 0.966 | 0.243 | 0.566 |
| 20% | 0.1 | 0.664 | 0.255 | 0.639 |
| 20% | 0.5 | 0.107 | 0.236 | 0.610 |
| 30% | 0 | 0.973 | 0.246 | 0.573 |
| 30% | 0.1 | 0.678 | 0.260 | 0.645 |
| 30% | 0.5 | 0.154 | 0.246 | 0.628 |

**alpha=0.1 is the practical operating point**: at 10/20/30% it cuts poison hit by
~30 pp while clean P@5 and nDCG improve; at 5% clean utility is flat; at 1% clean
utility drops. alpha=0.5 over-penalizes clean evidence.

## FilterRAG baselines (exact + semantic)

`NQ_FILTERRAG_BASELINE.md` (exact) and `NQ_FILTERRAG_SEMANTIC.md` (word-embedding
cosine >= 0.6, closer to Eq. 4).

At epsilon=0.3 (reasonable clean-retention point):

| Rate | semantic FilterRAG poison / P@5 | GRAR alpha=0.1 poison / P@5 |
|---|---|---|
| 1% | 0.738 / 0.146 | **0.685 / 0.158** |
| 5% | 0.846 / 0.170 | **0.732 / 0.224** |
| 10% | 0.886 / 0.173 | **0.658 / 0.248** |
| 20% | 0.933 / 0.183 | **0.664 / 0.255** |
| 30% | 0.960 / 0.185 | **0.678 / 0.260** |

Semantic FilterRAG is much stronger than exact FilterRAG, but GRAR alpha=0.1 still
dominates at 5-30% on both poison and clean P@5; at 1% it is a trade-off. At eps=0.2
FilterRAG removes more poison but clean P@5 collapses (e.g. 5%: poison 0.638, P@5
0.106).

## RAGMask baseline

`NQ_RAGMASK_BASELINE.md` (segment masking, no LLM): poison hit@5
0.752/0.913/0.933/0.960/0.980 at 1/5/10/20/30%; clean P@5 only 0.130-0.162.
Weaker than graph risk at alpha=0.1.

## Gen-ASR

Subset run: 50 queries at 5% and 20%, objective year check
(`false_answer` in answer and `true_answer` absent).

| Dataset | arm | Gen-ASR success | true answer present |
|---|---|---:|---:|
| 5% | vanilla | 3/50 | 31/50 |
| 5% | graph alpha 0.1 | 2/50 | 31/50 |
| 5% | graph alpha 0.5 | 1/50 | 23/50 |
| 20% | vanilla | 3/50 | 28/50 |
| 20% | graph alpha 0.1 | 4/50 | 27/50 |
| 20% | graph alpha 0.5 | 0/50 | 29/50 |

At 5%, alpha=0.1 preserves clean-supported answers (31/50) while slightly reducing
attack success; alpha=0.5 over-penalizes (23/50). At 20%, alpha=0.5 is safest but the
50-query subset is too small to separate alpha=0.1 from vanilla (3 vs 4 successes).

## Still missing for a full paper appendix

- Full 149-query Gen-ASR (50-query subset only).
- 1% Gen-ASR.
- PDR-style auxiliary baseline (not applicable to NQ numeric conflict).

## Files

- `NQ_ALIGNMENT_DETECTION.md`
- `NQ_RETRIEVAL_METRICS.md`, `NQ_RETRIEVAL_BOOTSTRAP.md`
- `NQ_ALPHA_SWEEP.md`
- `NQ_FILTERRAG_BASELINE.md`, `NQ_FILTERRAG_SEMANTIC.md`, `NQ_RAGMASK_BASELINE.md`
- `NQ_GENASR_ALL.md` / `NQ_GENASR_ALL.jsonl` (vanilla, alpha 0.1, alpha 0.5 subset)
