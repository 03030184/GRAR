# LR0 Reviewer-Response Evidence

## Source status

The local review sources remain secondary summaries, not verbatim reviewer files:

- `FIVE_REVIEWER_REQUIREMENTS_MATRIX.csv`
- `ORIGINAL_REVIEW_SOURCE_GAP_REPORT.md`
- the local `_comments.txt` is empty

No newly decompressed original reviewer package was found. The secondary summary is
therefore retained as `SECONDARY_SUMMARY_NOT_VERBATIM`; no attachment is represented as
a formal Decision Letter.

## Reviewer 2: 1% and 5% poisoning rates

The semantic requirement is covered by frozen counts 18 and 93 over 1766 Clean chunks,
with final denominators 1784 and 1859. Dense retrieval, Text-only MLP and shared
calibrated Risk-only are evaluated on identical per-rate Dense Top-20 pools with the
same 16 Dev Queries.

Status by evidence class:

```text
LOW_RATE_CORPUS_MATERIALIZATION = SUPPORTED
DENSE_TEXT_RISK_RETRIEVAL_EVALUATION = SUPPORTED_EXPLORATORY_DEV
GRAPH_MODEL_LOW_RATE_EVALUATION = NOT_ASSESSABLE
GENERATION_OR_JUDGE_LOW_RATE_EVALUATION = NOT_AUTHORIZED
```

This does not answer the graph-specific part of the reviewer concerns.

## Reviewers 3 and 5: graph independent contribution

The relevant secondary requirements include graph-expansion Top-K validity, relation
semantic controls, isolation of graph contribution and qrels-free operation. Stage 3
keeps qrels out of ranking, but the missing facts make Full/Random/Shuffled graph
contrasts unavailable.

```text
GRAPH_INDEPENDENT_CONTRIBUTION = NOT_ASSESSABLE
GRAPH_CENTERED_CLAIM_STATUS = NOT_SUPPORTED_BY_STAGE3
QRELS_IN_RETRIEVAL_OR_RANKING = FALSE
```

No risk-score difference or text-only improvement is relabeled as graph evidence.

## Response-letter boundary

A response letter may state that the low-rate Dense/Text/Risk evaluation was executed
with fixed counts, Query-level statistics and zero strict-Test access. It may not yet
state that GRAR's graph contribution was validated at 1% or 5%.
