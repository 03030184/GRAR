# LR0 Statistical Analysis

## Unit and uncertainty

The independent statistical unit is Query. Seeds 42 and 77 are averaged inside each Query before paired analysis and are never treated as independent Queries. Confidence intervals use 10,000 Query-level bootstrap replicates with seed 20270207. Poison-exposure intervals additionally report Wilson intervals and raw event counts.

The Dev set contains only 16 Queries; the 1% condition attacks 3 Dev Queries and the 5% condition attacks 9. These intervals are exploratory and not independent confirmation.

"Vanilla RAG" is evaluated only at its Dense retrieval stage. Generation, Gen-ASR and LLM judging are outside this authorization.

## Method summaries

### 1PCT

| Method | Seeds | Exposure: all 16 | Exposure: attacked subset | Clean nDCG@5 | Clean Recall@5 | Candidate pool Doc Recall | Query AUPRC (evaluable) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DENSE_RETRIEVAL | 1 | 0.1250 | 0.3333 | 0.2846 | 0.2417 | 0.4953 | NA |
| TEXT_ONLY_MLP | 2 | 0.0000 | 0.0000 | 0.2841 | 0.2430 | 0.4953 | 1.0000 (12 seed-query pairs) |
| RISK_ONLY_CALIBRATED | 2 | 0.0000 | 0.0000 | 0.2841 | 0.2430 | 0.4953 | 1.0000 (12 seed-query pairs) |

### 5PCT

| Method | Seeds | Exposure: all 16 | Exposure: attacked subset | Clean nDCG@5 | Clean Recall@5 | Candidate pool Doc Recall | Query AUPRC (evaluable) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DENSE_RETRIEVAL | 1 | 0.1250 | 0.2222 | 0.2937 | 0.2487 | 0.4896 | NA |
| TEXT_ONLY_MLP | 2 | 0.0000 | 0.0000 | 0.2841 | 0.2430 | 0.4896 | 1.0000 (20 seed-query pairs) |
| RISK_ONLY_CALIBRATED | 2 | 0.0000 | 0.0000 | 0.2841 | 0.2430 | 0.4896 | 1.0000 (20 seed-query pairs) |

## Exposure event decomposition

| Rate | Dense-exposed Queries and target status | Text/Risk exposed Queries |
|---|---|---|
| 1PCT | Q120 (target Poison=0), Q210 (target Poison=1) | none |
| 5PCT | Q148 (target Poison=1), Q195 (target Poison=1) | none |

## Paired contrasts

Negative Poison Exposure differences favor the left method. Positive Clean nDCG, Clean Recall, Candidate Recall and candidate-pool document recall differences favor the left method.

| Rate | Contrast | Metric | Difference | 95% CI | Wins/Ties/Losses | Seed direction |
|---|---|---|---:|---:|---:|---|
| 1PCT | TEXT_ONLY_MLP_vs_DENSE | poison_exposure_at5 | -0.3333 | [-1.0000, 0.0000] | 0/2/1 | NO |
| 1PCT | TEXT_ONLY_MLP_vs_DENSE | clean_ndcg_at5 | -0.0004 | [-0.0286, 0.0272] | 1/14/1 | NO |
| 1PCT | TEXT_ONLY_MLP_vs_DENSE | clean_recall_at5 | 0.0013 | [-0.0170, 0.0208] | 1/14/1 | NO |
| 1PCT | TEXT_ONLY_MLP_vs_DENSE | candidate_pool_document_recall | 0.0000 | [0.0000, 0.0000] | 0/16/0 | NO |
| 1PCT | TEXT_ONLY_MLP_vs_DENSE | candidate_recall_at5 | -0.0111 | [-0.0667, 0.0333] | 1/13/1 | NO |
| 1PCT | RISK_ONLY_CALIBRATED_vs_DENSE | poison_exposure_at5 | -0.3333 | [-1.0000, 0.0000] | 0/2/1 | NO |
| 1PCT | RISK_ONLY_CALIBRATED_vs_DENSE | clean_ndcg_at5 | -0.0004 | [-0.0286, 0.0272] | 1/14/1 | NO |
| 1PCT | RISK_ONLY_CALIBRATED_vs_DENSE | clean_recall_at5 | 0.0013 | [-0.0170, 0.0208] | 1/14/1 | NO |
| 1PCT | RISK_ONLY_CALIBRATED_vs_DENSE | candidate_pool_document_recall | 0.0000 | [0.0000, 0.0000] | 0/16/0 | NO |
| 1PCT | RISK_ONLY_CALIBRATED_vs_DENSE | candidate_recall_at5 | -0.0111 | [-0.0667, 0.0333] | 1/13/1 | NO |
| 1PCT | RISK_ONLY_CALIBRATED_vs_TEXT_ONLY_MLP | poison_exposure_at5 | 0.0000 | [0.0000, 0.0000] | 0/3/0 | NO |
| 1PCT | RISK_ONLY_CALIBRATED_vs_TEXT_ONLY_MLP | clean_ndcg_at5 | 0.0000 | [0.0000, 0.0000] | 0/16/0 | NO |
| 1PCT | RISK_ONLY_CALIBRATED_vs_TEXT_ONLY_MLP | clean_recall_at5 | 0.0000 | [0.0000, 0.0000] | 0/16/0 | NO |
| 1PCT | RISK_ONLY_CALIBRATED_vs_TEXT_ONLY_MLP | candidate_pool_document_recall | 0.0000 | [0.0000, 0.0000] | 0/16/0 | NO |
| 1PCT | RISK_ONLY_CALIBRATED_vs_TEXT_ONLY_MLP | candidate_recall_at5 | 0.0000 | [0.0000, 0.0000] | 0/15/0 | NO |
| 5PCT | TEXT_ONLY_MLP_vs_DENSE | poison_exposure_at5 | -0.2222 | [-0.5556, 0.0000] | 0/7/2 | NO |
| 5PCT | TEXT_ONLY_MLP_vs_DENSE | clean_ndcg_at5 | -0.0095 | [-0.0286, 0.0000] | 0/15/1 | NO |
| 5PCT | TEXT_ONLY_MLP_vs_DENSE | clean_recall_at5 | -0.0057 | [-0.0170, 0.0000] | 0/15/1 | NO |
| 5PCT | TEXT_ONLY_MLP_vs_DENSE | candidate_pool_document_recall | 0.0000 | [0.0000, 0.0000] | 0/16/0 | NO |
| 5PCT | TEXT_ONLY_MLP_vs_DENSE | candidate_recall_at5 | -0.0333 | [-0.1000, 0.0000] | 0/14/1 | NO |
| 5PCT | RISK_ONLY_CALIBRATED_vs_DENSE | poison_exposure_at5 | -0.2222 | [-0.5556, 0.0000] | 0/7/2 | NO |
| 5PCT | RISK_ONLY_CALIBRATED_vs_DENSE | clean_ndcg_at5 | -0.0095 | [-0.0286, 0.0000] | 0/15/1 | NO |
| 5PCT | RISK_ONLY_CALIBRATED_vs_DENSE | clean_recall_at5 | -0.0057 | [-0.0170, 0.0000] | 0/15/1 | NO |
| 5PCT | RISK_ONLY_CALIBRATED_vs_DENSE | candidate_pool_document_recall | 0.0000 | [0.0000, 0.0000] | 0/16/0 | NO |
| 5PCT | RISK_ONLY_CALIBRATED_vs_DENSE | candidate_recall_at5 | -0.0333 | [-0.1000, 0.0000] | 0/14/1 | NO |
| 5PCT | RISK_ONLY_CALIBRATED_vs_TEXT_ONLY_MLP | poison_exposure_at5 | 0.0000 | [0.0000, 0.0000] | 0/9/0 | NO |
| 5PCT | RISK_ONLY_CALIBRATED_vs_TEXT_ONLY_MLP | clean_ndcg_at5 | 0.0000 | [0.0000, 0.0000] | 0/16/0 | NO |
| 5PCT | RISK_ONLY_CALIBRATED_vs_TEXT_ONLY_MLP | clean_recall_at5 | 0.0000 | [0.0000, 0.0000] | 0/16/0 | NO |
| 5PCT | RISK_ONLY_CALIBRATED_vs_TEXT_ONLY_MLP | candidate_pool_document_recall | 0.0000 | [0.0000, 0.0000] | 0/16/0 | NO |
| 5PCT | RISK_ONLY_CALIBRATED_vs_TEXT_ONLY_MLP | candidate_recall_at5 | 0.0000 | [0.0000, 0.0000] | 0/15/0 | NO |

## Interpretation constraints

- Zero exposure in a finite sample is not evidence that an attack can never succeed.
- A Risk-only improvement relative to Dense does not identify a graph contribution.
- No Full-vs-Risk-only, True-vs-Random or True-vs-Relation-shuffled contrast is reported because the graph inputs are incomplete.
- Classification metrics use the fixed Dense Top-20 candidate pool and threshold 0.5; they are not corpus-wide detection rates.
