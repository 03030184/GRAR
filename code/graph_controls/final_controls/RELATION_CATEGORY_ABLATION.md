# Relation-Category Ablations and Threshold Metrics (2026-12-03)

Purpose: answer R1-2 (Document/Provider ablation), R5-5 (individual relation
categories), and R5-3 (precision/recall/F1/FPR/FNR at an operational threshold).

Protocol: Cranfield qrels-free 20% split, three seeds (42/43/44), same trainer and
early-stopping rule as the controlled ablation. Each variant drops one relation
category from the processed graph, recomputes degree features, and retrains.

| Method | AP | AUC | Precision | Recall | F1 | FPR | FNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full qrels-free R-GCN | 0.9984 | 0.9996 | 0.9736 | 0.9773 | 0.9754 | 0.0066 | 0.0227 |
| No claim/triple edges | 0.9980 | 0.9994 | 0.9597 | 0.9886 | 0.9739 | 0.0104 | 0.0114 |
| No entity edges | 0.9979 | 0.9994 | 0.9664 | 0.9773 | 0.9718 | 0.0085 | 0.0227 |
| No Document/Provider edges | 0.9973 | 0.9992 | 0.9556 | 0.9773 | 0.9663 | 0.0113 | 0.0227 |
| No Query-retrieval edges | 0.9987 | 0.9996 | 0.9774 | 0.9773 | 0.9773 | 0.0057 | 0.0227 |
| Text-only MLP | 0.9958 | 0.9987 | 0.9885 | 0.9735 | 0.9809 | 0.0028 | 0.0265 |

Interpretation: removing any one relation category changes AP by at most 0.0011;
the graph does not gain a detectable advantage from Document/Provider or
Query-retrieval relations on Cranfield. Threshold metrics likewise show no graph
advantage. This is consistent with the paper's conclusion that the Cranfield gain
is carried by text supervision and risk re-ranking, not by a specific relation
category.

Files: `outputs/no_document_provider/`, `outputs/no_query/`,
`processed/poison_rate_20_no_document_provider/`,
`processed/poison_rate_20_no_query/`.
