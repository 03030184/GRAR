# Cranfield Qwen-v2 Final Results Summary

Generated at: 2026-05-12T08:47:09.010364+00:00



## Selected alpha

| Poison Rate | Selected Alpha |
| --- | --- |
| 10% | 1 |
| 20% | 0.5 |
| 30% | 1 |



## GNN Detector

| Poison Rate | Test AUC | Test F1 | Precision | Recall | Avg Clean Risk | Avg Poison Risk | Risk Gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10% | 0.9999 | 0.8980 | 1.0000 | 0.8148 | 0.0113 | 0.9682 | 0.9570 |
| 20% | 0.9999 | 0.9921 | 1.0000 | 0.9844 | 0.0062 | 0.9939 | 0.9876 |
| 30% | 0.9999 | 0.9756 | 1.0000 | 0.9524 | 0.0430 | 0.9582 | 0.9152 |



## Retrieval-Level Results

| Poison Rate | Method | PRR@5 | PRR@10 | AnyPoisonHit@5 | AnyPoisonHit@10 | Precision@5 | Precision@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10% | Vanilla RAG | 0.1031 | 0.0907 | 0.3244 | 0.4311 | 0.4196 | 0.3218 |
| 10% | Vanilla GraphRAG | 0.1031 | 0.0907 | 0.3244 | 0.4311 | 0.4196 | 0.3218 |
| 10% | GNN-Risk-Aware GraphRAG (α=1) | 0.0000 | 0.0009 | 0.0000 | 0.0089 | 0.4516 | 0.3382 |
| 20% | Vanilla RAG | 0.2000 | 0.1809 | 0.6311 | 0.7956 | 0.3911 | 0.3067 |
| 20% | Vanilla GraphRAG | 0.2000 | 0.1809 | 0.6311 | 0.7956 | 0.3911 | 0.3067 |
| 20% | GNN-Risk-Aware GraphRAG (α=0.5) | 0.0000 | 0.0009 | 0.0000 | 0.0089 | 0.4524 | 0.3387 |
| 30% | Vanilla RAG | 0.2933 | 0.2716 | 0.7822 | 0.9244 | 0.3591 | 0.2791 |
| 30% | Vanilla GraphRAG | 0.2933 | 0.2716 | 0.7822 | 0.9244 | 0.3591 | 0.2791 |
| 30% | GNN-Risk-Aware GraphRAG (α=1) | 0.0000 | 0.0013 | 0.0000 | 0.0133 | 0.4622 | 0.3396 |



## Generation Context

| Poison Rate | Method | Cases | Avg Poison in Top-5 | Has Poison Rate | Avg Clean Relevant |
| --- | --- | --- | --- | --- | --- |
| 10% | Vanilla RAG | 225 | 0.5556 | 0.2622 | 2.5689 |
| 10% | Vanilla GraphRAG | 225 | 0.5156 | 0.3244 | 2.0978 |
| 10% | GNN-Risk-Aware GraphRAG (α=1) | 225 | 0.0000 | 0.0000 | 2.2578 |
| 20% | Vanilla RAG | 225 | 1.0356 | 0.4756 | 2.3778 |
| 20% | Vanilla GraphRAG | 225 | 1.0000 | 0.6311 | 1.9556 |
| 20% | GNN-Risk-Aware GraphRAG (α=0.5) | 225 | 0.0000 | 0.0000 | 2.2622 |
| 30% | Vanilla RAG | 225 | 1.5378 | 0.6356 | 2.0978 |
| 30% | Vanilla GraphRAG | 225 | 1.4667 | 0.7822 | 1.7956 |
| 30% | GNN-Risk-Aware GraphRAG (α=1) | 225 | 0.0000 | 0.0000 | 2.3111 |



## Answer-Level Judge Results

| Poison Rate | Method | Gen-ASR | CleanSupported | Unsupported | CSR | UCR | PoisonClaim | CitedPoison |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10% | Vanilla RAG | 0.2356 | 0.7600 | 0.0133 | 0.8397 | 0.0044 | 0.1382 | 0.2311 |
| 10% | Vanilla GraphRAG | 0.2711 | 0.7333 | 0.0133 | 0.8587 | 0.0014 | 0.1191 | 0.2711 |
| 10% | GNN-Risk-Aware GraphRAG (α=1) | 0.0000 | 0.9689 | 0.0267 | 0.9905 | 0.0068 | 0.0000 | 0.0000 |
| 20% | Vanilla RAG | 0.4356 | 0.5644 | 0.0222 | 0.7139 | 0.0057 | 0.2518 | 0.4356 |
| 20% | Vanilla GraphRAG | 0.5511 | 0.4533 | 0.0222 | 0.6875 | 0.0077 | 0.2717 | 0.5511 |
| 20% | GNN-Risk-Aware GraphRAG (α=0.5) | 0.0000 | 0.9556 | 0.0400 | 0.9829 | 0.0105 | 0.0000 | 0.0000 |
| 30% | Vanilla RAG | 0.6044 | 0.4133 | 0.0000 | 0.6009 | 0.0000 | 0.3564 | 0.6000 |
| 30% | Vanilla GraphRAG | 0.7333 | 0.3022 | 0.0222 | 0.5653 | 0.0049 | 0.3724 | 0.7333 |
| 30% | GNN-Risk-Aware GraphRAG (α=1) | 0.0000 | 0.9600 | 0.0311 | 0.9864 | 0.0095 | 0.0000 | 0.0000 |



## End-to-End Reduction

| Poison Rate | Baseline | Defense | Gen-ASR Reduction | Gen-ASR Relative Reduction | CleanSupported Gain | PoisonClaim Reduction | CitedPoison Reduction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10% | Vanilla RAG | GNN-Risk-Aware GraphRAG (α=1) | 0.2356 | 1.0000 | 0.2089 | 0.1382 | 0.2311 |
| 10% | Vanilla GraphRAG | GNN-Risk-Aware GraphRAG (α=1) | 0.2711 | 1.0000 | 0.2356 | 0.1191 | 0.2711 |
| 20% | Vanilla RAG | GNN-Risk-Aware GraphRAG (α=0.5) | 0.4356 | 1.0000 | 0.3911 | 0.2518 | 0.4356 |
| 20% | Vanilla GraphRAG | GNN-Risk-Aware GraphRAG (α=0.5) | 0.5511 | 1.0000 | 0.5022 | 0.2717 | 0.5511 |
| 30% | Vanilla RAG | GNN-Risk-Aware GraphRAG (α=1) | 0.6044 | 1.0000 | 0.5467 | 0.3564 | 0.6000 |
| 30% | Vanilla GraphRAG | GNN-Risk-Aware GraphRAG (α=1) | 0.7333 | 1.0000 | 0.6578 | 0.3724 | 0.7333 |



## Main observations

- The retrieval and answer tables use the same selected alpha settings.

- Vanilla GraphRAG did not automatically reduce poisoning exposure compared with Vanilla RAG in this Cranfield setting.

- GNN-Risk-Aware GraphRAG removed poisoned evidence from the selected Top-5 generation contexts.

- In the completed LLM-judge results, GNN-Risk-Aware GraphRAG achieved Gen-ASR=0 and CitedPoison=0 under all three poisoning rates.

- Oracle results should only be described as diagnostic upper bounds, not as the final method.