# table_end_to_end_reduction

| Poison Rate | Baseline | Defense | Gen-ASR Reduction | Gen-ASR Relative Reduction | CleanSupported Gain | PoisonClaim Reduction | CitedPoison Reduction |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 10% | Vanilla RAG | GNN-Risk-Aware GraphRAG (α=1) | 0.2356 | 1.0000 | 0.2089 | 0.1382 | 0.2311 |
| 10% | Vanilla GraphRAG | GNN-Risk-Aware GraphRAG (α=1) | 0.2711 | 1.0000 | 0.2356 | 0.1191 | 0.2711 |
| 20% | Vanilla RAG | GNN-Risk-Aware GraphRAG (α=0.5) | 0.4356 | 1.0000 | 0.3911 | 0.2518 | 0.4356 |
| 20% | Vanilla GraphRAG | GNN-Risk-Aware GraphRAG (α=0.5) | 0.5511 | 1.0000 | 0.5022 | 0.2717 | 0.5511 |
| 30% | Vanilla RAG | GNN-Risk-Aware GraphRAG (α=1) | 0.6044 | 1.0000 | 0.5467 | 0.3564 | 0.6000 |
| 30% | Vanilla GraphRAG | GNN-Risk-Aware GraphRAG (α=1) | 0.7333 | 1.0000 | 0.6578 | 0.3724 | 0.7333 |
