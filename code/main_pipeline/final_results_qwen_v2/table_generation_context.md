# table_generation_context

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
