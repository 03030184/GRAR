# Experiment Runtime and Configuration

- device: CUDA (1 GPU)
- model: unified sparse R-GCN (homogeneous, 2 layers, hidden_dim=128, dropout=0.20)
- epochs: 80, patience: 12, lr: 1e-3, weight_decay: 1e-4
- seeds: 42, 43, 44
- split: target-query grouped 60/20/20 (frozen)
- No-qrels ablation: removed RELEVANT_TO and REV_RELEVANT_TO edges and rebuilt out_degree/in_degree structural features without those edges.
- 20% training time: 17.42s; 10%: 6.91s; 30%: 16.88s.
- PRR@5 retrieval reranking: EXECUTED with the same candidate pool and alpha grid; see retrieval_noqrels/, retrieval_original/, retrieval_mlp/ and NO_QRELS_RETRIEVAL_REPORT.md. Gen-ASR regeneration is still pending.
