# Valid Connectivity Baseline (Continuous)

- Dataset: Cranfield poison_rate_20; 300 queries; graph: {'num_nodes': 51493, 'num_edges': 144006, 'num_chunk_nodes_mapped': 6250, 'num_chunk_graph_nodes_with_neighbors': 6250, 'num_chunk_graph_edges_undirected': 71530, 'skipped_leakage_edges': 1250}
- Binary boost (old baseline): top-5 changed in 0/300 queries

| Arm | Poison top-5 events | Own target top-5 | Clean P@5 | Queries with top-5 change |
|---|---:|---:|---:|---:|
| Vanilla | 417 | 414 | 0.169 | 0 |
| Binary boost (λ=0.08) | 417 | 414 | 0.169 | 0 |
| Conn sum (λ=0.05, seed bonus=0.0) | 415 | 413 | 0.164 | 262 |
| Conn sum (λ=0.1, seed bonus=0.0) | 403 | 402 | 0.138 | 293 |
| Conn sum (λ=0.2, seed bonus=0.0) | 395 | 392 | 0.097 | 299 |
| Conn sum (λ=0.5, seed bonus=0.0) | 392 | 381 | 0.039 | 300 |
| Conn sum (λ=0.05, seed bonus=0.25) | 413 | 411 | 0.165 | 259 |
| Conn sum (λ=0.1, seed bonus=0.25) | 406 | 405 | 0.141 | 290 |
| Conn sum (λ=0.2, seed bonus=0.25) | 391 | 389 | 0.103 | 299 |
| Conn sum (λ=0.5, seed bonus=0.25) | 392 | 381 | 0.043 | 300 |
| Conn sum (λ=0.05, seed bonus=0.5) | 413 | 411 | 0.164 | 249 |
| Conn sum (λ=0.1, seed bonus=0.5) | 402 | 401 | 0.142 | 288 |
| Conn sum (λ=0.2, seed bonus=0.5) | 386 | 385 | 0.107 | 298 |
| Conn sum (λ=0.5, seed bonus=0.5) | 392 | 381 | 0.047 | 300 |

Interpretation: the binary baseline and PPR are top-5 invariant because the seeds
receive the largest bonus. The continuous neighbor-sum arm changes top-5 membership;
whether it improves poison exposure is the empirical question.
