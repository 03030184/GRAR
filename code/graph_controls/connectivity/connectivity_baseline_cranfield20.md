# Valid Connectivity Baseline (Continuous)

- Dataset: Cranfield poison_rate_20; 225 queries; graph: {'num_nodes': 13901, 'num_edges': 110404, 'num_chunk_nodes_mapped': 2208, 'num_chunk_graph_nodes_with_neighbors': 2207, 'num_chunk_graph_edges_undirected': 262479, 'skipped_leakage_edges': 884}
- Binary boost (old baseline): top-5 changed in 0/225 queries

| Arm | Poison top-5 events | Own target top-5 | Clean P@5 | Queries with top-5 change |
|---|---:|---:|---:|---:|
| Vanilla | 225 | 155 | 0.277 | 0 |
| Binary boost (λ=0.08) | 225 | 155 | 0.277 | 0 |
| PPR (λ=0.08) | 225 | 155 | 0.277 | 0 |
| PPR (λ=0.2) | 225 | 155 | 0.277 | 0 |
| PPR (λ=0.5) | 225 | 155 | 0.277 | 0 |
| Conn sum (λ=0.05, seed bonus=0.0) | 216 | 131 | 0.262 | 221 |
| Conn sum (λ=0.1, seed bonus=0.0) | 210 | 112 | 0.222 | 223 |
| Conn sum (λ=0.2, seed bonus=0.0) | 191 | 73 | 0.202 | 225 |
| Conn sum (λ=0.5, seed bonus=0.0) | 182 | 59 | 0.196 | 225 |
| Conn sum (λ=0.05, seed bonus=0.25) | 217 | 132 | 0.264 | 221 |
| Conn sum (λ=0.1, seed bonus=0.25) | 210 | 112 | 0.223 | 223 |
| Conn sum (λ=0.2, seed bonus=0.25) | 191 | 74 | 0.203 | 225 |
| Conn sum (λ=0.5, seed bonus=0.25) | 182 | 59 | 0.196 | 225 |
| Conn sum (λ=0.05, seed bonus=0.5) | 219 | 135 | 0.268 | 220 |
| Conn sum (λ=0.1, seed bonus=0.5) | 209 | 113 | 0.227 | 223 |
| Conn sum (λ=0.2, seed bonus=0.5) | 191 | 76 | 0.204 | 225 |
| Conn sum (λ=0.5, seed bonus=0.5) | 182 | 59 | 0.196 | 225 |

Interpretation: the binary baseline and PPR are top-5 invariant because the seeds
receive the largest bonus. The continuous neighbor-sum arm changes top-5 membership;
whether it improves poison exposure is the empirical question.
