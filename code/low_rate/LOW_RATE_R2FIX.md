# Low-rate graph evaluation, rebuilt (R2-2)

Date: 2026-12-09

This rebuilds the 1%/5% Cranfield graph evaluation from the current
leakage-excluded KG and feature builder. It addresses the earlier invalid cache:
the old processed graphs were built with an incompatible feature/split cache.

## Protocol

- 1%: 18 poison chunks, 7 target queries; 5%: 93 poison chunks, 35 target queries.
- Target-query grouped split; qrels edges and leakage edges excluded.
- R-GCN and text-only MLP trained with seeds 42/43/44.
- Retrieval re-ranking uses alpha=0.5, lambda=0.08, top-5.
- The poison chunks are a **rate-subsampled subset of the same attack pool**, not
  an independently generated attack set. This is a rate-sensitivity result, not
  an independent poisoning realization.

## Detection (test AP / AUC, mean over seeds)

| Rate | R-GCN AP | R-GCN AUC | Text MLP AP | Text MLP AUC |
|---:|---:|---:|---:|---:|
| 1% | 0.505 | 0.987 | 0.367 | 0.903 |
| 5% | 0.989 | 0.999 | 0.940 | 0.992 |

## Retrieval (alpha=0 vs alpha=0.5)

| Rate | PRR@5 base | PRR@5 GRAR | AnyHit@5 base | AnyHit@5 GRAR |
|---:|---:|---:|---:|---:|
| 1% | 0.0098 | **0.0009** | 0.0400 | **0.0044** |
| 5% | 0.0516 | **0.0009** | 0.1600 | **0.0044** |

The graph risk scorer and re-ranking reduce poison exposure at both low rates.
The 1% detection task remains harder and has wider seed variance; we report the
rate-sensitivity boundary rather than an independent low-rate attack claim.

## Files

- Processed graphs: `gnn/unified_sparse_rgcn/processed/poison_rate_{01,05}_r2fix/`
- R-GCN outputs: `gnn/unified_sparse_rgcn/outputs/poison_rate_{01,05}_r2fix/`
- MLP outputs: same output roots under `mlp_textonly/`
- Rerank outputs: `robustness/unified_expansion_lowrate_r2fix/`
