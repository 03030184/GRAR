# 100K MS MARCO system-scale experiment (included in the manuscript)

Date: 2026-12-03

## Corpus

- `clean_chunks_100k.json`: 100,000 unique MS MARCO passages sampled with the same
  ordered-pass/md5-dedup rule as the existing 5K/25K/50K scaling tiers.
- The first 50,000 entries match `scaling/corpora/clean_chunks_50k.json` exactly
  (0 chunk_id/content_hash mismatches), so the 100K tier is a strict extension of
  the published tiers.

## Uniform measurement

The archived 5K/25K/50K latency results could not be reproduced with the current
harness: the archived baseline p50 is 4.58--5.0 ms, while re-running the same script
gives 0.69--0.78 ms. GRAR latency is stable (6.1--6.7 ms rerun vs 6.9--7.1 ms
archived), but the baseline timing path changed. To include 100K without mixing
protocols, all four tiers were re-measured with one uniform protocol:

- both arms include the same per-query retrieval step (dot product over the corpus
  plus top-50 selection);
- baseline = retrieval + entity-connectivity boost + top-5 selection;
- GRAR = retrieval + boost + query-local graph + R-GCN + top-5 selection;
- 3 passes over 300 queries after warmup (890 samples per tier);
- hardware: AMD Ryzen 9 8940HX (16C/32T), 16 GB RAM, NVIDIA RTX 5060 Laptop GPU.

## Results (used in the manuscript)

| Tier | Baseline p50 | GRAR p50 | GRAR p95 | Marginal | Base q/s | GRAR q/s | Peak mem | Graph |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5K | 1.61 ms | 8.63 ms | 14.36 ms | 7.01 ms | 1,071 | 150 | 1.46 GB | 0.06 s |
| 25K | 6.21 ms | 13.17 ms | 23.38 ms | 6.96 ms | 658 | 132 | 1.58 GB | 0.25 s |
| 50K | 12.10 ms | 20.81 ms | 43.26 ms | 8.71 ms | 275 | 133 | 1.70 GB | 0.50 s |
| 100K | 18.51 ms | 26.05 ms | 49.93 ms | 7.54 ms | 175 | 95 | 1.95 GB | 1.45 s |

The 100K run is a **system-scale** measurement, not a defense-quality run: poison
detection and Gen-ASR remain at 5K. Fig. 7a--c and `tab:graphbuild` in the manuscript
use these four-tier numbers; the old 5K/25K/50K timing numbers are superseded.

## Files

- `build_100k_corpus.py` - corpus builder with 50K-prefix verification.
- `measure_uniform.py` - four-tier latency measurement (`uniform_results.json`).
- `measure_concurrent_uniform.py` - 8-worker throughput
  (`concurrent_throughput_uniform.json`).
- `measure_memory_uniform.py` - per-method peak memory
  (`method_memory_uniform.json`).
- `plot_fig7_uniform.py` - regenerates Fig. 7a--c.
- `clean_chunks_100k.json` - 100K corpus (~104 MB).
