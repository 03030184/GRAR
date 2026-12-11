# Qrels-free four-tier timing scripts

These are public archival copies of the qrels-free 18-relation timing scripts
used for the manuscript's four-tier system table and Figure 4. They measure the
**query-local online serving variant** (top-50 local graph plus R-GCN per query),
not the main defense path's precomputed global-score lookup. The manuscript and
Supplement state this distinction explicitly.

The scripts are research code, not a one-command pipeline. Model checkpoints,
processed graphs, corpora, and embeddings are not redistributed in this
repository. Set the environment variables below to local copies.

## Required inputs

| Variable | Meaning |
|---|---|
| `GRAR_PROJECT_ROOT` | Local checkout of this repository |
| `GRAR_SCALING_02` | Path to the base 5K/25K/50K harness `02_run_scaling_performance.py` |
| `GRAR_SCALING_03` | Path to `03_measure_concurrent_throughput.py` |
| `GRAR_SCALING_04` | Path to `04_measure_method_memory.py` |
| `GRAR_QRELSFREE_MODEL_ROOT` | Directory containing the qrels-free checkpoint(s) expected by the harness |
| `GRAR_QRELSFREE_PROCESSED_ROOT` | Directory containing the qrels-free processed graph |
| `GRAR_5K_CHUNKS`, `GRAR_25K_CHUNKS`, `GRAR_50K_CHUNKS`, `GRAR_100K_CHUNKS` | Clean chunk JSON files for each tier |
| `GRAR_TARGET_QUERIES` | Target-query JSON |
| `GRAR_QUERY_EMBEDDINGS` | Query embedding `.npy` matrix aligned with the query file |
| `GRAR_UNIFORM_OUT` | Optional output path for latency results |

A template is in `configs/qrelsfree_paths.example.env`.

## Commands

```bash
set -a
source configs/qrelsfree_paths.env
set +a
python code/scaling/qrelsfree/measure_uniform_qrelsfree.py
python code/scaling/qrelsfree/measure_concurrent_qrelsfree.py
python code/scaling/qrelsfree/measure_memory_qrelsfree.py
```

## Outputs

- `uniform_results.json` - p50/p95 latency, retrieval/boost/R-GCN breakdown.
- `concurrent_throughput_uniform.json` - eight-worker throughput.
- `method_memory_uniform.json` - per-method peak memory.

The checked-in aggregate outputs reproduce the manuscript values: GRAR p50
6.2/8.7/12.6/19.3 ms; baseline p50 1.1/3.8/7.5/14.4 ms; marginal 4.9--5.2 ms;
eight-worker throughput 213/170/132/128 versus 1,069/816/548/304 queries/s;
peak memory 1.47/1.61/1.72/1.99 GB.

## Boundary

These numbers are a serving-variant measurement. They are not the online cost of
a lookup of the main pipeline's precomputed risk table. The 100K/1M runs are
system-scale checks, not full 10/20/30% graph-defense evaluations.
