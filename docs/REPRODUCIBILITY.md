# Reproducibility notes

This document describes the intended execution order and the artifacts that must
be supplied locally. The scripts are research code from the revision campaign;
they are not a single-command pipeline. Path constants at the top of each script
must be edited for the local checkout.

## Local layout

The code was developed with two roots:

```text
<PROJECT_ROOT>/                 # this repository
  code/
  configs/
  docs/

<DATA_ROOT>/                    # not in this repository
  cranfield/                    # clean documents/queries/qrels
  msmarco_5k/                   # MS MARCO-5K corpus
  nq/ hotpotqa/ musique/ triviaqa/
  poisonedrag/                  # official external attack release
  models/                       # local embedding/generator weights
```

Many scripts contain `E:/GraphRAG_Cranfield_Qwen_v2` or
`E:/GraphRAG_MSMARCO_5K` constants from the authors' machine. Replace them with
`<PROJECT_ROOT>` and `<DATA_ROOT>`. Raw-data paths on the authors' external
mirror were replaced with `data/raw` / `data/external` placeholders.

## Main Cranfield pipeline

Run from `code/main_pipeline/` after configuring paths:

| Step | Script | Output |
|---|---|---|
| 01 | `01_prepare_cranfield_clean_data_qwen_v2.py` | clean chunks/documents/queries/qrels |
| 02 | `02_generate_poison_pool_cranfield_qwen_v2.py` | typed poison pool (Qwen API) |
| 03 | `03_build_poison_rate_datasets_qwen_v2.py` | 10/20/30% mixed datasets |
| 03b | `03b_build_low_rate_datasets_qwen_v2.py` | 1%/5% audit datasets |
| 04/04b | sanity checks | dataset integrity reports |
| 05 | `05_build_embeddings_for_poison_rate_datasets_qwen_v2.py` | chunk/query embeddings |
| 06 | `06_run_full_retrieval_matrix_qwen_v2.py` | retrieval matrix |
| 08 | `08_extract_kg_cache_cranfield_qwen_v2.py` | KG extraction cache and prompts |
| 09 | `09_build_kg_for_poison_rate_datasets_qwen_v2.py` | heterogeneous KG |
| 10 | `10_build_pyg_graph_for_gnn_qwen_v2.py` | PyG graph objects |
| 11 | `11_train_gnn_detector_qwen_v2.py` | R-GCN detector and risk scores |
| 12 | `12_run_gnn_risk_aware_retrieval_qwen_v2.py` | risk-aware retrieval |
| 13 | `13_compare_retrieval_results_qwen_v2.py` | retrieval comparison |
| 14-16 | GraphRAG variants and comparison | GraphRAG-level results |
| 17-19 | answer inputs, generation, judge | Gen-ASR / CleanSupported |
| 20-21 | final summary and leakage checks | tables and audit |
| 22-25 | figure/table generation | manuscript figures |

The key split is the target-query grouped 60/20/20 split with seed `20260511`.
The graph used for risk scoring is qrels-free; `RELEVANT_TO` qrels edges are not
used at inference. The transductive masking boundary is described in the
manuscript.

## R-GCN and text-only baselines

`code/rgcn/` contains:

- `train_sparse_rgcn_cranfield.py` — sparse R-GCN training;
- `train_text_mlp_baseline.py` — text-only MLP;
- `generate_unified_risk_scores.py` — risk-score export for re-ranking;
- `process_cranfield_for_sparse_rgcn.py` — graph/feature preparation.

`code/graph_controls/` contains relation-shuffled, endpoint-randomized,
text-only, feature-only, GCN, GraphSAGE, degree-matched random-graph, and seven-node-type feature-isolation controls.
The degree-matched builder is `code/rgcn/build_degree_matched_graph.py`; results are
in `code/graph_controls/degree_matched/`. Seed-extension and convergence summaries
are under `code/evaluation/`; OOD calibration is under
`code/evaluation/calibration_ood/`. Seed/split variability is in
`code/evaluation/seed_extension/` and `code/evaluation/split_variability/`.

## Cross-dataset pilots

The NQ, HotpotQA, MuSiQue, and TriviaQA scripts are under
`code/multidataset/`. Each directory has a build script, a truth/evaluation
script, and a short result report. The NQ strong/answer-conditioned and
DeepSeek style-preserving attacks are in `code/multidataset/nq/`.

## Scale experiments

`code/scaling/` contains:

- 100K/500K/1M corpus construction;
- 500K/1M retrieval and memory/latency measurement;
- 1M streaming full online pipeline;
- 1M content-risk boundary experiment (900K clean + 100K poison);
- 2-process 100K serving.

The manuscript reports 1M retrieval/online-pipeline numbers and a 1M
content-risk boundary. It does **not** report a successful 1M 20/30%
graph-defense result; do not interpret the 10% content-risk run as one.

### Qrels-free four-tier timing

The manuscript's four-tier table and Figure 4 use the qrels-free 18-relation
checkpoint and the query-local online serving variant, not the precomputed
global-score lookup used by the main defense experiments. Public entry points:

- `code/scaling/qrelsfree/measure_uniform_qrelsfree.py`
- `code/scaling/qrelsfree/measure_concurrent_qrelsfree.py`
- `code/scaling/qrelsfree/measure_memory_qrelsfree.py`

They require local qrels-free checkpoints/processed graphs, the 5K/25K/50K/100K
corpora, target queries, query embeddings, and the base scaling harness under
`code/scaling_legacy/`. See `code/scaling/qrelsfree/README.md` and
`configs/qrelsfree_paths.example.env`. The checked-in aggregate JSONs reproduce
the manuscript values. These scripts are archival entry points, not a
one-command pipeline.

## Attack generation and evaluation

- `code/attack_generation/cross_generator/` — cross-generator stress tests.
- `code/attack_generation/llama_lora/` — Llama-3.2-3B LoRA data construction,
  training, calibration, and 100K generation.
- `code/main_pipeline/poisonedrag_attack*/` — official PoisonedRAG-style attack
  construction and evaluation.
- `code/evaluation/calibration/qrelsfree/` — qrels-free Brier/ECE and
  risk-distribution figure used for the main calibration table. The older
  `code/evaluation/calibration/run_calibration.py` reads the qrels-bearing
  reference root and is retained for provenance only; it is not the main
  calibration entry point.
- `code/evaluation/adaptive/` — 20-case content-risk adaptive pilot (not a full
  graph attacker-in-the-loop).
- `code/evaluation/label_efficiency/` — class-stratified label fractions and
  self-training.
- `code/evaluation/unsupervised_ood/` — label-free and OOD analyses.

## Human evaluation

`code/human_eval/` contains aggregate 123-case Q1/Q2 agreement/kappa JSON and
aggregate 100-passage human-written result summaries. Raw per-case annotation
sheets, annotator notes, and human-written passage texts are not redistributed;
they are available from the corresponding author under the manuscript's data-use
terms.

## Fabric audit

The Fabric attachment is independent of the online GRAR path. See
`docs/FABRIC_AUDIT.md`.

## Known gaps and boundaries

- Official RevPRAG/RAGForensics/TrustRAG repositories exist but were not fully
  integrated into this revision; only the implemented/reimplemented baselines
  are included.
- The 1%/5% graph evaluation is not an independent low-rate graph result because
  of feature-cache incompatibility and attack overlap; no 1%/5% graph claim is
  made.
- The adaptive pilot is content-risk only, not a full graph attacker loop.
- The 1M 20/30% graph-defense result was not run.
- Calibration is in-distribution; no OOD calibration curve is claimed.

These boundaries are stated in the manuscript and supplement. Do not use this
repository to claim otherwise.
