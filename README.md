# GRAR: Graph Risk-Evidenced Defense against Knowledge Poisoning in Retrieval-Augmented Generation

This repository contains the research code, configuration files, prompts, and
small aggregate result files for the manuscript **“GRAR: Graph Risk-Evidenced
Defense against Knowledge Poisoning in Retrieval-Augmented Generation.”**

GRAR combines:

1. a corpus-level heterogeneous evidence graph with query-independent chunk
   risk scoring (the online serving benchmark uses a query-local top-50 subgraph
   variant);
2. an R-GCN chunk-risk predictor trained on graph structure and text features;
3. risk-aware retrieval re-ranking; and
4. an optional, defense-decoupled Hyperledger Fabric audit attachment.

The audit attachment records evidence/risk/retrieval commitments and is **not**
part of online risk estimation or answer generation. It is not claimed to provide
BFT guarantees or protection against compromised peers.

## Important scope note

This is research code accompanying a manuscript revision. It is **not** a
turnkey package and it does **not** claim universal poisoning defense. The
manuscript reports task-dependent behavior: graph risk helps on some
cross-document/conflict settings, while strong content-level attacks can be
handled by text-only risk models. The README and the manuscript should be read
together.

## Repository layout

| Path | Contents |
|---|---|
| `code/main_pipeline/` | Cranfield poison construction, embeddings, KG build, PyG conversion, R-GCN/MLP training, retrieval, GraphRAG, answer generation, LLM judge, leakage checks, plotting |
| `code/rgcn/` | Unified sparse R-GCN training/risk-score generation and text-only MLP baseline |
| `code/reranking/` | GRAR re-ranking and four-arm retrieval re-ranking experiments |
| `code/graph_controls/` | Relation/endpoint/node-type ablations, degree-matched control, connectivity control, GCN/GraphSAGE controls |
| `code/baselines/` | FilterRAG/RAGMask reimplementation, graph baselines, RAGDefender/CEG-RAG official-baseline adapters |
| `code/attack_generation/` | Cross-generator attacks and Llama-3.2-3B LoRA poison generation |
| `code/evaluation/` | Calibration (including qrels-free entry points), adaptive-attack pilot, label-efficiency, unsupervised/OOD analyses |
| `code/multidataset/` | NQ, HotpotQA, MuSiQue, and TriviaQA pilot scripts |
| `code/low_rate/` | 1%/5% low-prevalence audit and graph-completion diagnostics |
| `code/conflict_edge/` | Cross-document conflict-edge feasibility and construction |
| `code/no_qrels_ablation/`, `code/no_qrels_retrieval/` | Qrels-free graph and retrieval ablations |
| `code/scaling/` | 100K/500K/1M corpus construction, retrieval, online pipeline, 1M content-risk boundary, and 2-process serving; `code/scaling/qrelsfree/` contains the qrels-free four-tier timing entry points |
| `code/fabric/` | Fabric deployment/security scripts and the `evidenceaudit_msmarco` chaincode |
| `code/human_eval/` | Aggregate 123-case second-annotator analysis and aggregate 100-passage human-written summary; raw per-case annotation sheets are not redistributed |
| `code/reproduction/` | Leakage-controlled reproduction and audit scripts/reports |
| `configs/` | Stage configuration, split definitions, and `qrelsfree_paths.example.env` for the qrels-free timing/calibration scripts |
| `MANIFEST.json` | SHA-256 manifest for every file in this repository |

## What is not included

To respect third-party licenses, repository size, and the manuscript's data
boundaries, this repository does **not** redistribute:

- raw Cranfield, MS MARCO, Natural Questions, HotpotQA, MuSiQue, TriviaQA, or
  PoisonedRAG corpora;
- chunk/query embeddings, KG dumps, PyTorch graph objects, or trained model
  checkpoints;
- the Llama-3.2-3B base model or the LoRA adapter;
- the generated 100K poison corpus;
- third-party baseline repositories or model files.

The scripts expect those artifacts to be obtained from their original sources
and placed in a local data root. See `docs/DATA_AVAILABILITY.md` for sources and
`docs/REPRODUCIBILITY.md` for the expected layout.

## Environment

The experiments were run with:

- Python 3.13.5
- PyTorch 2.11.0+cu128
- torch-geometric 2.8.0
- transformers 5.6.2
- peft 0.22.0
- sentence-transformers 5.4.1
- NumPy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, SciPy 1.15.3
- one NVIDIA GPU with at least 8 GB for the local Llama-3.2-3B LoRA experiments
- CPU for the retrieval-only and graph-control experiments

Install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Some scripts call the DashScope/Qwen API for poison generation or LLM-judge
evaluation. Put credentials in environment variables, for example:

```bash
export DASHSCOPE_API_KEY="..."
export QWEN_API_KEY="..."
```

No credentials are stored in this repository.

## Reproduction overview

The scripts are numbered in execution order. A typical Cranfield run is:

```text
01 prepare clean data
02 generate the typed poison pool
03 build poison-rate datasets (10/20/30%)
04 sanity-check datasets
05 build chunk/query embeddings
06 run the retrieval matrix
08 extract the KG cache
09 build the knowledge graph
10 convert to a PyG graph
11 train the R-GCN detector
12 run risk-aware retrieval
13 compare retrieval results
14-16 run and compare GraphRAG variants
17-19 prepare answer inputs, generate answers, and judge answers
20-21 aggregate results and run leakage checks
22-25 generate paper figures/tables
```

The MS MARCO-5K pipeline is under `code/main_pipeline/msmarco_templates/`.
Cross-dataset and robustness experiments are under `code/multidataset/`,
`code/graph_controls/`, `code/baselines/`, and `code/scaling/`.

### Path configuration

The original scripts contain absolute paths from the authors' environment
(`E:/GraphRAG_Cranfield_Qwen_v2` and `E:/GraphRAG_MSMARCO_5K`). They are research
scripts, not a path-independent package: edit the `PROJECT_ROOT`, `ROOT`, or
`DATA` constants at the top of each script to point to your local checkout and
data root. Raw-data paths on a separate local mirror were replaced with
`data/raw` / `data/external` placeholders.

## Human evaluation artifacts

`code/human_eval/` contains only aggregate human-evaluation records:

- `SECOND_ANNOTATOR_ANALYSIS_123.json` and the earlier aggregate analysis;
- `HUMAN_WRITTEN_RESULT_100.md`, `human_100_summary.json`, and the earlier human-written result summaries.

Raw per-case annotation sheets, annotator notes, and the human-written passage
texts are **not** redistributed in this public repository. They contain
human-generated judgments and writing that are kept out of the public release.
Aggregate Q1/Q2 agreement and Cohen's kappa are reported in the manuscript and
in the JSON files above; the raw sheets are available from the corresponding
author under the manuscript's data-use terms.

## Fabric audit attachment

The chaincode is in `code/fabric/chaincode/evidenceaudit_msmarco/`. Deployment
and security tests assume a local `fabric-samples` test network and are scripts,
not a hosted service. See `docs/FABRIC_AUDIT.md` for the tested scope and
limitations.

## License

The GRAR code in this repository is released under the MIT License; see
`LICENSE`. Third-party datasets, models, and baseline implementations remain
under their original licenses and are not redistributed here.

## Citation

If you use this code, please cite the accompanying manuscript. A BibTeX entry
will be added when the manuscript is published. For now, use the repository URL
and the manuscript title.

## Contact

Please open a GitHub issue for code questions. For manuscript-related questions,
contact the corresponding author listed in the paper.
