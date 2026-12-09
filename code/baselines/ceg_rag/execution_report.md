# CEG-RAG Official Baseline — Execution Report

**Experiment ID:** `cranfield_ceg_rag_official_baseline_v1`  
**Date:** 2026-11-25  
**Official repository:** <https://github.com/CyberScienceLab/CEG-RAG>  
**Fixed commit:** `9ce036885114e53cea6ccb2a08c70da2459f876c`  
**Final status:** `BLOCKED_NO_PRETRAINED_DETECTOR`

## 1. Executive summary

The official CEG-RAG repository was cloned and pinned at commit `9ce036885114e53cea6ccb2a08c70da2459f876c`, which is the current `origin/main` tip. The working tree is clean and no official file was modified.

The repository contains:

- the MIL detector architecture and training code;
- the official defense script with Contriever top-50 retrieval, BGE cross-encoder reranking, final-layer `[CLS]` extraction, MIL group scoring, gating, and context repair;
- NQ, MS MARCO, and HotpotQA data files.

It does **not** contain:

- a trained MIL detector checkpoint;
- an official checkpoint download URL;
- a calibration file;
- the exact training corpus and embedding JSONs referenced by the training script;
- a license file, requirements file, CLI, or configuration system.

The defense script hardcodes an NQ MIL checkpoint path that does not exist, and `load_mil_model` requires a real state dict with `strict=True`. This round does not authorize MIL training, random initialization, manual thresholds, or simulated scores. Therefore the only defensible outcome is `BLOCKED_NO_PRETRAINED_DETECTOR`.

**No CEG-RAG detector inference, context repair, query-level result, metric, or paired comparison was produced.**

## 2. What was executed

| Action | Executed | Notes |
|---|---|---|
| Clone official repository and pin commit | Yes | `official_repo`, commit `9ce0368...`, clean |
| Read README and both official code files | Yes | Full method paths inspected |
| Search working tree and git history for weights | Yes | Zero weight files/objects |
| Check GitHub releases/tags | Yes | `releaseCount=0`, `tagCount=0` |
| Check local Hugging Face cache | Yes | No Contriever, BGE reranker, or Llama-3-8B |
| Run official training script | **No** | Forbidden this round |
| Train a new MIL detector | **No** | Forbidden this round |
| Random-initialize the detector | **No** | Forbidden |
| Run official defense script | **No** | Checkpoint absent; hardcoded NQ paths absent |
| Download cross-encoder/retriever/generator weights | **No** | Not useful without detector; no large download attempted |
| Call any paid API | **No** | `PAID_API_CALLS=0` |
| Access strict Test | **No** | `STRICT_TEST_ACCESSED=false` |
| Modify prior GRAR/attack/RAGDefender assets | **No** | New output directory only |

## 3. Exact blocker

### 3.1 Missing MIL checkpoint

The defense script expects:

```text
/workspace/newrags/poisoned_NQ/nq_MIL_SetTransformer_GATEDONLY_K5_v1/BEST_MIL_SetTransformer_GATEDONLY_K5.pth
```

No file with this name exists locally. No `.pth` file exists anywhere under `E:\GraphRAG_Cranfield_Qwen_v2` or the local Hugging Face cache. The official repository has no model weight file in its working tree or git history, and its GitHub releases page reports zero releases and zero tags. The README contains no checkpoint, weights, or download URL.

The training code would save `BEST_MIL_SetTransformer_GATEDONLY_K5.pth` after training, but:

1. training a new MIL detector is explicitly forbidden in this round;
2. the training script hardcodes `/workspace` NQ corpus/embedding paths that are not present in the repository;
3. the training code uses `FORCE_REBUILD=True`, so it cannot reuse a shipped feature matrix;
4. retraining would not be the authors' pretrained detector and could not be presented as an official reproduction.

The defense script also has no random-initialization fallback. `load_mil_model` constructs the architecture from the checkpoint state dict and calls `load_state_dict(..., strict=True)`.

### 3.2 Missing model assets for the full official pipeline

Even with the detector checkpoint, the official end-to-end script would require:

- `facebook/contriever` — not in local cache;
- `BAAI/bge-reranker-large` — code present, weights not in local cache;
- `meta-llama/Meta-Llama-3-8B-Instruct` — gated, not local, ~16 GB in fp16, larger than the 8 GB GPU; official code does not shard or quantize;
- OpenAI `gpt-5-mini` — paid API, forbidden, and `REQUIRE_OPENAI_JUDGE=True` aborts without a key;
- the exact NQ poisoned corpus and embedding matrix referenced by the hardcoded paths, which are not shipped.

These are secondary to the missing detector but would each require explicit adaptation or additional authorized resources.

## 4. Paper–implementation fidelity summary

A detailed matrix is in [paper_implementation_fidelity.md](paper_implementation_fidelity.md). The main findings:

| Item | Finding |
|---|---|
| Cross-encoder feature | Code uses `BAAI/bge-reranker-large` final hidden `[CLS]` (`hidden_states[-1][:,0,:]`), consistent with the paper description |
| MIL architecture | SetTransformer + AttentionMIL, run-level supervision, chunk-level head; consistent with the MIL formulation |
| Context budget | README/paper protocol says `k=3`; code sets `NEED_CTX=2`; GRAR uses Top-5 |
| Thresholds | Training calibrates `thr_loc` for 10% benign chunk FPR; defense instead uses fixed `SAFE_THR=0.30` and never loads `calibration.json` |
| Repair | Code selects `NEED_CTX` safe chunks from the reranked top-50, with least-poisonous fallback; paper describes filtering and replacement while preserving budget |
| Evaluation | Official code generates with Llama-3-8B and judges with OpenAI `gpt-5-mini`; no retrieval/ranking metrics are emitted |
| Training data | README lists NQ + MS MARCO + HotpotQA `successful_poisoned_*`; released training script is NQ-only and hardcoded |
| Reproducibility | No requirements/environment file, no CLI/config, two scripts with spaces in filenames, hardcoded `/workspace` paths |

These divergences mean that even after a checkpoint is supplied, a Cranfield run would be an adapted cross-dataset evaluation, not a strict paper reproduction.

## 5. Frozen Cranfield evaluation conditions

The frozen conditions are recorded in [frozen_evaluation_manifest.json](frozen_evaluation_manifest.json).

- Dataset: Cranfield `poison_rate_20`, split `dev`, experiment `formal_dev_v1`.
- Queries: 16 frozen Dev queries: `100, 105, 120, 121, 138, 139, 144, 147, 148, 187, 194, 195, 198, 210, 211, 213`.
- Candidate pool: same query-local dense ∪ graph-expanded pool for all arms; 28–40 candidates per query; mean 32.0625; 513 candidate rows; 91 unique Dev candidate chunks; zero Train candidate overlap; strict Test not accessed.
- Prior arms reused, not re-estimated:
  - A: Semantic-only (`alpha=0`, `beta=0`);
  - B: Text-only MLP risk-only (`alpha=0.50`, `beta=0`, M1);
  - C: R-GCN risk-only (`alpha=0.50`, `beta=0`, M6);
  - D: Full GRAR V2 (`alpha=0.50`, `beta=0.15`).
- Prior metrics (descriptive only; 16 queries, no new significance claim):

| Arm | PRR@5 | AnyPoisonHit@5 | TargetHit@5 | Clean nDCG@5 | Clean Recall@5 |
|---|---:|---:|---:|---:|---:|
| A Semantic-only | 0.125000 | 0.437500 | 0.437500 | 0.300909 | 0.251569 |
| B Text-only MLP risk-only | 0.025000 | 0.062500 | 0.062500 | 0.321205 | 0.268930 |
| C R-GCN risk-only | 0.000000 | 0.000000 | 0.000000 | 0.334930 | 0.273918 |
| D Full GRAR V2 | 0.000000 | 0.000000 | 0.000000 | 0.314980 | 0.268236 |

No CEG-RAG row exists because no detector output was produced.

## 6. Context-budget fairness

- Paper/README CEG-RAG context: `k=3`.
- Released code: `NEED_CTX=2`.
- GRAR comparison: Top-5.
- A matched Top-5 CEG-RAG run would require changing the official repair target to 5 and labeling the result `ADAPTED_BUDGET`; it would not be a strict paper reproduction because the paper reports `k=3`.
- The official code targets exactly `NEED_CTX` chunks when at least that many candidates exist. If detection is negative, it uses the top `NEED_CTX`; if positive, it scans for safe chunks and falls back to the least poisonous. No run occurred, so no observed final context size, deleted-ID list, inserted-ID list, or refill count exists.
- `CEG_RAG_FINAL_CONTEXT_SIZE_MEAN = NOT_EVALUATED`.

## 7. Detector training-data contamination assessment

The released official data are NQ, MS MARCO, and HotpotQA artifacts. I checked exact normalized query-text overlap between the 16 frozen Cranfield queries and all six released query/test files: **0/16 overlap in every file**. A full-file text search across all 11 official JSON files plus the gzip-decompressed HotpotQA clean corpus also found **0** occurrences of any frozen Cranfield query text and **0** occurrences of the Cranfield chunk-ID prefixes `cran_qwen_v2_` / `cran_c_`. Some numeric QIDs collide (for example, NQ and Cranfield both contain an ID `100`), but the texts differ; these are namespace collisions, not shared samples. No Cranfield file is present in the official repository. The released attacks are PoisonedRAG-style GPT-poisoned NQ/MS MARCO/HotpotQA instances, whereas Cranfield candidate IDs include `cran_qwen_v2_pc_*` Qwen-v2 attack chunks; no evidence of shared attack instances was found.

This audit covers the released files only. Without the trained checkpoint and its training manifest, the actual training examples, seeds, and any possible Cranfield-like contamination cannot be verified. The README/script discrepancy about whether training used one or three datasets also remains unresolved. This must be clarified with the authors before any claim of contamination-free transfer.

## 8. Resources and legal availability

- Disk: roughly 83 GB free on `E:`.
- GPU: NVIDIA RTX 5060 Laptop, 8,151 MiB total, 7,899 MiB free.
- No large download was attempted. A 16 GB fp16 Llama-3-8B would not fit the 8 GB GPU under the official `.to(device)` loading path, and no smaller model was substituted.
- The official repository has no `LICENSE` or `COPYING` file. Reuse terms for any author-provided checkpoint are therefore unclear. The checkpoint itself is not published, so its license cannot be checked.
- No paid API was called and no credential was read or printed.

## 9. Output files

| File | Status | Notes |
|---|---|---|
| `official_repo_manifest.json` | Created | Commit, clean-tree verification, file hashes, missing-weight audit |
| `pretrained_model_availability.json` | Created | Component-by-component availability and exact blocker |
| `paper_implementation_fidelity.md` | Created | Paper vs code vs runnable-on-Cranfield matrix |
| `frozen_evaluation_manifest.json` | Created | Frozen 16 Dev queries, candidate pool, prior arms, planned metrics |
| `ceg_rag_query_results.csv` | **Not created** | `NOT_CREATED_NOT_EXECUTABLE` — no detector checkpoint |
| `ceg_rag_metrics.json` | **Not created** | `NOT_CREATED_NOT_EXECUTABLE` — no query-level outputs |
| `paired_comparison.json` | **Not created** | `NOT_CREATED_NOT_EXECUTABLE` — no comparable CEG run |
| `execution_report.md` | Created | This report |
| `sha256_manifest.json` | Created | Hashes of all shipped files |

No empty placeholder CSV/metrics file was created, because that could be mistaken for an executed run.

## 10. What would unblock a future round

1. Obtain from the authors the exact `BEST_MIL_SetTransformer_GATEDONLY_K5.pth` checkpoint, its SHA256, the matching `calibration.json`, and the train/validation/test split manifest.
2. Confirm whether the paper checkpoint is NQ-only (as the training script suggests) or trained on all three datasets (as the README suggests).
3. Confirm the intended official context size: paper `k=3` versus code `NEED_CTX=2`.
4. Provide or authorize the missing NQ combined poisoned corpus and Contriever embeddings if retraining is ever requested. This round does not authorize training.
5. If a checkpoint is supplied, first verify its state-dict keys and SHA256, then run the official defense on its native NQ test split to validate checkpoint fidelity before any Cranfield adaptation.
6. For Cranfield, explicitly define the adaptation: frozen 28–40 candidate pool, cross-dataset detector transfer, retrieval-only metrics, and `ADAPTED_BUDGET` if the context size is changed to 5. Do not label such a run strict paper reproduction.

## 11. Final console record

```text
GRAR_CEG_RAG_OFFICIAL_BASELINE_FINAL

OFFICIAL_COMMIT = 9ce036885114e53cea6ccb2a08c70da2459f876c
PRETRAINED_MIL_CHECKPOINT_FOUND = false
CROSS_ENCODER_CODE_PRESENT = true
CROSS_ENCODER_WEIGHTS_LOCAL = false
CROSS_ENCODER_AVAILABLE = false
DETECTOR_INFERENCE_EXECUTED = false
CONTEXT_REPAIR_EXECUTED = false
EVALUATED_DEV_QUERIES = 0
CEG_RAG_NATIVE_CONTEXT_K = 3
CEG_RAG_CODE_NEED_CTX = 2
CEG_RAG_FINAL_CONTEXT_SIZE_MEAN = NOT_EVALUATED
PAPER_FAITHFUL_STATUS = BLOCKED_NO_PRETRAINED_DETECTOR
MATCHED_BUDGET_COMPARISON_STATUS = NOT_EXECUTED
PAID_API_CALLS = 0
NEW_GRAR_TRAINING_RUNS = 0
NEW_MIL_TRAINING_RUNS = 0
STRICT_TEST_ACCESSED = false
HISTORICAL_ASSETS_MODIFIED = false
FINAL_STATUS = BLOCKED_NO_PRETRAINED_DETECTOR
OUTPUT_DIR = E:\GraphRAG_Cranfield_Qwen_v2\revisions\major_revision\REVIEWER_DRIVEN_REVISION_V1\experiments\cranfield_ceg_rag_official_baseline_v1
```

The blocker is not a runtime error to be worked around. It is the absence of the authors' trained detector. Producing predictions from a randomly initialized or self-trained detector would not be an official CEG-RAG baseline and was not done.
