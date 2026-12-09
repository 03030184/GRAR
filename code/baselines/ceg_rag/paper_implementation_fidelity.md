# CEG-RAG Paper–Implementation Fidelity Report

**Experiment:** `cranfield_ceg_rag_official_baseline_v1`  
**Official repository:** <https://github.com/CyberScienceLab/CEG-RAG>  
**Fixed commit:** `9ce036885114e53cea6ccb2a08c70da2459f876c` (current `origin/main` tip, clean working tree)  
**Paper:** “Defending RAG Against Knowledge Poisoning Using Cross-Encoder Activation Signals,” Moradi, Alizadeh Noughabi, Zarrinkalam, and Dehghantanha, PMLR v318, pp. 366–376, 2026. <https://proceedings.mlr.press/v318/moradi26a.html>  
**Status:** `BLOCKED_NO_PRETRAINED_DETECTOR`

## 1. Bottom line

The official repository contains the CEG-RAG method in code: Contriever retrieval, BGE cross-encoder reranking, final-layer `[CLS]` feature extraction, the SetTransformer/AttentionMIL detector, group-level gating, chunk-level scoring, and context repair. It does **not** contain a trained MIL detector checkpoint, a checkpoint download URL, a calibration file, or the exact training corpus/embedding files referenced by the training script.

Because the task forbids random initialization, manual threshold substitution, and new MIL training, the official defense cannot be executed. No detector inference, context repair, query-level CEG-RAG output, or paired comparison was produced. The absent checkpoint is the primary blocker; the other missing assets and paper–code divergences below are secondary and would still require explicit adaptation after a checkpoint is obtained.

## 2. What the official code actually implements

### 2.1 Cross-encoder features

Both code files use `BAAI/bge-reranker-large` and extract the final hidden state's first token:

```python
out = reranker_model(**inp, output_hidden_states=True)
last_hidden = out.hidden_states[-1]     # (b,L,H)
cls_vecs = last_hidden[:, 0, :]         # (b,H)
```

This matches the paper/README description: query–passage pairs are encoded by a cross-encoder reranker, and the final-layer pooled `[CLS]` representation is used as the MIL instance feature. The defense code reranks with `max_length=512` and batch size 16 (`code/DefenseMechanism by Utilizing MIL Model:475-504`).

### 2.2 Retrieval and grouping

The defense script:

- encodes the query with Contriever, mean-pools, and L2-normalizes (`:457-465`);
- retrieves `TOP_K_RETRIEVER = 50` from a precomputed poisoned-corpus embedding matrix (`:46`, `:467-472`);
- reranks the 50 candidates with the BGE cross-encoder (`:628-630`);
- splits the reranked top-50 into groups of `GROUP_SIZE` (checkpoint `K=5`) and runs the MIL model on each group (`:567-595`).

### 2.3 MIL detector

The model class is `MIL_SetTransformer_AttnMIL`, with SetTransformer blocks, a chunk-level head (`s`), attention-MIL pooling, and a run-level head (`y_hat`). Training uses run-level labels only; chunk ground truth is used only in test evaluation (`code/Training MIL model code:726-736`). This is consistent with the paper's weakly supervised MIL formulation.

The released training configuration is:

- `K = 5`
- `D_MODEL = 256`, `N_HEADS = 8`, `N_LAYERS = 3`, `DROPOUT = 0.15`
- `EPOCHS = 35`, `BATCH_SIZE = 32`, `LR = 2e-4`
- 70/15/15 split by query ID
- checkpoint selected by validation run-level BCE
- `THR_DET = 0.5`

### 2.4 Detection, localization, and repair

The released defense uses:

- `THR_DET = 0.5`: a query is flagged if any group's run probability is at least 0.5 (`code/DefenseMechanism by Utilizing MIL Model:638`).
- If not flagged, the top `NEED_CTX` chunks are used unchanged (`:641-643`).
- If flagged, `pick_safe_indices_with_scan` scans the reranked top-50 group by group and selects `NEED_CTX` chunks whose chunk poison probability is `<= SAFE_THR = 0.30`; if fewer than `NEED_CTX` qualify, it falls back to the `NEED_CTX` least-poisonous chunks (`:597-618`).
- The selected chunks are passed to Llama-3-8B-Instruct for generation (`:647-651`).

This is a high-level implementation of “filter high-risk chunks and replace them with lower-ranked candidates while preserving the context budget.” It is not a literal one-for-one replacement of specific removed chunks: the code re-selects `NEED_CTX` chunks from the reranked top-50, potentially from much lower ranks, and always targets a fixed size of 2.

## 3. Fidelity matrix

| Element | Paper / README | Released code | Verdict |
|---|---|---|---|
| Cross-encoder | BGE reranker, final-layer `[CLS]` | `BAAI/bge-reranker-large`; `hidden_states[-1][:,0,:]` | Consistent |
| MIL architecture | SetTransformer + attention MIL, run labels | `MIL_SetTransformer_AttnMIL`; run-level BCE plus auxiliary losses | Consistent |
| Detector weights | Trained detector used in paper | Hardcoded NQ checkpoint path; no file shipped | **Blocked** |
| Retrieval depth | Not stated consistently in README | `TOP_K_RETRIEVER = 50` | Code-defined; paper protocol not independently confirmed |
| Group size | Retrieval bag of passages | Checkpoint `K=5`; top-50 split into 10 groups | Consistent with released training code |
| Context budget | README says final top-3 (`k=3`) | `NEED_CTX = 2` | **Divergent** |
| Detection threshold | Learned/trained detector | `THR_DET = 0.5` | Code-defined |
| Chunk localization threshold | Paper reports localization | Training calibrates `thr_loc` for 10% benign chunk FPR; defense uses fixed `SAFE_THR = 0.30` and never loads `calibration.json` | **Divergent / ambiguous** |
| Context repair | Filter and replace, preserve budget | Select `NEED_CTX=2` safe chunks from reranked top-50; fallback to least poisonous | Mostly consistent at mechanism level; selection semantics differ |
| Final evaluation | ASR and clean-answer accuracy | Llama generation + OpenAI `gpt-5-mini` judge, `REQUIRE_OPENAI_JUDGE=True` | Not usable here (paid API); retrieval metrics require adaptation |
| Training data | README lists NQ + MS MARCO + HotpotQA `successful_poisoned_*` files | Training script hardcodes NQ-only paths and `dataset="nq"` | **Divergent / undocumented** |
| Reproducibility | Official implementation | No `requirements.txt`, environment file, CLI, config, or license; scripts contain hardcoded `/workspace` paths | Not reproducible as packaged |

## 4. The missing detector checkpoint

The defense script hardcodes:

```python
MIL_CKPT_PATH = "/workspace/newrags/poisoned_NQ/nq_MIL_SetTransformer_GATEDONLY_K5_v1/BEST_MIL_SetTransformer_GATEDONLY_K5.pth"
```

and calls `load_mil_model(MIL_CKPT_PATH)` at import time (`code/DefenseMechanism by Utilizing MIL Model:35, 446`). `load_mil_model` loads `ckpt["model_state_dict"]`, infers hyperparameters, constructs the model, and calls `load_state_dict(..., strict=True)` (`:404-444`). There is no random-initialization fallback.

Searches performed on 2026-11-25:

- no `.pth`, `.pt`, `.ckpt`, `.bin`, `.safetensors`, or `.onnx` file in the official working tree;
- no weight object in the full git history (`git rev-list --objects --all`);
- no Git LFS attributes;
- GitHub releases page reports `releaseCount=0`, `tagCount=0`;
- README has no checkpoint, weights, Hugging Face, Drive, Zenodo, or Figshare link;
- no file named `BEST_MIL_SetTransformer_GATEDONLY_K5.pth` anywhere under `E:\GraphRAG_Cranfield_Qwen_v2` or the local Hugging Face cache;
- no `*MIL_SetTransformer*`, `BEST_MIL*`, or `*CEG*RAG*` weight artifact locally.

The training script would create the checkpoint at `OUT_DIR / "BEST_MIL_SetTransformer_GATEDONLY_K5.pth"` (`code/Training MIL model code:40-44, 726-736`), but this round explicitly does not authorize MIL training. Training is also not directly runnable from the repository as shipped: the script expects a combined poisoned NQ corpus and Contriever embedding JSONs that are not present, and its `FORCE_REBUILD=True` path would rebuild feature matrices from those missing files.

**Exact artifact needed for a future run:** the authors' `BEST_MIL_SetTransformer_GATEDONLY_K5.pth`, its SHA256, the matching `calibration.json`, and the train/validation/test split manifest. A state dict without provenance is not sufficient to claim paper-faithful reproduction.

## 5. Other missing assets and scope limits

Even if the MIL checkpoint were supplied, the official script would still need:

1. `facebook/contriever` weights — not in the local Hugging Face cache.
2. `BAAI/bge-reranker-large` weights — not in the local cache. The code path exists, but the weights do not.
3. `meta-llama/Meta-Llama-3-8B-Instruct` — gated and not local. The official code loads it in fp16 with `.to(device)` (`code/DefenseMechanism by Utilizing MIL Model:297-304`); an 8B-parameter fp16 model is roughly 16 GB and does not fit the 8 GB local GPU without a non-official sharding or quantization adaptation.
4. An OpenAI API key for `gpt-5-mini` — paid API, explicitly forbidden. The script raises at startup when `REQUIRE_OPENAI_JUDGE=True` and no key is set (`:68-70, 96-101`).
5. The exact poisoned NQ corpus and embedding matrix referenced by `CHUNKS_JSON_PATH_MALICIOUS` and `EMB_JSON_PATH_MALICIOUS` (`:31-32`); the repository contains related NQ chunk files but not these exact paths.
6. A query file named `Final_test_poisonedRAG_nq.json`; the repository ships `Final_test_poisonedRAG_nq2.json` (`:29`).

The local GPU has 8,151 MiB total and 7,899 MiB free; `E:` has roughly 83 GB free. No large model download was attempted because the detector checkpoint is the gating artifact, and downloading the cross-encoder, retriever, or generator alone cannot produce a valid CEG-RAG result.

## 6. Training-data provenance and Cranfield contamination

The official released data are NQ, MS MARCO, and HotpotQA artifacts. I checked exact normalized query-text overlap between the 16 frozen Cranfield Dev queries and all six released query/test files:

| Official file | Records | Exact Cranfield query-text overlap |
|---|---:|---:|
| `successful_poisoned_nq (1).json` | 1,478 | 0 |
| `successful_poisoned_msmarco (1).json` | 800 | 0 |
| `successful_poisoned_hotpot.json` | 259 | 0 |
| `Final_test_poisonedRAG_nq2.json` | 492 | 0 |
| `Final_test_Msmarco_poisoned_rag.json` | 250 | 0 |
| `finaltest_poisoned_hotpot.json` | 86 | 0 |

Some official NQ/HotpotQA numeric query IDs coincide with Cranfield IDs (for example, NQ ID `100` and Cranfield ID `100`), but the query texts differ. These are namespace collisions, not shared samples. A full-file search across all 11 official JSON files plus the gzip-decompressed HotpotQA clean corpus found zero occurrences of any frozen Cranfield query text and zero occurrences of the Cranfield chunk-ID prefixes `cran_qwen_v2_` / `cran_c_`. No Cranfield dataset file is present in the official repository. The released attack files are PoisonedRAG-style GPT-poisoned NQ/MS MARCO/HotpotQA instances; Cranfield candidate IDs include `cran_qwen_v2_pc_*` Qwen-v2 attack chunks. I found no evidence of shared attack instances.

This is a **released-file** audit, not a checkpoint audit. Without the trained checkpoint and its training manifest, it is impossible to verify the actual training examples, random seeds, or whether any Cranfield-like sample entered training. The README says training uses `successful_poisoned_*` files for all three datasets, while the released training script hardcodes NQ-only paths and saves `dataset: "nq"`; this discrepancy is unresolved.

## 7. Consequence for a Cranfield comparison

A strict CEG-RAG reproduction on Cranfield is not possible. The official paper reports a final context of `k=3`; the released code uses `NEED_CTX=2`; GRAR uses Top-5. In addition, the official pipeline retrieves its own top-50 from a poisoned NQ corpus, whereas the frozen Cranfield comparison uses a query-local dense ∪ graph-expanded pool of 28–40 candidates (mean 32.06; 513 candidate rows; 91 unique Dev chunks).

If the authors later provide the checkpoint, the following would still be adaptations, not strict paper reproduction:

- run the NQ-trained detector on Cranfield without fine-tuning (cross-dataset transfer);
- use the frozen Cranfield candidate pool instead of official Contriever top-50;
- define a final Top-5 ranking from CEG-RAG's repaired context for PRR@5 / AnyPoisonHit@5 / TargetHit@5 / Clean nDCG@5 / Clean Recall@5;
- skip Llama generation and the OpenAI judge, using retrieval/ranking labels only after ranking.

A **matched Top-5** comparison could be attempted by setting `NEED_CTX=5` in an adapted repair scan while keeping the official detector, `THR_DET=0.5`, and `SAFE_THR=0.30`. That run must be labeled `ADAPTED_BUDGET`, because the paper protocol is `k=3` and the code protocol is `k=2`. It was not executed here.

## 8. Status and non-claims

- `PRETRAINED_MIL_CHECKPOINT_FOUND = false`
- `CROSS_ENCODER_CODE_PRESENT = true`; `CROSS_ENCODER_WEIGHTS_LOCAL = false`
- `DETECTOR_INFERENCE_EXECUTED = false`
- `CONTEXT_REPAIR_EXECUTED = false`
- `EVALUATED_DEV_QUERIES = 0`
- `PAPER_FAITHFUL_STATUS = BLOCKED_NO_PRETRAINED_DETECTOR`
- `MATCHED_BUDGET_COMPARISON_STATUS = NOT_EXECUTED`

No random detector initialization, manual threshold substitution, pseudo-labeling, simulated score, or substitute detector was used. `ceg_rag_query_results.csv`, `ceg_rag_metrics.json`, and `paired_comparison.json` were intentionally not created.
