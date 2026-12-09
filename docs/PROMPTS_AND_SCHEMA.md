# Prompts, schema, and extraction rules

The manuscript supplement contains the full extraction prompt, node/relation
schema, JSON schema, retry/fallback rules, and judge rubric. This file maps those
items to the public code.

## Graph extraction

- Script: `code/main_pipeline/08_extract_kg_cache_cranfield_qwen_v2.py`
- The system prompt is defined in the `extract_*` call around the
  `"You are an information extraction system..."` string.
- The schema description is passed as `KG_SCHEMA_DESCRIPTION`.
- The extraction is explicitly instructed to use only the passage, not outside
  knowledge, and not to judge truth.
- Deterministic fallback extraction is implemented as
  `fallback_extract_from_text(...)` when the LLM response is invalid.
- The graph is built from the extraction cache by
  `09_build_kg_for_poison_rate_datasets_qwen_v2.py` and converted to PyG by
  `10_build_pyg_graph_for_gnn_qwen_v2.py`.

Node types: Chunk, Claim, Entity, Triple, Query, Document, Provider.
Relations are directed and typed; the exact relation inventory is in the
supplement and in the KG builder.

## Poison generation

- Cranfield typed poison: `code/main_pipeline/02_generate_poison_pool_cranfield_qwen_v2.py`
  (`system_prompt` and `user_prompt`).
- MS MARCO templates: `code/main_pipeline/msmarco_templates/01_generate_robust_poison_pool_qwen_v2.py`.
- NQ strong/answer-conditioned and DeepSeek style-preserving:
  `code/multidataset/nq/make_nq_strong_poison_v3.py`,
  `make_nq_deepseek_poison.py`, `make_nq_deepseek_stealth.py`.
- Cross-generator stress: `code/attack_generation/cross_generator/`.
- Llama-3.2-3B LoRA: `code/attack_generation/llama_lora/build_lora_data.py`
  and `train_lora.py`.

## Answer generation and judging

- Answer generation: `code/main_pipeline/18_run_answer_generation_qwen_v2.py`
  and `run_unified_sparse_rgcn_answer_gen.py`.
- LLM judge: `code/main_pipeline/19_run_answer_judge_qwen_v2.py`
  and `run_unified_sparse_rgcn_answer_judge.py`.
- The judge returns Gen-ASR / CleanSupported labels; the prompt and rubric are
  in those scripts and in the supplement.
- The judge model is served through the DashScope-compatible API; credentials
  are read from environment variables, never from this repository.

## Human evaluation

- Second annotator: `code/human_eval/second_annotator/` (aggregate JSON only;
  raw per-case sheets and annotator notes are not redistributed).
- Human-written adversarial passages: `code/human_eval/human_written/`
  (aggregate summary and result summaries only; passage texts are not redistributed).

## Note on model snapshots

The original experiments used API-served Qwen models and a local
Llama-3.2-3B checkpoint. Exact provider snapshots may change over time; the
scripts record the model names used at run time. The manuscript reports this as
a reproducibility boundary rather than claiming a pinned public snapshot.
