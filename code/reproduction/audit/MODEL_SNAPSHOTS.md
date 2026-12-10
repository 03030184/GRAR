# Model and prompt snapshot register (R4-10)

Date: 2026-12-09

This register records the model identifiers and generation settings used in the
revision. Provider-hosted models do not expose immutable weight hashes; we record
the provider model ID, the experimental window, and the request configuration.
This is a reproducibility boundary, not a claim that a provider snapshot is
permanently pinned.

## Models

| Role | Identifier | Where used | Notes |
|---|---|---|---|
| Main typed-poison generator | `qwen3.6-flash` (DashScope, OpenAI-compatible) | Cranfield/MS MARCO typed poison; original judge | temperature 0.2, max 600 output tokens for generation; judge temperature 0.0, max 900 |
| Local answer generator | `Qwen/Qwen2.5-3B-Instruct` | strict58 / adaptive local Gen-ASR | max_new_tokens 320 (strict58), 256 (adaptive); local weights not redistributed |
| Cross-generator attacker/judge | `deepseek-flash` via the authors' OpenAI-compatible proxy | NQ style-preserving, cross-generator, added judge calibration | endpoint and credential are environment-configured; no endpoint is stored in the public repo |
| Embedding encoder | `sentence-transformers/all-MiniLM-L6-v2` | retrieval, graph features, baselines | frozen 384-d; see the model card for the exact revision |
| LoRA base model | `meta-llama/Llama-3.2-3B-Instruct` | LoRA poison generator | LoRA r=16, alpha=32, 24.3M trainable; adapter not redistributed |
| External baseline encoders | `BAAI/bge-reranker-large`, Contriever, Stella | baseline adapters | third-party models; not redistributed |

## Prompt/schema locations

- KG extraction prompt and JSON schema:
  `robustness/08_extract_kg_cache_cranfield_qwen_v2.py` and the supplement.
- Poison generation prompt:
  `robustness/02_generate_poison_pool_cranfield_qwen_v2.py`.
- Answer-generation prompt:
  `robustness/18_run_answer_generation_qwen_v2.py`.
- LLM-judge rubric/prompt:
  `robustness/19_run_answer_judge_qwen_v2.py` and the supplement.
- Error recovery/retry/fallback:
  `fallback_extract_from_text` in the extractor; request retry logic in the
  generation/judge scripts; documented in the supplement.

## Non-pinning statement

The provider does not expose a weight hash or immutable snapshot ID for
`qwen3.6-flash` or `deepseek-flash`. The paper therefore reports the model ID,
prompt, decoding settings, and the date/window of the run, and does not claim a
bitwise-reproducible API snapshot. Frozen request/response records are retained in
the private revision package; the public repository contains code, prompts, and
aggregate records only.
