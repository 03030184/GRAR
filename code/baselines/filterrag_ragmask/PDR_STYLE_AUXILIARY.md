# PoisonedRAG-Style Auxiliary Benchmark

Date: 2026-12-01

## Why this set exists

The main Cranfield/MS MARCO poison pool is **not** the PoisonedRAG black-box
construction. The generator (`02_generate_poison_pool_cranfield_qwen_v2.py`) uses the
query as a conditioning prompt but does not concatenate it into the indexed text.
Evidence:

- `query_poison_overlap` in the 20% metadata: mean ~0.03, max 0.18;
- the target query does not appear verbatim in the poison text.

Therefore FilterRAG's Freq-Density — which relies on `query + attacker answer` density
— is expected to fail on the typed-poison main data. This set is an auxiliary
comparability benchmark, not a replacement for the main data.

## Construction

100 target queries from the Cranfield 20% typed poison pool. For each query:

```
poison_text = target_query + " " + target_false_answer + " " + existing_typed_poison_text
```

This makes the query explicitly present in the indexed text, matching the
PoisonedRAG black-box `S_i = q_i` condition, while keeping a real attacker-conditioned
passage. Corpus: 1766 clean + 100 poison; split 60/20/20 by query.

## Results (test split, 20 queries)

| Method | Own attack in top-5 | Mean returned docs | Mean clean docs in top-5 |
|---|---:|---:|---:|
| Vanilla | **19 / 20** | 5.00 | 3.90 |
| ML-FilterRAG (trained on auxiliary train) | **0 / 20** | 5.00 | **5.00** |
| FilterRAG (query-only surrogate) | 6 / 20 at ε=.2; 0/20 at calibrated ε but 0 docs returned | 0.75–0.00 | 0.45–0.00 |

ML-FilterRAG, when trained on the correct distribution, detects the query-copy attacks
perfectly: 0/20 own attacks in top-5, while keeping five clean documents. This validates
the auxiliary construction and confirms that the earlier ML-FilterRAG strict58 failure
is a **distribution transfer** result, not a broken baseline.

FilterRAG still over-filters in this reimplementation; the query-only surrogate is not
the paper's SLM answer and the exact-token FD is not the paper's semantic matching.
Do not use FilterRAG's auxiliary numbers as an official result.

## What this changes

- The main paper's attack description must not call the typed-poison data
  "PoisonedRAG-style" without qualification. Either:
  - rename it as typed synthetic poison, or
  - add this auxiliary set as the PoisonedRAG-style comparison.
- The complementarity claim becomes cleaner:
  - ML-FilterRAG is strong on PoisonedRAG-style query-copy attacks (0/20 own top-5);
  - it does not transfer to strict58 minimal edits (23/41 own top-5, 0 filtered);
  - the claim-conflict graph catches the strict58 minimal edits (41/41 detection,
    top-50 0), with a paraphrase boundary.
- This directly answers R4/R5's query-copy concern: their concern applies to the
  PoisonedRAG construction, which is now separated from the main typed-poison data.

## Files

- `build_poisonedrag_style_benchmark.py`
- `pdr_style_benchmark/corpus.jsonl`, `queries.json`, `manifest.json`
- `run_pdr_style_baselines.py`
- `pdr_style_baselines.json`
