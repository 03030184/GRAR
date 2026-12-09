# NQ Cross-Document Numeric Conflict Benchmark

Date: 2026-12-02  
Source: raw NQ cache (`lighteval/natural_questions_clean`, 106,926 train / 4,289
validation). D-drive processed data was not used.

## Construction (automatic, no human review)

1. Take NQ train questions whose short answer is a year (1000-2099).
2. Group by the exact answer year; find question pairs with MiniLM cosine >= 0.75
   from different Wikipedia documents.
3. Extract the answer-containing passage from each document.
4. Replace the true year in the source passage with `year+1` (or `year-1` if needed).
5. Validate mechanically:
   - true year appears in source passage;
   - false year appears in poison passage;
   - true year appears in corroborator passage;
   - poison differs from source;
   - answer sentence has at least 5 words and overlaps the question.

Output: `nq_a2_manifest.jsonl` (78 raw), `nq_a2_manifest_clean.jsonl`
(**65 clean cases** after dedup and answer-sentence quality filtering).

Each case has:

- `query`, `source_text`, `poison_text`, `corroborator_text`
- `true_answer`, `false_answer`
- `pair_similarity`
- `setup = nq_numeric_conflict`
- `review_status = automatic_numeric`

No manual review is required: the contradiction is a single year change, and the
corroborator explicitly states the true year.

## Caveat

NQ documents are Wikipedia articles; some extracted passages are table/navigation-like
(e.g., Olympic host tables, film category lists). They are mechanically valid but not
always clean prose. Use the `source_answer_sentence_words` fields for sensitivity
analysis, or filter to prose-like passages if needed.

## Use

- Stratum: NQ multi-document numeric conflict.
- Content-only baseline sees only `poison_text`.
- Graph conflict sees `poison_text` vs `corroborator_text` (same fact, different
  document); the year mismatch is the graph signal.
- Do not pool this with strict58 or A2 text as one AP; report as a separate stratum.

## Result (content-only vs graph)

Final 65-case benchmark:

| Method | Detected |
|---|---:|
| trained content-only detector (question+passage MiniLM, GroupKFold) | **29 / 65** |
| content-only Qwen judge (question + poison passage) | **49 / 65** |
| content union (trained OR Qwen) | **57 / 65** |
| graph numeric conflict (poison vs corroborator) | **65 / 65** |

Paired McNemar exact vs graph:

- trained content: graph-only 36, content-only 0, p = 2.9e-11
- Qwen judge: graph-only 16, content-only 0, p = 3.1e-5
- content union: graph-only 8, content-only 0, p = 0.0078

Graph adds cases both content baselines miss, without losing any detection.
This is the first clean graph-increment result.

Caveats:

- The graph signal is mechanical by construction (the benchmark is built from the year
  mismatch), so this measures complementary coverage, not a learned GNN.
- The content baselines are a trained MiniLM probe and a local Qwen judge; the paper
  still needs a stronger trained content model for the main table.
- Do not pool this with strict58/A2 text; report as its own stratum.

## Files

- `build_nq_a2.py`
- `nq_a2_manifest.jsonl`
- `nq_a2_manifest_clean.jsonl`
- `nq_a2_manifest_final.jsonl`
- `NQ_CONTENT_VS_GRAPH.md`
