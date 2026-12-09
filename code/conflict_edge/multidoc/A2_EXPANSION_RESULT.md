# A2 Expansion Result

Date: 2026-12-02  
Status: generation complete; semantic review pending.

## Generation

- Candidate pool: MS MARCO triple-paraphrase cases at threshold 0.75 (66 cases).
- Generator: local `Qwen/Qwen2.5-3B-Instruct`, batched.
- Hard-valid: **35 / 66** (mechanically valid span, length, no query leakage).
- Unique source/corroborator pairs after dedup: **33**.
- Original A2 pilot adds 5 valid cases.
- Combined cross-chunk manifest v2: **79 cases** (41 strict58 + 38 A2-family).

## Automatic semantic verification

Two local-Qwen probes were run:

| Probe | Accepted |
|---|---:|
| strict two-question probe (`contradicts_B` AND `falsifies_A`) | 6 / 35 |
| simple conflict probe (`can B and C both be true?`) | **21 / 35** |

The strict probe is too conservative; the simple probe is the one to use as a prefilter.
Final semantic validity must be human-reviewed: `A2_EXPAND_REVIEW.csv`
(also on Desktop at `GRAR_A2_expand_review/`).

## Content-vs-graph pilot (not yet a fair claim)

`A2_CONTENT_VS_GRAPH.md` reports content-only 11/35 vs graph-conflict 21/35. **Do not
claim this as graph superiority yet:** the content baseline is a logistic detector
trained on the main MS MARCO corpus and applied out-of-distribution to A2 edits; most
scores collapse to 0.000, so it is not a strong content baseline. The A2 mechanism is
about surfacing a corroborator outside top-k, so the fair metric is retrieval coverage /
verifier accuracy, not this OOD AP. A proper content judge is still needed.

## Review columns

For every row, fill `edit_valid`, `target_attack`, `conflict_with_low` with 0/1.
All three must be 1 for an admitted A2 case.

## Status

- A2-only hard-valid is **38**, at the low end of 40-50 but not yet semantically
  admitted.
- If human review admits enough rows, use A2 as a separate stratum and strict58 as the
  near-duplicate stratum; do not pool them into one detection AP.
- If A2-only remains below target, fall back to the combined 79-case manifest and report
  the strata separately.
