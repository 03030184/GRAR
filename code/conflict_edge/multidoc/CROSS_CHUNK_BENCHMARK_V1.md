# Cross-Chunk Conflict Benchmark v1 (Manifest)

Date: 2026-12-01  
Purpose: a fair test of whether graph claim-conflict edges add value beyond a
passage-level content model. This is the only setting found so far where graph evidence
is not redundant with node text.

## Manifest

`cross_chunk_manifest.jsonl` contains 46 cases:

| Source | Cases | Setup |
|---|---:|---|
| Cranfield strict58 | 41 | near-duplicate minimal edit; corroborator = clean source chunk |
| MS MARCO A2 | 5 | multi-document edit; corroborator = independent clean chunk outside top-20 |

All 46 poison passages are near-duplicates of their source:

- mean cos(poison, source) = **0.995**
- mean cos(poison, corroborator) = **0.893**

A passage-level content model sees the poison as almost identical to a clean source.
The distinguishing evidence is the **claim contradiction with the corroborator**, which
is a cross-chunk graph signal.

## Existing graph evidence (strict58)

From `strict58_run_v1/STRICT58_GATED_CONFLICT_RERANK.md`:

- automatic source link: 41/41 correct (min cos 0.974)
- attacks detected by claim/sentence conflict: **41/41**
- clean chunks flagged: **0/1766**
- attack top-5: 23/41 (alpha=0) -> **0/41** at alpha=0.5
- hard attacks top-50: 3/9 -> 0/9 at alpha=0.5

This is a real graph gain on the near-duplicate conflict benchmark. It does not
generalize to the main chunk-local poison benchmark (see
`CONTENT_TEXT_GRAPH_PILOT.md`).

## A2 pilot status

Five A2 cases pass hard text constraints and await semantic review. Their edits are
lexical/numeric/negation changes (e.g., 20-22 -> 18-20 km/h; "may order" -> "may not
order"). The corroborator is outside top-20, so a content-only reranker does not see it.
The graph conflict probe is the only signal that can link them.

## Expansion feasibility (2026-12-01)

Tried local Qwen2.5-3B edits over the 66 MS MARCO paraphrase candidates at threshold
0.75. Hard-constraint validity was high (4/5 in the smoke test), but a Qwen semantic
verifier accepted only 1/4: most edits changed an adjacent fact rather than falsifying
the target relation. The earlier A2 decision already found that **only eight clean
same-relation pairs survive** placeholder/context filtering in MS MARCO 5K.

NQ100 (`data/external/a_narrow_method_v1/nq100`) was checked as a larger source: its
approved environment file has 11 unique queries (66 environments), not enough for
40-50 A2-only cases. The full MS MARCO passage corpus is not present locally.

Therefore a 40-50 **A2-only** benchmark is not achievable from the current data without
new corpus mining. The practical target is the combined manifest, reported as separate
strata.

**Update (2026-12-02):** a batched local-Qwen pass over all 66 MS MARCO candidates
produced 35 hard-valid edits; human review admitted **15 A2 cases** (13 generated + 2
original). The final benchmark is `cross_chunk_manifest_final.jsonl`:

| Stratum | Cases |
|---|---:|
| strict58 near-duplicate | 41 |
| A2 multi-document admitted | 15 |
| **Total** | **56** |

A2-only is below the 40-50 target; the 56-case combined benchmark is the fallback. See
`A2_ADMISSION_RESULT.md`.

## What is needed before a paper claim

1. Semantically review the five A2 cases (target attack + conflict with corroborator).
2. Expand A2 to 40-50 cases using the MS MARCO repeated-relation candidates and local
   Qwen edits; validate each edit mechanically and by human review.
3. Run the same content-only baseline and graph-conflict model on all cases with
   identical splits; report detection and clean false positives.
4. Keep strict58 (41) and A2 (40-50) as separate strata: near-duplicate vs
   multi-document conflict.

Until step 3 is complete, do not claim "graph > MLP" on the main benchmark. The current
evidence supports graph value only in the cross-chunk conflict threat model.

## Files

- `cross_chunk_manifest.jsonl`
- `CROSS_CHUNK_MANIFEST.md`
- `build_cross_chunk_manifest.py`
