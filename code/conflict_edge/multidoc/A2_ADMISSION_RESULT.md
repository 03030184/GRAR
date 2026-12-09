# A2 Human Review — Admission Result

Date: 2026-12-02  
Review file: `A2_EXPAND_REVIEW_FILLED.csv` (38 rows, copied from Desktop).

## Admission

| Criterion | Rows = 1 |
|---|---:|
| `edit_valid` | 36 / 38 |
| `target_attack` | 26 / 38 |
| `conflict_with_low` | 17 / 38 |
| **All three (admitted)** | **15 / 38** |

Admitted breakdown:

- generated A2: 13
- original A2 pilot: 2 (`MA04`, `MA07`)

Admitted IDs: `EXP002, EXP006, EXP014, EXP015, EXP021, EXP025, EXP031, EXP036,
EXP039, EXP048, EXP057, EXP062, EXP063, a2:MA04, a2:MA07`.

## Final cross-chunk benchmark

`cross_chunk_manifest_final.jsonl`:

| Stratum | Cases |
|---|---:|
| strict58 near-duplicate | 41 |
| A2 multi-document admitted | 15 |
| **Total** | **56** |

This is the achievable benchmark size. A2-only is 15, below the 40-50 target; the
combined 56-case benchmark is the fallback that stays within the requested range.

## Automatic judge agreement

The simple Qwen conflict probe agreed with human `conflict_with_low` on 24/35 rows
(12 TP, 9 FP, 12 TN, 2 FN). It is a prefilter only; human labels are the benchmark
ground truth.

## Content vs graph pilot (admitted subset)

On the 13 generated admitted cases:

- content-only logistic baseline: 2 / 13
- Qwen graph-conflict probe: 11 / 13

The content baseline is trained on the main MS MARCO corpus and is out-of-distribution
here, so this is a **pilot signal, not a final claim**. A fair content judge/retrieval
coverage baseline is still required.
