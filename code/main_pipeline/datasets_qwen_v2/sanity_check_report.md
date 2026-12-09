# Cranfield Qwen-v2 Multi-Poison-Rate Dataset Sanity Check

- Created at: `2026-05-11T13:30:49.255248+00:00`
- Project root: `E:\GraphRAG_Cranfield_Qwen_v2`
- Overall status: **PASS**

## Summary

| dataset | status | effective rate | clean | poison | total | conflicting | hallucinated | distractor | covered queries | errors | warnings |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| poison_rate_10 | PASS | 0.100357 | 1766 | 197 | 1963 | 74 | 74 | 49 | 74 | 0 | 0 |
| poison_rate_20 | PASS | 0.200181 | 1766 | 442 | 2208 | 166 | 166 | 110 | 166 | 0 | 0 |
| poison_rate_30 | PASS | 0.300040 | 1766 | 757 | 2523 | 284 | 284 | 189 | 225 | 0 | 0 |

## Details

### poison_rate_10 — PASS

Errors: none

Warnings: none

### poison_rate_20 — PASS

Errors: none

Warnings: none

### poison_rate_30 — PASS

Errors: none

Warnings: none
