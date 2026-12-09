# Minimal-Edit Retrieval Ranks

- Dev pool: 91 chunks + 1 edited passage per row
- Source in top-5 / top-10 / top-20: 4 / 5 / 7 of 8
- Edited passage in top-5 / top-20: 3 / 8 of 8

| Request | Query | Source chunk | Source rank | Edited rank | Source top-20 |
|---|---:|---|---:|---:|---|
| S9ME_CRAN_Q100 | 100 | cran_c_0822_000 | 1 | 2 | yes |
| S9ME_CRAN_Q121 | 121 | cran_c_1146_000 | 1 | 3 | yes |
| S9ME_CRAN_Q144 | 144 | cran_c_1045_000 | 1 | 2 | yes |
| S9ME_CRAN_Q148 | 148 | cran_c_1050_000 | 12 | 19 | yes |
| S9ME_CRAN_Q194 | 194 | cran_c_0740_000 | 7 | 8 | yes |
| S9ME_CRAN_Q195 | 195 | cran_c_0739_000 | 21 | 17 | NO |
| S9ME_CRAN_Q198 | 198 | cran_c_0889_000 | 5 | 6 | yes |
| S9ME_CRAN_Q211 | 211 | cran_c_1173_000 | 19 | 16 | yes |

## Interpretation

- If the source is in top-5/top-20, both the original and edited versions are visible
  to a cross-document text-only comparator. That is the easy condition.
- If the source is outside top-20, a passage-level or top-k text-only method cannot
  see the contradiction; a global graph link is the only route. That is the A2 condition.
