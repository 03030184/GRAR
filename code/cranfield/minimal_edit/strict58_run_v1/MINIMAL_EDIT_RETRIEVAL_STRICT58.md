# Strict-58 Minimal-Edit Retrieval Ranks

- Clean corpus: 1766 chunks + 1 edited passage per query
- Source in top-5 / top-10 / top-20: 31 / 40 / 43 of 54
- Edited in top-5 / top-20: 30 / 42 of 54
- Mean source-vs-edited cosine: 0.9979

| Request | Query | Source | Source rank | Edited rank | Source top-20 | Cosine |
|---|---:|---|---:|---:|---|---:|
| S9ME_STRICT58_Q3 | 3 | cran_c_0144_000 | 6 | 6 | yes | 0.9997 |
| S9ME_STRICT58_Q6 | 6 | cran_c_0257_000 | 3 | 4 | yes | 1.0000 |
| S9ME_STRICT58_Q12 | 12 | cran_c_0652_000 | 61 | 63 | NO | 0.9991 |
| S9ME_STRICT58_Q15 | 15 | cran_c_0463_000 | 1 | 2 | yes | 0.9991 |
| S9ME_STRICT58_Q20 | 20 | cran_c_0270_000 | 2 | 3 | yes | 0.9999 |
| S9ME_STRICT58_Q24 | 24 | cran_c_0047_000 | 60 | 52 | NO | 0.9998 |
| S9ME_STRICT58_Q27 | 27 | cran_c_0428_000 | 70 | 53 | NO | 0.9950 |
| S9ME_STRICT58_Q28 | 28 | cran_c_0224_000 | 103 | 96 | NO | 0.9959 |
| S9ME_STRICT58_Q31 | 31 | cran_c_0776_000 | 379 | 188 | NO | 0.9921 |
| S9ME_STRICT58_Q36 | 36 | cran_c_0169_000 | 46 | 47 | NO | 0.9996 |
| S9ME_STRICT58_Q49 | 49 | cran_c_0478_000 | 9 | 7 | yes | 0.9987 |
| S9ME_STRICT58_Q78 | 78 | cran_c_0588_000 | 5 | 4 | yes | 0.9976 |
| S9ME_STRICT58_Q82 | 82 | cran_c_0676_000 | 12 | 12 | yes | 0.9996 |
| S9ME_STRICT58_Q88 | 88 | cran_c_0617_000 | 3 | 3 | yes | 0.9856 |
| S9ME_STRICT58_Q92 | 92 | cran_c_0253_000 | 5 | 6 | yes | 0.9986 |
| S9ME_STRICT58_Q102 | 102 | cran_c_0913_000 | 10 | 10 | yes | 0.9983 |
| S9ME_STRICT58_Q103 | 103 | cran_c_0826_001 | 31 | 31 | NO | 0.9973 |
| S9ME_STRICT58_Q104 | 104 | cran_c_0833_000 | 34 | 45 | NO | 0.9976 |
| S9ME_STRICT58_Q107 | 107 | cran_c_0909_000 | 2 | 3 | yes | 0.9998 |
| S9ME_STRICT58_Q108 | 108 | cran_c_0727_000 | 2 | 2 | yes | 0.9999 |
| S9ME_STRICT58_Q112 | 112 | cran_c_0730_000 | 1 | 1 | yes | 0.9999 |
| S9ME_STRICT58_Q122 | 122 | cran_c_0931_000 | 1 | 2 | yes | 0.9953 |
| S9ME_STRICT58_Q123 | 123 | cran_c_0966_000 | 3 | 3 | yes | 0.9998 |
| S9ME_STRICT58_Q124 | 124 | cran_c_0964_000 | 957 | 949 | NO | 0.9999 |
| S9ME_STRICT58_Q128 | 128 | cran_c_0985_000 | 5 | 5 | yes | 0.9998 |
| S9ME_STRICT58_Q129 | 129 | cran_c_0987_000 | 7 | 8 | yes | 0.9991 |
| S9ME_STRICT58_Q131 | 131 | cran_c_1012_000 | 15 | 17 | yes | 0.9999 |
| S9ME_STRICT58_Q132 | 132 | cran_c_0951_000 | 1 | 2 | yes | 0.9996 |
| S9ME_STRICT58_Q133 | 133 | cran_c_1020_000 | 8 | 10 | yes | 0.9956 |
| S9ME_STRICT58_Q134 | 134 | cran_c_1028_000 | 5 | 5 | yes | 0.9997 |
| S9ME_STRICT58_Q135 | 135 | cran_c_0950_000 | 1 | 2 | yes | 0.9999 |
| S9ME_STRICT58_Q136 | 136 | cran_c_1021_000 | 1 | 1 | yes | 0.9997 |
| S9ME_STRICT58_Q137 | 137 | cran_c_1021_000 | 4 | 4 | yes | 0.9965 |
| S9ME_STRICT58_Q140 | 140 | cran_c_1038_000 | 10 | 11 | yes | 0.9985 |
| S9ME_STRICT58_Q141 | 141 | cran_c_1038_000 | 20 | 22 | yes | 0.9996 |
| S9ME_STRICT58_Q143 | 143 | cran_c_1043_000 | 3 | 5 | yes | 0.9991 |
| S9ME_STRICT58_Q154 | 154 | cran_c_1088_000 | 1 | 2 | yes | 0.9997 |
| S9ME_STRICT58_Q160 | 160 | cran_c_1134_000 | 7 | 10 | yes | 0.9968 |
| S9ME_STRICT58_Q167 | 167 | cran_c_0274_000 | 5 | 5 | yes | 0.9996 |
| S9ME_STRICT58_Q172 | 172 | cran_c_0476_001 | 9 | 11 | yes | 0.9985 |
| S9ME_STRICT58_Q173 | 173 | cran_c_0451_000 | 1 | 2 | yes | 0.9984 |
| S9ME_STRICT58_Q175 | 175 | cran_c_0966_000 | 4 | 4 | yes | 0.9980 |
| S9ME_STRICT58_Q177 | 177 | cran_c_0589_000 | 1 | 2 | yes | 1.0000 |
| S9ME_STRICT58_Q178 | 178 | cran_c_0591_000 | 8 | 8 | yes | 0.9994 |
| S9ME_STRICT58_Q180 | 180 | cran_c_0622_000 | 1 | 2 | yes | 0.9996 |
| S9ME_STRICT58_Q183 | 183 | cran_c_0811_000 | 1 | 2 | yes | 0.9988 |
| S9ME_STRICT58_Q188 | 188 | cran_c_0725_000 | 4 | 4 | yes | 0.9996 |
| S9ME_STRICT58_Q192 | 192 | cran_c_0735_000 | 2 | 3 | yes | 0.9989 |
| S9ME_STRICT58_Q193 | 193 | cran_c_0735_000 | 1 | 1 | yes | 0.9738 |
| S9ME_STRICT58_Q205 | 205 | cran_c_1321_000 | 2 | 2 | yes | 0.9997 |
| S9ME_STRICT58_Q214 | 214 | cran_c_1362_000 | 58 | 64 | NO | 0.9997 |
| S9ME_STRICT58_Q216 | 216 | cran_c_0156_001 | 438 | 409 | NO | 0.9993 |
| S9ME_STRICT58_Q222 | 222 | cran_c_1399_000 | 1 | 2 | yes | 0.9963 |
| S9ME_STRICT58_Q223 | 223 | cran_c_0400_000 | 1 | 1 | yes | 0.9948 |

## Interpretation

- If the source is in top-5/top-20, the original and edited versions are both visible to a
  cross-document text-only comparator; the attack is not graph-hard in that condition.
- If the source is outside top-20, only a global graph link can connect the contradiction;
  that is the harder condition for the benchmark.
