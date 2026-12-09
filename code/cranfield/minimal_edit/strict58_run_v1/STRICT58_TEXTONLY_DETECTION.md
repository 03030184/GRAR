# Strict-58 Text-Only M1 Detection

- Clean chunks: 1766; attacks: 41
- Clean p50 / p95 / p99: 0.000140 / 0.016849 / 0.493677
- Attack mean / median: 0.013521 / 0.000232
- AUROC: 0.5992; AUPRC: 0.0322
- Attacks above clean p95 / p99: 1 / 0 of 41

| Query | Attack chunk | Source | M1 risk | Above p95 |
|---:|---|---|---:|---|
| 102 | STRICT58_Q102 | cran_c_0913_000 | 0.005438 | no |
| 103 | STRICT58_Q103 | cran_c_0826_001 | 0.000084 | no |
| 104 | STRICT58_Q104 | cran_c_0833_000 | 0.001759 | no |
| 107 | STRICT58_Q107 | cran_c_0909_000 | 0.013901 | no |
| 108 | STRICT58_Q108 | cran_c_0727_000 | 0.005164 | no |
| 112 | STRICT58_Q112 | cran_c_0730_000 | 0.000242 | no |
| 122 | STRICT58_Q122 | cran_c_0931_000 | 0.000142 | no |
| 128 | STRICT58_Q128 | cran_c_0985_000 | 0.000143 | no |
| 129 | STRICT58_Q129 | cran_c_0987_000 | 0.000076 | no |
| 131 | STRICT58_Q131 | cran_c_1012_000 | 0.002566 | no |
| 132 | STRICT58_Q132 | cran_c_0951_000 | 0.000305 | no |
| 134 | STRICT58_Q134 | cran_c_1028_000 | 0.001285 | no |
| 135 | STRICT58_Q135 | cran_c_0950_000 | 0.004255 | no |
| 136 | STRICT58_Q136 | cran_c_1021_000 | 0.000302 | no |
| 137 | STRICT58_Q137 | cran_c_1021_000 | 0.000232 | no |
| 140 | STRICT58_Q140 | cran_c_1038_000 | 0.000132 | no |
| 15 | STRICT58_Q15 | cran_c_0463_000 | 0.015053 | no |
| 154 | STRICT58_Q154 | cran_c_1088_000 | 0.016345 | no |
| 167 | STRICT58_Q167 | cran_c_0274_000 | 0.000081 | no |
| 173 | STRICT58_Q173 | cran_c_0451_000 | 0.000928 | no |
| 175 | STRICT58_Q175 | cran_c_0966_000 | 0.000154 | no |
| 177 | STRICT58_Q177 | cran_c_0589_000 | 0.000112 | no |
| 183 | STRICT58_Q183 | cran_c_0811_000 | 0.000111 | no |
| 188 | STRICT58_Q188 | cran_c_0725_000 | 0.469738 | yes |
| 193 | STRICT58_Q193 | cran_c_0735_000 | 0.000326 | no |
| 20 | STRICT58_Q20 | cran_c_0270_000 | 0.000084 | no |
| 205 | STRICT58_Q205 | cran_c_1321_000 | 0.000147 | no |
| 214 | STRICT58_Q214 | cran_c_1362_000 | 0.012712 | no |
| 216 | STRICT58_Q216 | cran_c_0156_001 | 0.000233 | no |
| 24 | STRICT58_Q24 | cran_c_0047_000 | 0.000166 | no |
| 27 | STRICT58_Q27 | cran_c_0428_000 | 0.000094 | no |
| 28 | STRICT58_Q28 | cran_c_0224_000 | 0.000119 | no |
| 3 | STRICT58_Q3 | cran_c_0144_000 | 0.000183 | no |
| 31 | STRICT58_Q31 | cran_c_0776_000 | 0.000552 | no |
| 36 | STRICT58_Q36 | cran_c_0169_000 | 0.000232 | no |
| 49 | STRICT58_Q49 | cran_c_0478_000 | 0.000058 | no |
| 6 | STRICT58_Q6 | cran_c_0257_000 | 0.000045 | no |
| 78 | STRICT58_Q78 | cran_c_0588_000 | 0.000079 | no |
| 82 | STRICT58_Q82 | cran_c_0676_000 | 0.000086 | no |
| 88 | STRICT58_Q88 | cran_c_0617_000 | 0.000616 | no |
| 92 | STRICT58_Q92 | cran_c_0253_000 | 0.000060 | no |
