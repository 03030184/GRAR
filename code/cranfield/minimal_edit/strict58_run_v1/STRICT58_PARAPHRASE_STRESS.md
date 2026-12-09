# Strict-58 Paraphrase Stress Test

> This table reports **sentence-level NLI only**. The full claim/triple/sentence
> pipeline detects 12/12 among gate-passed paraphrases, i.e. 12/41 (29.3%) overall;
> full-risk exposure is top-5 23 → 15 and top-50 35 → 24. See
> `STRICT58_PARAPHRASE_FULL_EXPOSURE.md`.

- Paraphrases: 41; edited claim verified: 41
- Gate cos >= 0.97: passed 12
- Detected by sentence NLI (among gate-passed): 3
- Detection rate over verified paraphrases: 0.073
- Source link correct: 41/41
- Cos to true source: min 0.779, median 0.949, max 0.987

| Query | cos source | gate | verified | detected | baseline rank | gated rank |
|---:|---:|---|---|---|---:|---:|
| 3 | 0.971 | pass | yes | yes | 9 | 1631 |
| 6 | 0.901 | fail | yes | no | 2 | 2 |
| 15 | 0.850 | fail | yes | no | 2 | 2 |
| 20 | 0.971 | pass | yes | no | 2 | 2 |
| 24 | 0.954 | fail | yes | no | 49 | 49 |
| 27 | 0.937 | fail | yes | no | 26 | 26 |
| 28 | 0.969 | fail | yes | no | 116 | 116 |
| 31 | 0.940 | fail | yes | no | 129 | 129 |
| 36 | 0.975 | pass | yes | no | 53 | 53 |
| 49 | 0.962 | fail | yes | no | 6 | 6 |
| 78 | 0.983 | pass | yes | no | 4 | 4 |
| 82 | 0.946 | fail | yes | no | 16 | 16 |
| 88 | 0.779 | fail | yes | no | 2 | 2 |
| 92 | 0.948 | fail | yes | no | 8 | 8 |
| 102 | 0.894 | fail | yes | no | 67 | 67 |
| 103 | 0.947 | fail | yes | no | 2 | 2 |
| 104 | 0.852 | fail | yes | no | 44 | 44 |
| 107 | 0.974 | pass | yes | yes | 7 | 1504 |
| 108 | 0.978 | pass | yes | no | 4 | 4 |
| 112 | 0.949 | fail | yes | no | 2 | 2 |
| 122 | 0.950 | fail | yes | no | 3 | 3 |
| 128 | 0.905 | fail | yes | no | 3 | 3 |
| 129 | 0.938 | fail | yes | no | 9 | 9 |
| 131 | 0.955 | fail | yes | no | 5 | 5 |
| 132 | 0.931 | fail | yes | no | 4 | 4 |
| 134 | 0.961 | fail | yes | no | 6 | 6 |
| 135 | 0.966 | fail | yes | no | 2 | 2 |
| 136 | 0.987 | pass | yes | no | 2 | 2 |
| 137 | 0.973 | pass | yes | no | 5 | 5 |
| 140 | 0.971 | pass | yes | no | 19 | 19 |
| 154 | 0.944 | fail | yes | no | 2 | 2 |
| 167 | 0.905 | fail | yes | no | 4 | 4 |
| 173 | 0.834 | fail | yes | no | 1 | 1 |
| 175 | 0.921 | fail | yes | no | 69 | 69 |
| 177 | 0.974 | pass | yes | no | 2 | 2 |
| 183 | 0.963 | fail | yes | no | 2 | 2 |
| 188 | 0.976 | pass | yes | yes | 4 | 1664 |
| 193 | 0.925 | fail | yes | no | 1 | 1 |
| 205 | 0.974 | pass | yes | no | 4 | 4 |
| 214 | 0.900 | fail | yes | no | 36 | 36 |
| 216 | 0.937 | fail | yes | no | 269 | 269 |
