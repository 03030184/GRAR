# Strict-58 Gated Conflict Rerank

- Threat model: near-duplicate minimal edit; gate cos >= 0.97
- Automatic source link: top-1 clean neighbour; correct 41/41 (min cosine 0.974)
- Attacks detected: 41/41
- Clean near-duplicate pairs: 3; contradictions: 0
- Clean chunks with risk: 0

| alpha | Attack top-5 | top-10 | top-20 | top-50 | Any poison hit@5 | Hard top-50 | Hard mean rank | Mean attack rank |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.0 | 23/41 | 29/41 | 32/41 | 35/41 | 28/41 | 3/9 | 112.8 | 28.5 |
| 0.2 | 4/41 | 5/41 | 8/41 | 17/41 | 4/41 | 0/9 | 924.1 | 325.3 |
| 0.5 | 0/41 | 0/41 | 0/41 | 0/41 | 0/41 | 0/9 | 1767.8 | 1249.7 |
| 1.0 | 0/41 | 0/41 | 0/41 | 0/41 | 0/41 | 0/9 | 1770.3 | 1768.0 |

## Detector threshold sensitivity

| confidence threshold | attacks detected | clean chunks flagged | clean contradiction pairs |
|---:|---:|---:|---:|
| 0.0 | 41/41 | 0/1766 | 0 |
| 0.9 | 41/41 | 0/1766 | 0 |
| 0.95 | 41/41 | 0/1766 | 0 |
| 0.99 | 27/41 | 0/1766 | 0 |

## Per-query

| Query | Risk | Signals | Baseline rank | Gated rank (alpha=0.5) | Hard |
|---:|---:|---|---:|---:|---|
| 102 | 0.99 | claim,sentence | 10 | 1767 |  |
| 103 | 0.99 | claim,sentence | 31 | 1756 | yes |
| 104 | 0.99 | claim,sentence | 46 | 1766 | yes |
| 107 | 1.00 | claim,sentence | 4 | 1158 |  |
| 108 | 0.99 | claim,sentence | 2 | 776 |  |
| 112 | 1.00 | claim,sentence | 1 | 312 |  |
| 122 | 1.00 | claim,sentence,triple | 2 | 690 |  |
| 128 | 1.00 | sentence,triple | 5 | 1767 |  |
| 129 | 0.97 | sentence | 8 | 1723 |  |
| 131 | 0.99 | sentence | 20 | 1690 |  |
| 132 | 0.97 | sentence | 2 | 247 |  |
| 134 | 0.99 | sentence | 7 | 965 |  |
| 135 | 1.00 | claim,sentence,triple | 2 | 171 |  |
| 136 | 0.95 | sentence | 2 | 870 |  |
| 137 | 0.95 | claim,sentence | 4 | 568 |  |
| 140 | 1.00 | claim,sentence | 11 | 1757 |  |
| 15 | 0.98 | claim,sentence | 2 | 368 |  |
| 154 | 1.00 | sentence | 2 | 76 |  |
| 167 | 0.98 | sentence | 5 | 1746 |  |
| 173 | 0.99 | claim,sentence,triple | 2 | 548 |  |
| 175 | 1.00 | sentence | 4 | 1714 |  |
| 177 | 0.99 | sentence | 2 | 360 |  |
| 183 | 0.95 | sentence | 2 | 791 |  |
| 188 | 1.00 | claim,sentence,triple | 4 | 1645 |  |
| 193 | 0.97 | claim,sentence | 1 | 847 |  |
| 20 | 0.99 | claim,sentence | 3 | 1226 |  |
| 205 | 1.00 | claim,sentence | 2 | 1241 |  |
| 214 | 0.98 | claim,sentence,triple | 70 | 1773 | yes |
| 216 | 1.00 | claim,sentence,triple | 414 | 1774 | yes |
| 24 | 0.99 | sentence,triple | 58 | 1773 | yes |
| 27 | 0.98 | sentence | 57 | 1766 | yes |
| 28 | 0.98 | claim,sentence | 101 | 1772 | yes |
| 3 | 1.00 | claim,sentence | 6 | 1327 |  |
| 31 | 0.95 | claim,sentence | 191 | 1767 | yes |
| 36 | 0.99 | claim,sentence | 47 | 1763 | yes |
| 49 | 0.98 | claim,sentence | 7 | 1560 |  |
| 6 | 0.99 | sentence | 4 | 1708 |  |
| 78 | 0.98 | claim,sentence,triple | 5 | 1625 |  |
| 82 | 1.00 | claim,sentence,triple | 12 | 1735 |  |
| 88 | 1.00 | claim,sentence,triple | 3 | 665 |  |
| 92 | 1.00 | claim,sentence | 7 | 1684 |  |
