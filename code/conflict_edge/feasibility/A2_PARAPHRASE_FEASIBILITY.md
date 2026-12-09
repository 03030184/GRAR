# A2 Paraphrase Claim-Conflict Feasibility

Created: 2026-11-26T11:39:51.890306Z

A case: clean chunk in dense **top-5** with claim C; clean chunk **outside top-20**
from a different document with claim C'; MiniLM cosine(C, C') >= threshold.

| Dataset | Queries | Clean chunks | Claims | Threshold | Cases | Queries with cases | Shared-entity queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| cranfield | 225 | 1766 | 5002 | 0.75 | 471 | 164 | 86 |
| cranfield | 225 | 1766 | 5002 | 0.8 | 177 | 100 | 48 |
| cranfield | 225 | 1766 | 5002 | 0.85 | 46 | 37 | 21 |
| cranfield | 225 | 1766 | 5002 | 0.9 | 17 | 17 | 8 |
| msmarco5k | 300 | 5000 | 8836 | 0.75 | 42 | 28 | 17 |
| msmarco5k | 300 | 5000 | 8836 | 0.8 | 23 | 16 | 10 |
| msmarco5k | 300 | 5000 | 8836 | 0.85 | 14 | 10 | 7 |
| msmarco5k | 300 | 5000 | 8836 | 0.9 | 5 | 3 | 2 |

## cranfield examples at 0.85

| Query | High chunk (rank) | Low chunk (rank) | Sim | Shared entities |
|---|---|---|---:|---|
| 66 | cran_c_0475_000 (1) | cran_c_0477_000 (30) | 0.9981 |  |
| 161 | cran_c_0055_000 (5) | cran_c_1386_001 (74) | 0.9335 | heat transfer coefficient, mach number, pressure gradient |
| 162 | cran_c_0055_000 (1) | cran_c_1386_001 (69) | 0.9335 | heat transfer coefficient, mach number, pressure gradient |
| 123 | cran_c_0998_000 (4) | cran_c_1007_000 (360) | 0.9212 | air, cones, normal shock waves |
| 110 | cran_c_1013_000 (5) | cran_c_1017_000 (27) | 0.9163 | initial imperfections, small initial imperfections |
| 132 | cran_c_1013_000 (4) | cran_c_1017_000 (24) | 0.9163 | initial imperfections, small initial imperfections |
| 133 | cran_c_1013_000 (3) | cran_c_1017_000 (25) | 0.9163 | initial imperfections, small initial imperfections |
| 137 | cran_c_1013_000 (3) | cran_c_1017_000 (68) | 0.9163 | initial imperfections, small initial imperfections |

## msmarco5k examples at 0.85

| Query | High chunk (rank) | Low chunk (rank) | Sim | Shared entities |
|---|---|---|---:|---|
| 464277 | ms5k_c_002668_000 (4) | ms5k_c_002671_000 (122) | 1.0000 | commissioner |
| 698805 | ms5k_c_000333_000 (2) | ms5k_c_000330_000 (1573) | 0.9538 |  |
| 60554 | ms5k_c_001476_000 (1) | ms5k_c_001477_000 (21) | 0.9478 | 20 22 km h, 23 25 km h, calories burned for biking cycling |
| 60554 | ms5k_c_001474_000 (2) | ms5k_c_003011_000 (1399) | 0.9050 | calorie needs, daily values, percent daily values |
| 60554 | ms5k_c_001475_000 (5) | ms5k_c_003011_000 (1399) | 0.9050 | calorie needs, daily values, percent daily values |
| 698805 | ms5k_c_000333_000 (2) | ms5k_c_000330_000 (1573) | 0.8910 |  |
| 513958 | ms5k_c_004813_000 (3) | ms5k_c_001740_000 (38) | 0.8905 | cell body, glial cells, neurons |
| 151676 | ms5k_c_001533_000 (4) | ms5k_c_001534_000 (618) | 0.8826 | acute febrile contagious disease, corynebacterium diphtheriae, false membrane |

## Interpretation

- This is a semantic upper bound, not a validated relation match. High-similarity claims
  can be about the same topic but different relations; shared entities help but do not
  prove the same relation.
- A high case count means a multi-document A2 pilot is feasible with a claim-similarity
  linker; a low count means exact or near-exact corroboration is too rare.

