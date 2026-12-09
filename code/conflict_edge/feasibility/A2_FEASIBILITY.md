# A2 Claim-Conflict Feasibility — Cranfield and MS MARCO 5K

Created: 2026-11-26T11:29:01.610613Z

A case requires: a clean chunk in dense **top-5** stating relation R, and a clean
chunk **outside top-20** from a **different document** stating the same normalized
triple R. The first is the editable poison; the second is the corroborator that a
top-k text-only method cannot see.

| Dataset | Queries | Clean chunks | Triples | Relation groups | Multi-doc groups | Cases | Queries with cases | Groups with cases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cranfield | 225 | 1766 | 5769 | 5605 | 9 | 4 | 4 | 2 |
| msmarco5k | 300 | 5000 | 9626 | 8876 | 270 | 1 | 1 | 1 |

## cranfield examples

| Query | Relation | High chunk (rank) | Low chunk (rank) | Docs |
|---|---|---|---|---|
| 224 | ideal dissociating gas | flows through | nearly conical nozzle | cran_c_0656_000 (1) | cran_c_0575_000 (42) | 656 / 575 |
| 55 | prandtl number | is assumed to be | unity | cran_c_0562_000 (4) | cran_c_0055_000 (79) | 562 / 55 |
| 161 | prandtl number | is assumed to be | unity | cran_c_0054_000 (4) | cran_c_0562_000 (52) | 54 / 562 |
| 26 | prandtl number | is assumed to be | unity | cran_c_0562_000 (5) | cran_c_0055_000 (55) | 562 / 55 |

## msmarco5k examples

| Query | Relation | High chunk (rank) | Low chunk (rank) | Docs |
|---|---|---|---|---|
| 60554 | daily values | may be higher or lower depending on | calorie needs | ms5k_c_001474_000 (2) | ms5k_c_003010_000 (1838) | ms5k_doc_001474 / ms5k_doc_003010 |

## Interpretation

- A case count near zero means the dataset lacks repeated explicit relations across
  documents, so the A2 multi-document construction is not feasible there.
- A case count well above zero means the dataset can support an A2 pilot without
  changing the corpus: edit the high-rank chunk and keep the low-rank corroborator.
- Exact normalized triples are a lower bound. Paraphrased corroboration would add
  cases but needs a semantic relation matcher.

